#!/usr/bin/env python3
"""Comparer quatre classifieurs sur un même découpage par blocs.

Le MLP et le k-NN sont évalués comme références. La régression logistique et
ExtraTrees sont ajustés sur les mêmes lignes d'entraînement. Le chronométrage
porte sur le classifieur seul ; MediaPipe et la caméra doivent être mesurés
séparément pendant l'essai webcam.

Example:
    python day3_realtime_models.py --data ".../landmarks_clean.csv" \
      --mlp-bundle ".../mlp_bundle.pt" --out ".../realtime_models"
"""
import argparse
import os
import time
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder

from asl_pipeline.data import COORD_COLS, split_by_group
from asl_pipeline.modeling import build_mlp, normalize_hands


def choose_device(torch_module, requested):
    """Choisir auto/CPU/CUDA et signaler une demande CUDA impossible."""
    if requested == "cpu":
        return torch_module.device("cpu")
    if requested == "cuda":
        if not torch_module.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return torch_module.device("cuda")
    return torch_module.device("cuda" if torch_module.cuda.is_available() else "cpu")


def classifier_metrics(y_true, probabilities):
    """Dériver prédiction, confiance maximale, exactitude et macro-F1."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    predicted = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)
    return predicted, confidence, {
        "test_accuracy": float(accuracy_score(y_true, predicted)),
        "test_macro_f1": float(f1_score(y_true, predicted, average="macro")),
    }


def sklearn_latency_ms(estimator, features, sample_count):
    """Chronométrer les appels chauds ligne par ligne à ``predict_proba``."""
    features = np.asarray(features, dtype=np.float32)
    estimator.predict_proba(features[:min(10, len(features))])
    timings = []
    for row in features[:sample_count]:
        start = time.perf_counter_ns()
        estimator.predict_proba(row.reshape(1, -1))
        timings.append((time.perf_counter_ns() - start) / 1_000_000)
    return np.asarray(timings, dtype=np.float64)


def torch_mlp_probabilities(model, features, device):
    """Calculer les probabilités MLP et les rapatrier en mémoire CPU."""
    tensor = torch.as_tensor(features, dtype=torch.float32, device=device)
    with torch.inference_mode():
        result = torch.softmax(model(tensor), dim=1)
    return result.cpu().numpy()


def torch_mlp_latency_ms(model, features, device, sample_count):
    """Mesurer une inférence MLP individuelle, transferts compris."""
    timings = []
    for row in features[:sample_count]:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter_ns()
        tensor = torch.as_tensor(row.reshape(1, -1), dtype=torch.float32, device=device)
        with torch.inference_mode():
            torch.softmax(model(tensor), dim=1)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings.append((time.perf_counter_ns() - start) / 1_000_000)
    return np.asarray(timings, dtype=np.float64)


def knn_probabilities(features, x_train, y_train, k, n_classes, device, chunk=1024):
    """Calculer les votes k-NN pondérés, par blocs, sous forme de probabilités."""
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(features), chunk):
            query = torch.as_tensor(features[start:start + chunk], dtype=torch.float32, device=device)
            distances = torch.cdist(query, x_train)
            nearest_distances, nearest_indices = distances.topk(k, dim=1, largest=False)
            weights = 1.0 / (nearest_distances + 1e-8)
            votes = torch.zeros(len(query), n_classes, dtype=torch.float32, device=device)
            votes.scatter_add_(1, y_train[nearest_indices], weights)
            outputs.append(votes / votes.sum(dim=1, keepdim=True).clamp_min(1e-8))
    return torch.cat(outputs, dim=0).cpu().numpy()


def knn_latency_ms(features, x_train, y_train, k, n_classes, device):
    """Mesurer le chemin de prédiction k-NN sur une seule image à la fois."""
    timings = []
    for row in features:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter_ns()
        query = torch.as_tensor(row.reshape(1, -1), dtype=torch.float32, device=device)
        distances = torch.cdist(query, x_train)
        nearest_distances, nearest_indices = distances.topk(k, dim=1, largest=False)
        weights = 1.0 / (nearest_distances + 1e-8)
        votes = torch.zeros(1, n_classes, dtype=torch.float32, device=device)
        votes.scatter_add_(1, y_train[nearest_indices], weights)
        votes / votes.sum(dim=1, keepdim=True).clamp_min(1e-8)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings.append((time.perf_counter_ns() - start) / 1_000_000)
    return np.asarray(timings, dtype=np.float64)


def summarize_latency(timings):
    """Résumer la latence médiane/p95 et le débit théorique du classifieur seul."""
    median = float(np.median(timings))
    return {
        "latence_mediane_ms": median,
        "latence_p95_ms": float(np.percentile(timings, 95)),
        "fps_classif_seul_estime": float(1000.0 / max(median, 1e-9)),
    }


def write_model_traces(run_dir, name, labels, y_true, predicted):
    """Sauvegarder les scores par classe et la matrice de confusion du modèle."""
    report = classification_report(
        y_true, predicted, labels=np.arange(len(labels)), target_names=labels,
        digits=4, zero_division=0, output_dict=True,
    )
    scores = pd.DataFrame(report).T.loc[labels, ["precision", "recall", "f1-score", "support"]]
    scores.index.name = "classe"
    scores.to_csv(run_dir / f"{name}_scores_par_classe.csv")
    matrix = pd.DataFrame(
        confusion_matrix(y_true, predicted, labels=np.arange(len(labels))),
        index=labels, columns=labels,
    )
    matrix.index.name = "vraie\\predite"
    matrix.to_csv(run_dir / f"{name}_confusions.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="CSV nettoyé produit par Day 2")
    parser.add_argument("--mlp-bundle", required=True, help="bundle MLP du même dataset et du même split")
    parser.add_argument("--out", default="results/experiments/03_realtime_models")
    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--knn-k", type=int, default=7)
    parser.add_argument("--trees", type=int, default=96)
    parser.add_argument("--min-samples-leaf", type=int, default=2)
    parser.add_argument("--max-iter", type=int, default=300)
    parser.add_argument("--latency-samples", type=int, default=500)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    data_path = Path(args.data)
    mlp_bundle_path = Path(args.mlp_bundle)
    if not data_path.is_absolute():
        data_path = project_root / data_path
    if not mlp_bundle_path.is_absolute():
        mlp_bundle_path = project_root / mlp_bundle_path
    if not data_path.is_file() or not mlp_bundle_path.is_file():
        parser.error("--data et --mlp-bundle doivent désigner des fichiers existants")
    if args.knn_k < 1 or args.trees < 1 or args.min_samples_leaf < 1 or args.max_iter < 1:
        parser.error("k, trees, min-samples-leaf et max-iter doivent être positifs")
    if args.latency_samples < 20:
        parser.error("--latency-samples doit être au moins 20 pour une mesure stable")

    device = choose_device(torch, args.device)
    print(f"Device pour MLP/k-NN : {device}")
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = project_root / out_dir
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = out_dir / "runs" / stamp
    run_dir.mkdir(parents=True, exist_ok=True)

    # Reconstituer exactement les groupes et le split de référence avant de
    # comparer les modèles : aucun modèle ne doit voir des lignes de test en train.
    frame = pd.read_csv(data_path)
    if "block_id" not in frame.columns:
        raise ValueError("The cleaned CSV must contain block_id for a grouped split.")
    split_input = frame.rename(columns={"block_id": "_g"})
    frame["split"] = split_by_group(
        split_input, seed=args.split_seed, train_frac=args.train_frac,
        val_frac=args.val_frac, test_frac=args.test_frac,
    )
    train_mask = frame["split"].eq("train").to_numpy()
    val_mask = frame["split"].eq("val").to_numpy()
    test_mask = frame["split"].eq("test").to_numpy()

    # Les quatre modèles reçoivent les mêmes classes, les mêmes caractéristiques
    # et la même standardisation apprise par le MLP de référence sur train.
    encoder = LabelEncoder().fit(frame["classe"])
    labels = list(encoder.classes_)
    y = encoder.transform(frame["classe"])
    points = frame[COORD_COLS].to_numpy(np.float32).reshape(-1, 21, 3)
    is_left = frame["label_main"].eq("Left").to_numpy()
    features = normalize_hands(points, is_left)

    # Vérifier que le bundle correspond à ce CSV et à ce split ; cela empêche une
    # comparaison accidentelle entre modèles entraînés sur des partitions différentes.
    bundle = torch.load(mlp_bundle_path, map_location=device, weights_only=False)
    required = {"state", "mean", "std", "classes", "n_classes"}
    missing = required.difference(bundle)
    if missing:
        raise ValueError(f"MLP bundle is missing fields: {sorted(missing)}")
    if list(bundle["classes"]) != labels:
        raise ValueError("MLP classes do not match the labels in the cleaned dataset")
    mean = np.asarray(bundle["mean"], dtype=np.float32)
    std = np.asarray(bundle["std"], dtype=np.float32)
    expected_mean = features[train_mask].mean(0)
    expected_std = features[train_mask].std(0) + 1e-6
    if not np.allclose(mean, expected_mean, rtol=1e-5, atol=1e-6) or not np.allclose(
        std, expected_std, rtol=1e-5, atol=1e-6
    ):
        raise ValueError("The supplied MLP bundle was not trained on this dataset/split")

    standardized = (features - mean) / std
    x_train = standardized[train_mask]
    x_val = standardized[val_mask]
    x_test = standardized[test_mask]
    y_train, y_val, y_test = y[train_mask], y[val_mask], y[test_mask]
    x_train_t = torch.as_tensor(x_train, dtype=torch.float32, device=device)
    y_train_t = torch.as_tensor(y_train, dtype=torch.long, device=device)

    mlp = build_mlp(len(labels)).to(device)
    mlp.load_state_dict(bundle["state"])
    mlp.eval()
    mlp_val_probs = torch_mlp_probabilities(mlp, x_val, device)
    mlp_test_probs = torch_mlp_probabilities(mlp, x_test, device)

    # Reprendre la même règle k-NN que Day 3 pour une comparaison cohérente.
    knn_val_probs = knn_probabilities(x_val, x_train_t, y_train_t, args.knn_k, len(labels), device)
    knn_test_probs = knn_probabilities(x_test, x_train_t, y_train_t, args.knn_k, len(labels), device)

    latency_count = min(args.latency_samples, len(x_test))
    sample_indices = np.linspace(0, len(x_test) - 1, latency_count, dtype=int)
    latency_samples = x_test[sample_indices]
    latency_rows = []
    traces = {}

    for name, val_probs, test_probs, latency in (
        ("mlp", mlp_val_probs, mlp_test_probs,
         torch_mlp_latency_ms(mlp, latency_samples, device, latency_count)),
        ("knn", knn_val_probs, knn_test_probs,
         knn_latency_ms(latency_samples, x_train_t, y_train_t, args.knn_k, len(labels), device)),
    ):
        val_pred, val_conf, _ = classifier_metrics(y_val, val_probs)
        test_pred, _, metrics = classifier_metrics(y_test, test_probs)
        accepted = val_conf >= 0.80
        metrics.update({
            "model": name,
            "train_seconds": np.nan,
            "validation_coverage_at_0_80": float(accepted.mean()),
            "validation_accuracy_when_accepted_at_0_80": (
                float(accuracy_score(y_val[accepted], val_pred[accepted])) if accepted.any() else np.nan
            ),
            **summarize_latency(latency),
        })
        latency_rows.append(metrics)
        traces[name] = test_pred

    # Deux familles complémentaires : modèle linéaire compact et ensemble d'arbres.
    # Leurs paramètres restent explicités en options pour rendre l'essai reproductible.
    estimators = [
        ("logistic_regression", LogisticRegression(
            C=1.0, solver="lbfgs", max_iter=args.max_iter, tol=1e-3,
        )),
        ("extra_trees", ExtraTreesClassifier(
            n_estimators=args.trees,
            max_features="sqrt",
            min_samples_leaf=args.min_samples_leaf,
            n_jobs=-1,
            random_state=args.seed,
        )),
    ]

    for name, estimator in estimators:
        print(f"Entraînement : {name}", flush=True)
        convergence_notes = []
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            start = time.perf_counter()
            estimator.fit(x_train, y_train)
            fit_seconds = time.perf_counter() - start
        convergence_notes = [str(w.message) for w in captured if issubclass(w.category, ConvergenceWarning)]
        if isinstance(estimator, ExtraTreesClassifier):
            # En webcam, une seule image est classée à la fois : éviter de lancer des
            # threads parallèles à chaque inférence, après l'entraînement multithread.
            estimator.set_params(n_jobs=1)

        val_probs = estimator.predict_proba(x_val)
        test_probs = estimator.predict_proba(x_test)
        val_pred, val_conf, _ = classifier_metrics(y_val, val_probs)
        test_pred, _, metrics = classifier_metrics(y_test, test_probs)
        accepted = val_conf >= 0.80
        artifact_path = out_dir / f"{name}.joblib"
        joblib.dump({
            "model_type": "sklearn",
            "model_name": name,
            "estimator": estimator,
            "mean": mean,
            "std": std,
            "classes": labels,
            "n_classes": len(labels),
        }, artifact_path, compress=3)
        latency = sklearn_latency_ms(estimator, latency_samples, latency_count)
        metrics.update({
            "model": name,
            "train_seconds": fit_seconds,
            "validation_coverage_at_0_80": float(accepted.mean()),
            "validation_accuracy_when_accepted_at_0_80": (
                float(accuracy_score(y_val[accepted], val_pred[accepted])) if accepted.any() else np.nan
            ),
            "artifact_mb": artifact_path.stat().st_size / (1024 * 1024),
            "convergence_warnings": " | ".join(convergence_notes),
            **summarize_latency(latency),
        })
        latency_rows.append(metrics)
        traces[name] = test_pred
        print(
            f"{name}: accuracy={metrics['test_accuracy']:.4f}, "
            f"macro-F1={metrics['test_macro_f1']:.4f}, "
            f"p95={metrics['latence_p95_ms']:.3f} ms, "
            f"artifact={artifact_path.stat().st_size / (1024 * 1024):.1f} MB",
            flush=True,
        )

    # Écrire des diagnostics par classe pour distinguer les erreurs globales des
    # lettres qui restent difficiles pour un modèle donné.
    for name, prediction in traces.items():
        write_model_traces(run_dir, name, labels, y_test, prediction)

    results = pd.DataFrame(latency_rows)
    results["train_rows"] = int(train_mask.sum())
    results["validation_rows"] = int(val_mask.sum())
    results["test_rows"] = int(test_mask.sum())
    results["device_mlp_knn"] = str(device)
    results["data"] = str(data_path)
    results.to_csv(run_dir / "realtime_model_comparison.csv", index=False)

    display_columns = [
        "model", "test_accuracy", "test_macro_f1", "train_seconds",
        "latence_mediane_ms", "latence_p95_ms", "fps_classif_seul_estime",
        "validation_coverage_at_0_80", "validation_accuracy_when_accepted_at_0_80",
    ]
    # Le rapport rappelle les limites d'interprétation du seuil et de la latence.
    lines = [
        f"DAY 3 — COMPARAISON DES MODÈLES TEMPS RÉEL — {stamp}",
        f"Données nettoyées : {data_path}",
        f"MLP de référence : {mlp_bundle_path}",
        f"Split par blocs : train {args.train_frac:.0%} / validation {args.val_frac:.0%} / test {args.test_frac:.0%}; graine {args.split_seed}",
        f"Effectifs : train {int(train_mask.sum())}, validation {int(val_mask.sum())}, test {int(test_mask.sum())}; classes {len(labels)}",
        f"Device MLP/k-NN : {device}; benchmark de latence : {latency_count} prédictions individuelles chaudes par modèle.",
        "La latence mesurée est celle du classifieur seul, pas celle de MediaPipe ni de toute la webcam.",
        "La couverture à 0,80 mesure la part des exemples de validation qui dépassent le seuil; elle ne calibre pas encore le seuil webcam.",
        "",
        results[display_columns].to_string(index=False),
        "",
        f"Artefact Logistic Regression : {out_dir / 'logistic_regression.joblib'}",
        f"Artefact ExtraTrees : {out_dir / 'extra_trees.joblib'}",
        f"Traces détaillées : {run_dir}",
    ]
    (run_dir / "rst_realtime_models.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
