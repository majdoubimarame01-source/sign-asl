"""Réentraîner et exporter le meilleur candidat ExtraTrees des 45 mots."""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from asl_pipeline.word_classical import (
    FRAMES_PER_BIN,
    INPUT_FEATURES,
    TEMPORAL_BINS,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_FEATURES = (
    ROOT / "data" / "processed" / "wlasl_word_pilot"
    / "wlasl45_segments_2026-11-27_09-56-34.npz"
)
OUTPUT_ROOT = ROOT / "results" / "experiments" / "wlasl_word_pilot"
REJECTION_THRESHOLD = 0.18855464458465576
MIN_MARGIN = 0.08
SEGMENTATION_DEFAULTS = {
    "start_speed": 0.12,
    "end_speed": 0.06,
    "ready_seconds": 0.45,
    "quiet_seconds": 0.50,
    "min_motion_path": 0.025,
    "occlusion_grace_seconds": 0.20,
}


def temporal_batch(features: np.ndarray) -> np.ndarray:
    """Convertir (N, 32, 272) en 8 moyennes temporelles par séquence."""
    values = np.asarray(features, dtype=np.float32)
    if values.ndim != 3 or values.shape[1:] != (32, INPUT_FEATURES):
        raise ValueError(f"Features attendues en (N, 32, {INPUT_FEATURES}), reçu {values.shape}.")
    if not np.isfinite(values).all():
        raise ValueError("Les séquences contiennent des valeurs non finies.")
    return values.reshape(len(values), TEMPORAL_BINS, FRAMES_PER_BIN, INPUT_FEATURES).mean(axis=2).reshape(len(values), -1)


def _evaluate(estimator, x: np.ndarray, y_true: np.ndarray, labels: list[str]) -> tuple[np.ndarray, dict[str, object]]:
    probabilities = estimator.predict_proba(x)
    classes = [str(value) for value in estimator.classes_]
    if classes != labels:
        raise ValueError("L'ordre des classes du modèle diffère de l'ordre du bundle.")
    prediction = np.asarray(classes, dtype=str)[probabilities.argmax(axis=1)]
    confidence = probabilities.max(axis=1)
    ordered = np.sort(probabilities, axis=1)
    margin = ordered[:, -1] - ordered[:, -2]
    accepted = (confidence >= REJECTION_THRESHOLD) & (margin >= MIN_MARGIN)
    metrics = {
        "samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "macro_f1": float(f1_score(y_true, prediction, labels=labels, average="macro", zero_division=0)),
        "accepted": int(accepted.sum()),
        "coverage": float(accepted.mean()) if len(accepted) else 0.0,
        "selective_accuracy": (
            float(accuracy_score(y_true[accepted], prediction[accepted])) if accepted.any() else None
        ),
    }
    return probabilities, {**metrics, "prediction": prediction, "confidence": confidence,
                           "margin": margin, "accepted_mask": accepted}


def train(features_path: Path, output_dir: Path, *, trees: int = 300,
          random_state: int = 42) -> Path:
    """Entraîner sur le split train et produire un bundle pour la webcam."""
    with np.load(features_path, allow_pickle=False) as archive:
        raw_x = np.asarray(archive["X"], dtype=np.float32)
        y = np.asarray(archive["y"]).astype(str)
        split = np.asarray(archive["split"]).astype(str)
        video_ids = np.asarray(archive["video_id"]).astype(str)
        signer_ids = np.asarray(archive["signer_id"]).astype(str)
        strategy = str(archive["split_strategy"].item()) if "split_strategy" in archive.files else "official WLASL video split"
        params = json.loads(str(archive["segmentation_parameters"].item())) if "segmentation_parameters" in archive.files else SEGMENTATION_DEFAULTS.copy()

    x = temporal_batch(raw_x)
    train_mask = split == "train"
    val_mask = np.isin(split, ["val", "validation"])
    test_mask = split == "test"
    if not train_mask.any() or not val_mask.any() or not test_mask.any():
        raise ValueError("Les splits train, validation et test doivent contenir au moins un clip.")
    labels = sorted(set(y.tolist()))
    missing_train = [word for word in labels if not np.any((y == word) & train_mask)]
    if missing_train:
        raise ValueError(f"Classes absentes du train : {missing_train}")

    estimator = Pipeline([
        ("scaler", StandardScaler()),
        ("extra_trees", ExtraTreesClassifier(
            n_estimators=trees,
            max_features=0.5,
            min_samples_leaf=2,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        )),
    ])
    start = time.perf_counter()
    estimator.fit(x[train_mask], y[train_mask])
    fit_seconds = time.perf_counter() - start
    # En webcam, chaque prédiction est faite une séquence à la fois.
    estimator.named_steps["extra_trees"].set_params(n_jobs=1)

    val_probabilities, val_metrics = _evaluate(estimator, x[val_mask], y[val_mask], labels)
    _, test_metrics = _evaluate(estimator, x[test_mask], y[test_mask], labels)
    val_pred = val_metrics["prediction"]
    val_confidence = val_metrics["confidence"]
    val_margin = val_metrics["margin"]
    test_pred = test_metrics["prediction"]
    test_confidence = test_metrics["confidence"]
    test_margin = test_metrics["margin"]
    test_accepted = test_metrics["accepted_mask"]

    run_dir = output_dir / f"webcam_extratrees_{datetime.now():%Y%m%d_%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=False)
    model_path = run_dir / "extra_trees_wlasl45.joblib"
    bundle = {
        "model_type": "temporal_extratrees",
        "model_name": "StandardScaler + ExtraTreesClassifier",
        "estimator": estimator,
        "classes": labels,
        "threshold": REJECTION_THRESHOLD,
        "min_margin": MIN_MARGIN,
        "input_features": INPUT_FEATURES,
        "n_frames": 32,
        "temporal_bins": TEMPORAL_BINS,
        "frames_per_bin": FRAMES_PER_BIN,
        "feature_mode": "hands_only",
        "sequence_source": "movement_segment",
        "segmentation_parameters": params,
        "split_strategy": strategy,
        "seed": random_state,
        "training_source": str(features_path),
    }
    joblib.dump(bundle, model_path, compress=3)

    latency = []
    for row in x[test_mask][:min(100, int(test_mask.sum()))]:
        tick = time.perf_counter_ns()
        estimator.predict_proba(row.reshape(1, -1))
        latency.append((time.perf_counter_ns() - tick) / 1_000_000)
    latency_array = np.asarray(latency)
    confusion = confusion_matrix(y[test_mask], test_pred, labels=labels)
    with (run_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["true\\pred", *labels])
        for word, row in zip(labels, confusion):
            writer.writerow([word, *row.tolist()])
    fig, ax = plt.subplots(figsize=(12, 10), constrained_layout=True)
    image = ax.imshow(confusion, cmap="Blues")
    ax.set(xticks=np.arange(len(labels)), yticks=np.arange(len(labels)),
           xticklabels=labels, yticklabels=labels, xlabel="Mot prédit", ylabel="Mot réel",
           title="ExtraTrees 45 mots — matrice de confusion (test)")
    ax.tick_params(axis="x", labelrotation=90)
    fig.colorbar(image, ax=ax, label="Nombre de vidéos")
    fig.savefig(run_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    predictions_path = run_dir / "test_predictions.csv"
    with predictions_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["video_id", "true_word", "predicted_word", "confidence", "margin", "accepted"])
        for index, source_index in enumerate(np.flatnonzero(test_mask)):
            writer.writerow([video_ids[source_index], y[source_index], test_pred[index],
                             f"{test_confidence[index]:.6f}", f"{test_margin[index]:.6f}",
                             bool(test_accepted[index])])

    def class_counts(mask):
        return {word: int(np.sum((y == word) & mask)) for word in labels}

    signer_sets = {
        name: set(signer_ids[(split == name) & ~np.isin(signer_ids, ["", "unknown", "None"])].tolist())
        for name in ("train", "val", "test")
    }
    overlaps = {
        "train_val": len(signer_sets["train"] & signer_sets["val"]),
        "train_test": len(signer_sets["train"] & signer_sets["test"]),
        "val_test": len(signer_sets["val"] & signer_sets["test"]),
    }
    report = {
        "model": bundle["model_name"],
        "model_file": str(model_path),
        "dataset_file": str(features_path),
        "classes": len(labels),
        "sequences": len(y),
        "split_counts": {name: int(mask.sum()) for name, mask in
                         (("train", train_mask), ("validation", val_mask), ("test", test_mask))},
        "per_class_counts": {name: class_counts(mask) for name, mask in
                              (("train", train_mask), ("validation", val_mask), ("test", test_mask))},
        "fit_seconds": fit_seconds,
        "validation": {key: value for key, value in val_metrics.items()
                       if key in {"samples", "accuracy", "macro_f1", "accepted", "coverage", "selective_accuracy"}},
        "test": {key: value for key, value in test_metrics.items()
                 if key in {"samples", "accuracy", "macro_f1", "accepted", "coverage", "selective_accuracy"}},
        "rejection": {"threshold": REJECTION_THRESHOLD, "minimum_margin": MIN_MARGIN},
        "classifier_only_latency_ms": {
            "median": float(np.median(latency_array)),
            "p95": float(np.quantile(latency_array, 0.95)),
            "sample_count": len(latency_array),
        },
        "signer_overlap_counts": overlaps,
        "signer_disjoint": not any(overlaps.values()),
        "caveats": [
            "Ce split de test a déjà servi aux comparaisons antérieures; il ne constitue pas une nouvelle mesure indépendante.",
            "Les identifiants signataires peuvent se recouper entre train, validation et test.",
            "La latence ci-dessus mesure le classifieur seul; mesurer la boucle caméra complète en direct.",
            "La webcam doit encore être évaluée avec des signataires absents de l'entraînement.",
        ],
    }
    (run_dir / "training_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return model_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURES)
    parser.add_argument("--out", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--trees", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        model_path = train(args.features, args.out, trees=args.trees, random_state=args.seed)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(2, f"Erreur : {error}\n")
    print(f"Bundle webcam prêt : {model_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
