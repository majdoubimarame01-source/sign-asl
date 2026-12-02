#!/usr/bin/env python3
"""
Étape 3 : entraîner et comparer un MLP et un k-NN sur les landmarks nettoyés.

PyTorch utilise CUDA lorsqu'elle est disponible, sinon le calcul revient au CPU.

Entree : CSV landmarks_clean.csv d'un run de day2_prepare.py (--data requis)

Normalisation : poignet a l'origine, echelle poignet -> majeur, miroir gauche.

Sorties dans --out (defaut results/experiments/03_training) :
  mlp_bundle.pt                        dernier MLP (utilise par la webcam)
  run_history.csv                     une ligne par run
  runs\\<date_heure>\\
      rst_step3_gpu.txt                resume lisible
      scores_par_lettre.csv
      confusions.csv
      courbe_entrainement.csv
      mlp_bundle.pt, knn_bundle.pt
"""
import argparse
import copy
import os
import shutil
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder

from asl_pipeline.data import COORD_COLS, split_by_group
from asl_pipeline.modeling import build_mlp, normalize_hands


def load(path):
    """Lire les landmarks valides et les normaliser avant classification."""
    df = pd.read_csv(path)
    pts = df[COORD_COLS].to_numpy(np.float32).reshape(-1, 21, 3)
    is_left = (df["label_main"] == "Left").to_numpy()
    return df, normalize_hands(pts, is_left)


@torch.no_grad()
def knn_predict(Xtr, ytr, Xq, k, n_classes, device, class_weights=None, chunk=1024):
    """Calculer un k-NN exact par blocs avec un vote pondéré par l'inverse distance.

    Les blocs limitent la mémoire GPU nécessaire pour comparer chaque requête à
    toutes les lignes d'entraînement.
    """
    out = []
    for s in range(0, len(Xq), chunk):
        d = torch.cdist(Xq[s:s + chunk], Xtr)                 # (b, n_train)
        dist, idx = d.topk(k, dim=1, largest=False)
        w = 1.0 / (dist + 1e-8)
        if class_weights is not None:
            w = w * class_weights[ytr[idx]]
        votes = torch.zeros(len(dist), n_classes, device=device)
        votes.scatter_add_(1, ytr[idx], w)
        out.append(votes.argmax(1))
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True,
                    help="landmarks_clean.csv d'un run precis de day2_prepare.py")
    ap.add_argument("--out", default="results/experiments/03_training")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--k", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train-frac", type=float, default=None,
                    help="recalculer le split par blocs avec cette fraction d'entraînement")
    ap.add_argument("--val-frac", type=float, default=None,
                    help="fraction de validation (à utiliser avec les deux autres fractions)")
    ap.add_argument("--test-frac", type=float, default=None,
                    help="fraction de test (à utiliser avec les deux autres fractions)")
    ap.add_argument("--split-seed", type=int, default=0,
                    help="graine fixe pour répartir les blocs, distincte de la graine du modèle")
    ap.add_argument("--balanced-classes", action="store_true",
                    help="pondérer la loss MLP avec les fréquences du seul ensemble train")
    ap.add_argument("--select-macro-f1", action="store_true",
                    help="choisir l'époque MLP selon le macro-F1 validation plutôt que l'accuracy")
    a = ap.parse_args()

    split_fractions = (a.train_frac, a.val_frac, a.test_frac)
    recalculate_split = any(value is not None for value in split_fractions)
    if recalculate_split and not all(value is not None for value in split_fractions):
        ap.error("--train-frac, --val-frac et --test-frac doivent être utilisés ensemble")

    # Fixer les graines sépare la reproductibilité du modèle de celle du split.
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "aucun (CPU)"
    print(f"Appareil : {device}  |  GPU : {gpu_name}  |  PyTorch {torch.__version__}")

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = Path(a.out)
    run = out / "runs" / stamp
    run.mkdir(parents=True, exist_ok=True)

    # Charger les points, puis soit réutiliser le split enregistré par Day 2, soit
    # recalculer uniquement les étiquettes de split sans dupliquer le CSV nettoyé.
    df, X = load(a.data)
    if recalculate_split:
        if "block_id" not in df.columns:
            raise ValueError("Le CSV doit contenir block_id pour recalculer le split par blocs.")
        split_input = df.rename(columns={"block_id": "_g"})
        df["split"] = split_by_group(
            split_input,
            seed=a.split_seed,
            train_frac=a.train_frac,
            val_frac=a.val_frac,
            test_frac=a.test_frac,
        )
        split_description = (
            f"Recalculé par blocs (graine {a.split_seed}) : "
            f"train {a.train_frac:.0%} / validation {a.val_frac:.0%} / test {a.test_frac:.0%}"
        )
    else:
        split_description = "Lu depuis le CSV Day 2 (aucun ratio recalculé)"

    # Encoder les noms de classes en entiers pour PyTorch et garder la table inverse
    # dans les bundles afin que la webcam restitue les lettres correctement.
    le = LabelEncoder().fit(df["classe"])
    y = le.transform(df["classe"])
    labels = list(le.classes_)
    n_cls = len(labels)
    tr = (df["split"] == "train").to_numpy()
    va = (df["split"] == "val").to_numpy()
    te = (df["split"] == "test").to_numpy()

    for split_name, mask in (("train", tr), ("validation", va), ("test", te)):
        if not mask.any():
            raise ValueError(f"The {split_name} split is empty")
        missing_classes = [label for label in labels if not ((df["classe"] == label).to_numpy() & mask).any()]
        if missing_classes:
            raise ValueError(f"Classes missing from {split_name} split: {missing_classes}")
    if a.k > int(tr.sum()):
        raise ValueError(f"k={a.k} exceeds the number of training samples ({int(tr.sum())})")

    # Les poids dépendent uniquement des lignes train. Validation et test gardent
    # leurs fréquences naturelles et ne participent pas à leur calcul.
    train_counts = np.bincount(y[tr], minlength=n_cls)
    if np.any(train_counts == 0):
        raise ValueError("At least one class has no training examples")
    class_weights = len(y[tr]) / (n_cls * train_counts.astype(np.float64))
    class_weights /= class_weights.mean()
    class_weights_tensor = torch.as_tensor(class_weights, dtype=torch.float32, device=device)

    # Apprendre les paramètres de standardisation exclusivement sur train ; utiliser
    # validation/test ici introduirait une fuite d'information dans l'évaluation.
    mean = X[tr].mean(0)
    std = X[tr].std(0) + 1e-6
    Xs = (X - mean) / std
    Xt = torch.tensor(Xs, dtype=torch.float32, device=device)
    yt = torch.tensor(y, dtype=torch.long, device=device)
    Xtr, ytr = Xt[torch.tensor(tr, device=device)], yt[torch.tensor(tr, device=device)]
    Xva, yva = Xt[torch.tensor(va, device=device)], yt[torch.tensor(va, device=device)]
    Xte = Xt[torch.tensor(te, device=device)]
    yte = y[te]

    # 1) Baseline k-NN : pas de phase d'ajustement, chaque test est comparé aux
    # exemples train par distance euclidienne et les k voisins votent.
    t0 = time.time()
    p_knn = knn_predict(
        Xtr, ytr, Xte, a.k, n_cls, device,
        class_weights=class_weights_tensor if a.balanced_classes else None,
    ).cpu().numpy()
    knn_acc = accuracy_score(yte, p_knn)
    knn_f1 = f1_score(yte, p_knn, average="macro")
    knn_time = time.time() - t0

    # 2) Entraîner le MLP. La validation sélectionne l'époque et l'arrêt anticipé ;
    # le jeu de test reste isolé jusqu'à l'évaluation finale.
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    model = build_mlp(n_cls).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(
        weight=class_weights_tensor if a.balanced_classes else None,
        label_smoothing=0.05,
    )
    best_metric, best_acc, best_val_f1, best_ep, best_state = -1.0, -1.0, -1.0, 0, None
    curve = []
    t0 = time.time()
    n_tr = len(Xtr)
    for ep in range(1, a.epochs + 1):
        model.train()
        # Mélanger l'ordre des exemples à chaque époque évite un apprentissage lié
        # à l'ordre des fichiers dans le CSV.
        perm = torch.randperm(n_tr, device=device)
        for s in range(0, n_tr, a.batch):
            b = perm[s:s + a.batch]
            if len(b) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(Xtr[b]), ytr[b])
            loss.backward()
            opt.step()
        model.eval()
        # La sélection du meilleur état se fait sur la validation, jamais sur le test.
        with torch.no_grad():
            val_pred = model(Xva).argmax(1).cpu().numpy()
            val_true = yva.cpu().numpy()
            acc = accuracy_score(val_true, val_pred)
            val_f1 = f1_score(val_true, val_pred, average="macro")
        metric = val_f1 if a.select_macro_f1 else acc
        curve.append({"epoque": ep, "validation_accuracy": round(acc, 5),
                      "validation_macro_f1": round(val_f1, 5)})
        print(f"epoque {ep:2d} : validation accuracy {acc:.4f} | macro-F1 {val_f1:.4f}")
        if metric > best_metric:
            best_metric, best_acc, best_val_f1, best_ep = metric, acc, val_f1, ep
            best_state = copy.deepcopy(model.state_dict())
        if ep - best_ep >= a.patience:
            print(f"arret anticipe (pas d'amelioration depuis {a.patience} epoques)")
            break
    mlp_time = time.time() - t0

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_mlp = model(Xte).argmax(1).cpu().numpy()
    mlp_acc = accuracy_score(yte, p_mlp)
    mlp_f1 = f1_score(yte, p_mlp, average="macro")

    # 3) Enregistrer les modèles et la normalisation. Les tenseurs MLP sont stockés
    # sur CPU afin que le bundle puisse être rechargé même sans GPU.
    state_cpu = {k: v.detach().cpu() for k, v in best_state.items()}
    mlp_bundle = {
        "state": state_cpu, "mean": mean, "std": std, "classes": labels, "n_classes": n_cls,
        "balanced_classes": bool(a.balanced_classes),
        "train_class_weights": class_weights if a.balanced_classes else None,
    }
    knn_bundle = {
        "Xtr": Xtr.cpu(), "ytr": ytr.cpu(), "mean": mean, "std": std,
        "classes": labels, "k": a.k,
        "class_weights": class_weights if a.balanced_classes else None,
    }
    torch.save(mlp_bundle, run / "mlp_bundle.pt")
    torch.save(knn_bundle, run / "knn_bundle.pt")

    # 4) Écrire les traces d'évaluation : courbe, scores par classe et confusions.
    # Le rapport détaillé principal porte sur le MLP ; les métriques globales du k-NN
    # figurent aussi dans rst_step3_gpu.txt et run_history.csv.
    pd.DataFrame(curve).to_csv(run / "courbe_entrainement.csv", index=False)
    rep = classification_report(yte, p_mlp, target_names=labels, digits=3, zero_division=0, output_dict=True)
    scores = pd.DataFrame(rep).T.loc[labels, ["precision", "recall", "f1-score", "support"]]
    scores.index.name = "classe"
    scores.to_csv(run / "scores_par_lettre.csv")
    cm = pd.DataFrame(confusion_matrix(yte, p_mlp, labels=range(n_cls)), index=labels, columns=labels)
    cm.index.name = "vraie \\ predite"
    cm.to_csv(run / "confusions.csv")
    pd.DataFrame({
        "classe": labels,
        "n_train": train_counts.astype(int),
        "poids_inverse_frequence": class_weights,
        "poids_applique_loss_mlp": bool(a.balanced_classes),
    }).to_csv(run / "poids_classes_train.csv", index=False)
    pairs = [(int(cm.iloc[i, j]), labels[i], labels[j]) for i in range(n_cls)
             for j in range(n_cls) if i != j and cm.iloc[i, j] > 0]
    top = sorted(pairs, reverse=True)[:10]

    lines = [
        f"RESULTATS ETAPE 3 (GPU) - run {stamp}",
        f"Appareil : {device}  |  GPU : {gpu_name}  |  PyTorch {torch.__version__}",
        f"Donnees : {a.data}",
        f"Decoupage : {split_description}",
        f"Train : {tr.sum()}  |  val : {va.sum()}  |  test : {te.sum()}  |  lettres : {n_cls}",
        f"Ponderation MLP : {'oui, poids calcules depuis train seulement' if a.balanced_classes else 'non'}",
        f"Ponderation des votes k-NN : {'oui, depuis train seulement' if a.balanced_classes else 'non'}",
        f"Selection d'epoque : {'macro-F1 validation' if a.select_macro_f1 else 'accuracy validation'}",
        "",
        f"k-NN (k={a.k})  : test accuracy {knn_acc:.4f}  macro-F1 {knn_f1:.4f}  ({knn_time:.1f}s)",
        f"MLP            : meilleure epoque {best_ep}, validation accuracy {best_acc:.4f}, macro-F1 {best_val_f1:.4f}",
        f"                 test accuracy {mlp_acc:.4f}  macro-F1 {mlp_f1:.4f}  ({mlp_time:.0f}s)",
        "",
        "Score par lettre (MLP, test) :",
        scores.round(3).to_string(),
        "",
        "Confusions les plus frequentes (vraie -> predite : nombre) :",
    ] + [f"  {v} -> {p} : {n}" for n, v, p in top] + ["", f"Fichiers : {run}"]
    (run / "rst_step3_gpu.txt").write_text("\n".join(lines), encoding="utf-8")

    hist = pd.DataFrame([{
        "run": stamp, "appareil": str(device), "donnees": a.data, "n_test": int(te.sum()),
        "n_train": int(tr.sum()), "n_val": int(va.sum()),
        "train_frac_demande": a.train_frac, "val_frac_demande": a.val_frac,
        "test_frac_demande": a.test_frac, "graine_split": a.split_seed,
        "balanced_classes": a.balanced_classes,
        "selection_macro_f1": a.select_macro_f1,
        "knn_test_acc": round(knn_acc, 4), "knn_macro_f1": round(knn_f1, 4),
        "mlp_epoque": best_ep, "mlp_val_acc": round(best_acc, 4),
        "mlp_val_macro_f1": round(best_val_f1, 4),
        "mlp_test_acc": round(mlp_acc, 4), "mlp_macro_f1": round(mlp_f1, 4),
        "temps_mlp_s": round(mlp_time, 1)}])
    hist_path = out / "run_history.csv"
    if hist_path.exists():
        previous = pd.read_csv(hist_path)
        hist = pd.concat([previous, hist], ignore_index=True, sort=False)
    hist.to_csv(hist_path, index=False)

    shutil.copy(run / "mlp_bundle.pt", out / "mlp_bundle.pt")

    print("\n".join(lines))
    print(f"\nMLP (dernier run, utilise par la webcam) : {out / 'mlp_bundle.pt'}")
    print(f"Historique            : {hist_path}")


if __name__ == "__main__":
    main()
