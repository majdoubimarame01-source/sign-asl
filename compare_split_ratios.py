#!/usr/bin/env python3
"""Comparer cinq proportions de découpage en réentraînant MLP et k-NN.

Chaque essai utilise le même CSV nettoyé, la même graine de blocs et la même
graine de modèle. Les ratios demandés sont appliqués au nombre de blocs par
classe ; les proportions finales en nombre d'images peuvent donc varier un peu.

Exemple :
    python compare_split_ratios.py --data "results/.../landmarks_clean.csv"
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd


RATIOS = [
    ("train_80_val_10_test_10", 0.80, 0.10, 0.10),
    ("train_75_val_15_test_10", 0.75, 0.15, 0.10),
    ("train_70_val_15_test_15", 0.70, 0.15, 0.15),
    ("train_65_val_15_test_20", 0.65, 0.15, 0.20),
    ("train_60_val_20_test_20", 0.60, 0.20, 0.20),
]


def write_summary(rows, out_dir):
    """Écrire le tableau comparatif après chaque entraînement terminé."""
    summary = pd.DataFrame(rows)
    csv_path = out_dir / "split_ratio_comparison.csv"
    summary.to_csv(csv_path, index=False)

    report = [
        "COMPARAISON DES CINQ RATIOS DE DÉCOUPAGE",
        "Ordre des ratios : train / validation / test.",
        "Les ratios sont appliqués aux blocs par classe ; les parts en nombre d'images",
        "peuvent différer légèrement, car les blocs ne contiennent pas tous le même nombre d'images.",
        "Chaque modèle a été évalué sur le jeu de test de son propre découpage.",
        "Les scores de test restent donc à interpréter avec les effectifs correspondants.",
        "",
        summary.to_string(index=False),
        "",
        f"Tableau CSV : {csv_path}",
    ]
    (out_dir / "split_ratio_comparison.txt").write_text("\n".join(report), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, help="landmarks_clean.csv issu de Day 2")
    parser.add_argument(
        "--out",
        default="results/experiments/split_ratio_comparison",
        help="dossier qui contiendra les cinq entraînements et leur comparaison",
    )
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--k", type=int, default=7)
    parser.add_argument("--seed", type=int, default=0, help="graine d'entraînement, identique pour les cinq essais")
    parser.add_argument("--split-seed", type=int, default=0, help="graine de découpage, identique pour les cinq essais")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = project_root / data_path
    if not data_path.is_file():
        parser.error(f"CSV introuvable : {data_path}")

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = project_root / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    train_script = project_root / "day3_train_gpu.py"
    results = []

    # Exécuter les cinq ratios en série : chaque sous-processus écrit ses propres
    # traces et doit terminer correctement avant d'ajouter ses scores au comparatif.
    for name, train_frac, val_frac, test_frac in RATIOS:
        run_out = out_dir / name
        command = [
            sys.executable, "-u", str(train_script),
            "--data", str(data_path),
            "--out", str(run_out),
            "--epochs", str(args.epochs),
            "--patience", str(args.patience),
            "--batch", str(args.batch),
            "--k", str(args.k),
            "--seed", str(args.seed),
            "--split-seed", str(args.split_seed),
            "--train-frac", str(train_frac),
            "--val-frac", str(val_frac),
            "--test-frac", str(test_frac),
        ]
        print(
            f"\n=== {name} | train/val/test = "
            f"{train_frac:.0%}/{val_frac:.0%}/{test_frac:.0%} ===",
            flush=True,
        )
        subprocess.run(command, cwd=project_root, check=True)

        # Lire l'historique du run qui vient de se terminer pour reporter les métriques
        # effectivement calculées, plutôt que de les recalculer dans l'orchestrateur.
        history = pd.read_csv(run_out / "run_history.csv")
        latest = history.iloc[-1]
        n_train, n_val, n_test = int(latest["n_train"]), int(latest["n_val"]), int(latest["n_test"])
        total = n_train + n_val + n_test
        results.append({
            "configuration": name,
            "train_demande_pct": round(train_frac * 100),
            "validation_demandee_pct": round(val_frac * 100),
            "test_demande_pct": round(test_frac * 100),
            "train_images": n_train,
            "validation_images": n_val,
            "test_images": n_test,
            "train_reel_pct": round(100 * n_train / total, 2),
            "validation_reelle_pct": round(100 * n_val / total, 2),
            "test_reel_pct": round(100 * n_test / total, 2),
            "knn_test_accuracy": latest["knn_test_acc"],
            "knn_macro_f1": latest["knn_macro_f1"],
            "mlp_validation_accuracy": latest["mlp_val_acc"],
            "mlp_test_accuracy": latest["mlp_test_acc"],
            "mlp_macro_f1": latest["mlp_macro_f1"],
            "mlp_best_epoch": int(latest["mlp_epoque"]),
            "output": str(run_out),
        })
        # Écrire après chaque essai terminé : le comparatif partiel reste disponible
        # si un entraînement ultérieur échoue ou est interrompu.
        write_summary(results, out_dir)

    print(f"\nComparaison complète : {out_dir / 'split_ratio_comparison.txt'}")


if __name__ == "__main__":
    main()
