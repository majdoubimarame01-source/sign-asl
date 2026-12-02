#!/usr/bin/env python3
"""Comparer les tests MLP avec et sans poids de classes sur le même split."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def latest_run(training_dir: Path) -> tuple[pd.Series, Path]:
    history_path = training_dir / "run_history.csv"
    history = pd.read_csv(history_path)
    if history.empty:
        raise ValueError(f"Historique vide : {history_path}")
    record = history.iloc[-1]
    return record, training_dir / "runs" / str(record["run"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--unweighted", required=True, help="sortie Day 3 sans --balanced-classes")
    parser.add_argument("--weighted", required=True, help="sortie Day 3 avec --balanced-classes")
    parser.add_argument("--out", required=True, help="dossier de sortie de la comparaison")
    args = parser.parse_args()

    unweighted, unweighted_run = latest_run(Path(args.unweighted))
    weighted, weighted_run = latest_run(Path(args.weighted))
    if bool(unweighted.get("balanced_classes", False)) or not bool(weighted.get("balanced_classes", False)):
        raise ValueError("Les dossiers fournis ne correspondent pas à un témoin puis un run pondéré.")
    for column in ("donnees", "n_train", "n_val", "n_test", "train_frac_demande",
                   "val_frac_demande", "test_frac_demande", "graine_split"):
        if unweighted[column] != weighted[column]:
            raise ValueError(f"Les runs ne partagent pas le même split ({column}).")
    if not bool(unweighted.get("selection_macro_f1", False)) or not bool(weighted.get("selection_macro_f1", False)):
        raise ValueError("Les deux runs doivent sélectionner leur époque avec le macro-F1 validation.")

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame([
        {"modele": "MLP sans pondération", "run": str(unweighted["run"]),
         "n_train": int(unweighted["n_train"]), "n_val": int(unweighted["n_val"]),
         "n_test": int(unweighted["n_test"]), "accuracy_test": float(unweighted["mlp_test_acc"]),
         "macro_f1_test": float(unweighted["mlp_macro_f1"]),
         "knn_accuracy_test": float(unweighted["knn_test_acc"]),
         "knn_macro_f1_test": float(unweighted["knn_macro_f1"]),
         "accuracy_validation": float(unweighted["mlp_val_acc"]),
         "macro_f1_validation": float(unweighted["mlp_val_macro_f1"]),
         "epoque_selectionnee": int(unweighted["mlp_epoque"])},
        {"modele": "MLP avec poids train", "run": str(weighted["run"]),
         "n_train": int(weighted["n_train"]), "n_val": int(weighted["n_val"]),
         "n_test": int(weighted["n_test"]), "accuracy_test": float(weighted["mlp_test_acc"]),
         "macro_f1_test": float(weighted["mlp_macro_f1"]),
         "knn_accuracy_test": float(weighted["knn_test_acc"]),
         "knn_macro_f1_test": float(weighted["knn_macro_f1"]),
         "accuracy_validation": float(weighted["mlp_val_acc"]),
         "macro_f1_validation": float(weighted["mlp_val_macro_f1"]),
         "epoque_selectionnee": int(weighted["mlp_epoque"])},
    ])
    delta = {column: np.nan for column in metrics.columns}
    delta["modele"] = "Écart pondéré − témoin"
    for column in ("accuracy_test", "macro_f1_test", "knn_accuracy_test", "knn_macro_f1_test",
                   "accuracy_validation", "macro_f1_validation"):
        delta[column] = metrics.iloc[1][column] - metrics.iloc[0][column]
    metrics = pd.concat([metrics, pd.DataFrame([delta])], ignore_index=True)
    metrics.to_csv(output / "comparaison_mlp_ponderee.csv", index=False)

    baseline_scores = pd.read_csv(unweighted_run / "scores_par_lettre.csv").rename(
        columns={"precision": "precision_sans_poids", "recall": "rappel_sans_poids", "f1-score": "f1_sans_poids"}
    )
    weighted_scores = pd.read_csv(weighted_run / "scores_par_lettre.csv").rename(
        columns={"precision": "precision_avec_poids", "recall": "rappel_avec_poids", "f1-score": "f1_avec_poids"}
    )
    per_class = baseline_scores[["classe", "precision_sans_poids", "rappel_sans_poids", "f1_sans_poids", "support"]].merge(
        weighted_scores[["classe", "precision_avec_poids", "rappel_avec_poids", "f1_avec_poids", "support"]],
        on="classe", suffixes=("_sans", "_avec"), validate="one_to_one",
    )
    if not per_class["support_sans"].equals(per_class["support_avec"]):
        raise ValueError("Les supports test par classe diffèrent entre les deux runs.")
    per_class["delta_f1"] = per_class["f1_avec_poids"] - per_class["f1_sans_poids"]
    per_class["delta_rappel"] = per_class["rappel_avec_poids"] - per_class["rappel_sans_poids"]
    per_class.to_csv(output / "f1_par_lettre_ponderee.csv", index=False)

    weights_path = weighted_run / "poids_classes_train.csv"
    pd.read_csv(weights_path).to_csv(output / "poids_calcules_sur_train.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    labels = ["Accuracy", "Macro-F1"]
    x = np.arange(2)
    baseline_values = metrics.iloc[0][["accuracy_test", "macro_f1_test"]].to_numpy(dtype=float) * 100
    weighted_values = metrics.iloc[1][["accuracy_test", "macro_f1_test"]].to_numpy(dtype=float) * 100
    width = .34
    bars_a = ax.bar(x - width / 2, baseline_values, width, label="Sans poids", color="#536eaa")
    bars_b = ax.bar(x + width / 2, weighted_values, width, label="Poids train", color="#287c78")
    ax.bar_label(bars_a, fmt="%.2f%%", padding=3)
    ax.bar_label(bars_b, fmt="%.2f%%", padding=3)
    ax.set_xticks(x, labels)
    ax.set_ylim(max(0, min(baseline_values.min(), weighted_values.min()) - 3), 100)
    ax.set(title="MLP sur le même test : témoin et pondéré", ylabel="Score sur le test")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "comparaison_scores_test.png", dpi=180)
    plt.close(fig)

    per_class = per_class.sort_values("classe")
    fig, ax = plt.subplots(figsize=(12, 7))
    y = np.arange(len(per_class))
    ax.barh(y - .18, per_class["f1_sans_poids"] * 100, height=.34,
            color="#536eaa", label="Sans poids")
    ax.barh(y + .18, per_class["f1_avec_poids"] * 100, height=.34,
            color="#287c78", label="Poids train")
    ax.set_yticks(y, per_class["classe"])
    ax.set_xlim(75, 100)
    ax.set(title="Macro-F1 par lettre sur le test", xlabel="F1 (%)", ylabel="Classe")
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "f1_par_lettre.png", dpi=180)
    plt.close(fig)

    top_gains = per_class.sort_values("delta_f1", ascending=False).head(5)
    top_losses = per_class.sort_values("delta_f1").head(5)
    acc_delta = (metrics.iloc[1]["accuracy_test"] - metrics.iloc[0]["accuracy_test"]) * 100
    f1_delta = (metrics.iloc[1]["macro_f1_test"] - metrics.iloc[0]["macro_f1_test"]) * 100
    knn_acc_delta = (metrics.iloc[1]["knn_accuracy_test"] - metrics.iloc[0]["knn_accuracy_test"]) * 100
    knn_f1_delta = (metrics.iloc[1]["knn_macro_f1_test"] - metrics.iloc[0]["knn_macro_f1_test"]) * 100
    lines = [
        "COMPARAISON DU MLP AVEC ET SANS POIDS DE CLASSES",
        f"Split identique : train {unweighted['train_frac_demande']:.0%} / validation {unweighted['val_frac_demande']:.0%} / test {unweighted['test_frac_demande']:.0%}, graine {int(unweighted['graine_split'])}",
        f"Échantillons : train {int(unweighted['n_train']):,}, validation {int(unweighted['n_val']):,}, test {int(unweighted['n_test']):,}",
        "Sélection de l'époque selon le macro-F1 validation dans les deux cas.",
        "Les poids sont calculés à partir des effectifs train uniquement; validation/test restent inchangés.",
        f"Accuracy test : {metrics.iloc[0]['accuracy_test']:.2%} sans poids -> {metrics.iloc[1]['accuracy_test']:.2%} pondéré ({acc_delta:+.2f} points)",
        f"Macro-F1 test : {metrics.iloc[0]['macro_f1_test']:.2%} sans poids -> {metrics.iloc[1]['macro_f1_test']:.2%} pondéré ({f1_delta:+.2f} points)",
        f"Accuracy k-NN : {metrics.iloc[0]['knn_accuracy_test']:.2%} -> {metrics.iloc[1]['knn_accuracy_test']:.2%} ({knn_acc_delta:+.2f} points)",
        f"Macro-F1 k-NN : {metrics.iloc[0]['knn_macro_f1_test']:.2%} -> {metrics.iloc[1]['knn_macro_f1_test']:.2%} ({knn_f1_delta:+.2f} points)",
        "",
        "Plus fortes hausses de F1 par lettre :",
    ] + [f"  {r.classe} : {r.f1_sans_poids:.3f} -> {r.f1_avec_poids:.3f} ({r.delta_f1 * 100:+.2f} points)"
         for r in top_gains.itertuples()] + ["", "Plus fortes baisses de F1 par lettre :"] + [
        f"  {r.classe} : {r.f1_sans_poids:.3f} -> {r.f1_avec_poids:.3f} ({r.delta_f1 * 100:+.2f} points)"
        for r in top_losses.itertuples()
    ] + [
        "",
        "Le k-NN reste mesuré dans les rapports Day 3 ; cette comparaison de classification porte sur le MLP.",
        "Figures : comparaison_scores_test.png, f1_par_lettre.png",
    ]
    (output / "rapport_comparaison_ponderation.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
