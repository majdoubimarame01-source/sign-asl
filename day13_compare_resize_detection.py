#!/usr/bin/env python3
"""Comparer les détections MediaPipe originales et celles des images standardisées."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from asl_pipeline.data import natural_key


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", required=True, help="CSV Day 1 calculé sur les images originales")
    parser.add_argument("--resized", required=True, help="CSV Day 1 calculé sur les images standardisées")
    parser.add_argument("--manifest", required=True, help="manifest_standardisation.csv")
    parser.add_argument("--out", required=True, help="dossier de sortie de cette comparaison")
    parser.add_argument("--threshold", type=float, default=0.40,
                        help="seuil MediaPipe utilisé pour documenter l'essai")
    parser.add_argument("--exclude-class", action="append", default=[],
                        help="classe exclue de cette vue (option répétable, ex. --exclude-class del)")
    args = parser.parse_args()
    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)

    native = pd.read_csv(args.native, usecols=["classe", "image", "statut"])
    resized = pd.read_csv(args.resized, usecols=["classe", "image", "statut"])
    manifest = pd.read_csv(args.manifest, usecols=["classe", "image_source", "image_standardisee"])

    if native.duplicated(["classe", "image"]).any():
        raise ValueError("Le CSV original contient des couples classe/image répétés.")
    if resized.duplicated(["classe", "image"]).any():
        raise ValueError("Le CSV redimensionné contient des couples classe/image répétés.")
    if manifest.duplicated(["classe", "image_standardisee"]).any():
        raise ValueError("Le manifeste contient des images standardisées répétées.")

    native = native.rename(columns={"image": "image_source", "statut": "statut_natif"})
    resized = resized.rename(columns={"image": "image_standardisee", "statut": "statut_224"})
    mapped = resized.merge(manifest, on=["classe", "image_standardisee"], how="left", validate="one_to_one")
    unmatched_manifest = int(mapped["image_source"].isna().sum())
    mapped = mapped.dropna(subset=["image_source"])
    paired = native.merge(mapped, on=["classe", "image_source"], how="inner", validate="one_to_one")
    unmatched_native = len(native) - len(paired)
    unknown_exclusions = sorted(set(args.exclude_class) - set(paired["classe"].astype(str)))
    if unknown_exclusions:
        raise ValueError(f"Classes à exclure introuvables : {unknown_exclusions}")
    if args.exclude_class:
        paired = paired[~paired["classe"].astype(str).isin(args.exclude_class)].copy()

    paired["detecte_natif"] = paired["statut_natif"].eq("ok")
    paired["detecte_224"] = paired["statut_224"].eq("ok")
    paired["cas"] = np.select(
        [paired.detecte_natif & paired.detecte_224,
         paired.detecte_natif & ~paired.detecte_224,
         ~paired.detecte_natif & paired.detecte_224],
        ["détecté dans les deux", "détecté seulement en natif", "détecté seulement en 224"],
        default="échec dans les deux",
    )
    per_class = paired.groupby("classe", as_index=False).agg(
        n_images=("image_source", "size"),
        n_detectees_natif=("detecte_natif", "sum"),
        n_detectees_224=("detecte_224", "sum"),
        n_gagnees_224=("detecte_224", lambda values: int((values & ~paired.loc[values.index, "detecte_natif"]).sum())),
        n_perdues_224=("detecte_natif", lambda values: int((values & ~paired.loc[values.index, "detecte_224"]).sum())),
    )
    per_class["taux_natif"] = per_class["n_detectees_natif"] / per_class["n_images"]
    per_class["taux_224"] = per_class["n_detectees_224"] / per_class["n_images"]
    per_class["ecart_points"] = 100 * (per_class["taux_224"] - per_class["taux_natif"])
    per_class = per_class.sort_values("classe", key=lambda col: col.map(natural_key))
    per_class.to_csv(output / "detection_par_classe.csv", index=False)
    paired.to_csv(output / "comparaison_par_image.csv", index=False)

    total = len(paired)
    native_rate = paired.detecte_natif.mean() if total else 0.0
    resized_rate = paired.detecte_224.mean() if total else 0.0
    cases = paired["cas"].value_counts().to_dict()

    fig, ax = plt.subplots(figsize=(12, 8))
    y = np.arange(len(per_class))
    ax.barh(y - .18, per_class["taux_natif"] * 100, height=.34, color="#536eaa", label="Images natives")
    ax.barh(y + .18, per_class["taux_224"] * 100, height=.34, color="#287c78", label="Images 224 × 224")
    ax.set_yticks(y, per_class["classe"])
    ax.set(xlim=(0, 100), title="Taux de détection MediaPipe par classe",
           xlabel="Images avec main détectée (%)", ylabel="Classe")
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output / "detection_native_vs_224.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 7))
    colors = ["#287c78" if value >= 0 else "#c56b35" for value in per_class["ecart_points"]]
    ax.barh(per_class["classe"], per_class["ecart_points"], color=colors)
    ax.axvline(0, color="#333333", linewidth=1)
    ax.set(title="Variation du taux de détection après standardisation",
           xlabel="Écart en points de pourcentage (224 − natif)", ylabel="Classe")
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output / "variation_detection_par_classe.png", dpi=180)
    plt.close(fig)

    report = [
        "COMPARAISON DE DÉTECTION : NATIF VS 224 × 224",
        f"Seuil MediaPipe : {args.threshold:.2f}",
        f"Images appariées : {total:,}",
        f"Lignes originales non appariées : {unmatched_native:,}",
        f"Lignes redimensionnées sans manifeste : {unmatched_manifest:,}",
        f"Classes exclues de cette vue : {', '.join(args.exclude_class) if args.exclude_class else 'aucune'}",
        f"Taux natif : {native_rate:.2%} ({int(paired.detecte_natif.sum()):,}/{total:,})",
        f"Taux 224 × 224 : {resized_rate:.2%} ({int(paired.detecte_224.sum()):,}/{total:,})",
        f"Écart : {(resized_rate - native_rate) * 100:+.2f} points",
        "",
        "Transitions par image :",
    ] + [f"  {case} : {cases.get(case, 0):,}" for case in (
        "détecté dans les deux", "détecté seulement en natif",
        "détecté seulement en 224", "échec dans les deux",
    )] + [
        "",
        "Cette comparaison mesure la détection MediaPipe. Elle ne mesure pas l'accuracy du classifieur de lettres, qui nécessitera un nouvel entraînement et une évaluation séparée.",
        "Figures : detection_native_vs_224.png, variation_detection_par_classe.png",
    ]
    (output / "rapport_comparaison_detection.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    return 1 if unmatched_manifest or unmatched_native else 0


if __name__ == "__main__":
    raise SystemExit(main())
