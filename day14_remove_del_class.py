#!/usr/bin/env python3
"""Créer une copie A–Z du dataset standardisé, sans modifier la source."""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        default="results/experiments/dataset_resize_2026-11-23_13-51-28/images_224x224",
        help="dossier standardisé contenant les classes A–Z et del",
    )
    parser.add_argument("--out", default=None, help="nouveau dossier A–Z à créer")
    args = parser.parse_args()

    source = Path(args.source)
    if not source.is_dir():
        parser.error(f"Dossier source introuvable : {source}")
    class_dirs = {path.name: path for path in source.iterdir() if path.is_dir()}
    letters = [chr(code) for code in range(ord("A"), ord("Z") + 1)]
    missing = [letter for letter in letters if letter not in class_dirs]
    if missing:
        parser.error(f"Classes manquantes dans la source : {missing}")
    if "del" not in class_dirs:
        parser.error("La classe 'del' est absente; cette source semble déjà filtrée.")

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output = Path(args.out) if args.out else source.parent / f"images_224x224_A-Z_{stamp}"
    if output.exists():
        parser.error(f"Le dossier de sortie existe déjà : {output}")
    output.mkdir(parents=True)

    rows = []
    for letter in letters:
        src = class_dirs[letter]
        dst = output / letter
        shutil.copytree(src, dst, copy_function=shutil.copy2)
        source_count = sum(1 for path in src.iterdir() if path.is_file())
        output_count = sum(1 for path in dst.iterdir() if path.is_file())
        rows.append({
            "classe": letter,
            "images_source": source_count,
            "images_copie": output_count,
            "controle_nombre": source_count == output_count,
        })
        print(f"{letter}: {output_count} images copiées", flush=True)

    counts = pd.DataFrame(rows)
    if not counts["controle_nombre"].all():
        raise RuntimeError("Le nombre d'images copié ne correspond pas à la source.")
    counts.to_csv(output.parent / "effectifs_classes_A-Z.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 7))
    ordered = counts.sort_values("images_copie")
    bars = ax.barh(ordered["classe"], ordered["images_copie"], color="#287c78")
    mean = ordered["images_copie"].mean()
    ax.axvline(mean, color="#c56b35", linestyle="--", linewidth=1.6,
               label=f"Moyenne : {mean:,.0f}")
    for bar, value in zip(bars, ordered["images_copie"]):
        ax.text(value + ordered["images_copie"].max() * .008,
                bar.get_y() + bar.get_height() / 2, f"{value:,}", va="center", fontsize=8)
    ax.set(title="Effectifs des classes A–Z après exclusion de del",
           xlabel="Nombre d'images", ylabel="Classe")
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    chart = output.parent / "equilibre_classes_A-Z.png"
    fig.savefig(chart, dpi=180)
    plt.close(fig)

    minimum = int(counts["images_copie"].min())
    maximum = int(counts["images_copie"].max())
    removed = sum(1 for path in class_dirs["del"].iterdir() if path.is_file())
    report = [
        "COPIE DU DATASET ASL SANS LA CLASSE del",
        f"Source conservée : {source.resolve()}",
        f"Nouvelle copie : {output.resolve()}",
        "Classes conservées : A à Z (26 classes)",
        f"Classe exclue de cette copie : del ({removed:,} images)",
        f"Total A–Z : {int(counts['images_copie'].sum()):,} images",
        f"Effectif A–Z : min {minimum:,}, max {maximum:,}, ratio max/min {maximum / minimum:.3f}",
        "Rééquilibrage : non effectué; les effectifs des 26 lettres restent ceux de la source.",
        "Contrôle : le nombre de fichiers par classe A–Z correspond à la source.",
        "",
        f"Tableau : {output.parent / 'effectifs_classes_A-Z.csv'}",
        f"Graphique : {chart}",
    ]
    report_path = output.parent / "rapport_filtre_del.txt"
    report_path.write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
