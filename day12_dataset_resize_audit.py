#!/usr/bin/env python3
"""Auditer tout le dataset et créer une copie uniforme sans rééquilibrer les classes."""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from asl_pipeline.data import IMG_EXT, natural_key
from asl_pipeline.vision import read_image, write_jpeg


def scan_dataset(root: Path) -> tuple[pd.DataFrame, list[str]]:
    """Inventorier chaque image lisible et noter les fichiers invalides."""
    rows = []
    invalid = []
    class_dirs = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: natural_key(p.name))
    for class_dir in class_dirs:
        files = sorted(
            (p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT),
            key=lambda p: natural_key(str(p.relative_to(root))),
        )
        for index, path in enumerate(files, start=1):
            try:
                with Image.open(path) as image:
                    width, height = image.size
                    image_format = image.format or path.suffix.lower().lstrip(".")
                    image.verify()
                rows.append({
                    "classe": class_dir.name,
                    "image_source": path.name,
                    "chemin_source": str(path.relative_to(root)),
                    "largeur": int(width),
                    "hauteur": int(height),
                    "format_source": image_format,
                    "octets_source": path.stat().st_size,
                })
            except Exception as exc:  # noqa: BLE001 - consigner les fichiers illisibles
                invalid.append(f"{path.relative_to(root)}\t{type(exc).__name__}")
            if index % 2000 == 0 or index == len(files):
                print(f"Audit {class_dir.name}: {index}/{len(files)} images vérifiées", flush=True)
    return pd.DataFrame(rows), invalid


def resize_letterbox(image: np.ndarray, size: int, fill: int = 127) -> np.ndarray:
    """Mettre l'image au carré en conservant les proportions et en ajoutant des marges."""
    height, width = image.shape[:2]
    scale = min(size / width, size / height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    resized = cv2.resize(image, (new_width, new_height), interpolation=interpolation)
    canvas = np.full((size, size, 3), fill, dtype=np.uint8)
    left = (size - new_width) // 2
    top = (size - new_height) // 2
    canvas[top:top + new_height, left:left + new_width] = resized
    return canvas


def make_output_name(source_relative: str) -> str:
    """Garder un identifiant stable et éviter les collisions de noms."""
    rel = Path(source_relative)
    digest = hashlib.sha1(source_relative.replace("\\", "/").encode("utf-8")).hexdigest()[:12]
    return f"{digest}_{rel.stem[:48]}.jpg"


def save_resolution_plot(resolutions: pd.DataFrame, output: Path) -> None:
    counts = resolutions.sort_values("n_images", ascending=False)
    labels = [f"{r.largeur} × {r.hauteur}" for r in counts.itertuples()]
    total = int(counts["n_images"].sum())
    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars = ax.bar(labels, counts["n_images"], color="#536eaa")
    for bar, n in zip(bars, counts["n_images"]):
        ax.text(bar.get_x() + bar.get_width() / 2, n + total * .006,
                f"{n:,}\n{n / total:.1%}", ha="center", va="bottom", fontsize=9)
    ax.set(title="Résolutions natives des images", xlabel="Largeur × hauteur (pixels)", ylabel="Nombre d'images")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_class_plot(counts: pd.DataFrame, output: Path) -> None:
    table = counts.sort_values("classe", key=lambda s: s.map(natural_key))
    y = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.barh(y - .18, table["n_source"], height=.34, color="#536eaa", label="Source lisible")
    ax.barh(y + .18, table["n_standardise"], height=.34, color="#287c78", label="Copie standardisée")
    ax.set_yticks(y, table["classe"])
    ax.set(title="Effectifs des classes avant et après standardisation",
           xlabel="Nombre d'images", ylabel="Classe")
    ax.grid(axis="x", alpha=.2)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def save_examples(root: Path, inventory: pd.DataFrame, size: int, output: Path) -> None:
    shapes = inventory.groupby(["largeur", "hauteur"], as_index=False).size()
    shapes = shapes.sort_values("size", ascending=False).head(5)
    selected = []
    for shape in shapes.itertuples(index=False):
        candidates = inventory[(inventory.largeur == shape.largeur) & (inventory.hauteur == shape.hauteur)]
        selected.append(candidates.iloc[len(candidates) // 2])
    fig, axes = plt.subplots(len(selected), 2, figsize=(8, max(3, 2.3 * len(selected))))
    if len(selected) == 1:
        axes = np.asarray([axes])
    for row_index, row in enumerate(selected):
        image = read_image(root / row["chemin_source"])
        if image is None:
            axes[row_index, 0].set_title("Source illisible")
            axes[row_index, 1].axis("off")
            continue
        resized = resize_letterbox(image, size)
        axes[row_index, 0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axes[row_index, 0].set_title(f"Origine · {row['largeur']} × {row['hauteur']}")
        axes[row_index, 1].imshow(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))
        axes[row_index, 1].set_title(f"Standardisée · {size} × {size}")
        for axis in axes[row_index]:
            axis.axis("off")
    fig.suptitle("Exemples avant et après redimensionnement sans déformation", y=1.01)
    fig.tight_layout()
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def validate_images(folder: Path, size: int) -> tuple[pd.DataFrame, list[str]]:
    rows, invalid = [], []
    class_dirs = sorted((p for p in folder.iterdir() if p.is_dir()), key=lambda p: natural_key(p.name))
    for class_dir in class_dirs:
        files = sorted(class_dir.glob("*.jpg"), key=lambda p: natural_key(p.name))
        bad = 0
        for path in files:
            try:
                with Image.open(path) as image:
                    actual_size = image.size
                    image.verify()
                if actual_size != (size, size):
                    invalid.append(f"{path.relative_to(folder)}\ttaille {actual_size}")
                    bad += 1
            except Exception as exc:  # noqa: BLE001 - vérifier toutes les sorties
                invalid.append(f"{path.relative_to(folder)}\t{type(exc).__name__}")
                bad += 1
        rows.append({"classe": class_dir.name, "n_images": len(files), "n_invalides": bad})
        print(f"Validation {class_dir.name}: {len(files)} images, {bad} invalide(s)", flush=True)
    return pd.DataFrame(rows), invalid


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/raw/ASL_Alphabet_Dataset/asl_alphabet_train",
                        help="dossier source avec un sous-dossier par classe")
    parser.add_argument("--out", default=None, help="dossier neuf pour cette expérience")
    parser.add_argument("--size", type=int, default=224, help="taille carrée en pixels (défaut : 224)")
    args = parser.parse_args()
    if args.size < 16:
        parser.error("--size doit être au moins 16 pixels")
    root = Path(args.data)
    if not root.is_dir():
        parser.error(f"Dossier source introuvable : {root}")
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output = Path(args.out) if args.out else Path("results/experiments") / f"dataset_resize_{stamp}"
    if output.exists() and any(output.iterdir()):
        parser.error(f"Le dossier de sortie n'est pas vide : {output}")
    output.mkdir(parents=True, exist_ok=True)
    resized_root = output / f"images_{args.size}x{args.size}"

    print(f"Scan complet : {root.resolve()}", flush=True)
    inventory, source_errors = scan_dataset(root)
    if inventory.empty:
        raise SystemExit("Aucune image lisible détectée.")
    inventory.to_csv(output / "inventaire_source.csv", index=False)
    if source_errors:
        (output / "images_source_invalides.txt").write_text("\n".join(source_errors), encoding="utf-8")

    records, conversion_errors = [], []
    classes = sorted(inventory.classe.unique(), key=natural_key)
    for class_name in classes:
        class_rows = inventory[inventory.classe == class_name]
        target_dir = resized_root / class_name
        target_dir.mkdir(parents=True, exist_ok=True)
        for index, row in enumerate(class_rows.itertuples(index=False), start=1):
            source_path = root / row.chemin_source
            image = read_image(source_path)
            if image is None:
                conversion_errors.append(f"{row.chemin_source}\tlecture_cv2")
                continue
            processed = resize_letterbox(image, args.size)
            target_path = target_dir / make_output_name(row.chemin_source)
            if not write_jpeg(target_path, processed):
                conversion_errors.append(f"{row.chemin_source}\técriture_jpeg")
                continue
            records.append({
                "classe": class_name,
                "image_source": row.image_source,
                "chemin_source": row.chemin_source,
                "image_standardisee": target_path.name,
                "chemin_standardise": str(target_path.relative_to(output)),
                "largeur_source": row.largeur,
                "hauteur_source": row.hauteur,
                "largeur_sortie": args.size,
                "hauteur_sortie": args.size,
            })
            if index % 2000 == 0 or index == len(class_rows):
                print(f"Préparation {class_name}: {index}/{len(class_rows)} images", flush=True)
    manifest = pd.DataFrame(records)
    if manifest.empty:
        raise RuntimeError("Aucune image n'a été standardisée.")
    manifest.to_csv(output / "manifest_standardisation.csv", index=False)
    if conversion_errors:
        (output / "erreurs_conversion.txt").write_text("\n".join(conversion_errors), encoding="utf-8")

    source_counts = inventory.groupby("classe").size().rename("n_source")
    resized_counts = manifest.groupby("classe").size().rename("n_standardise")
    class_counts = pd.concat([source_counts, resized_counts], axis=1).fillna(0).astype(int)
    class_counts.index.name = "classe"
    class_counts.reset_index().to_csv(output / "effectifs_par_classe.csv", index=False)
    resolution_counts = (inventory.groupby(["largeur", "hauteur"], as_index=False).size()
                         .rename(columns={"size": "n_images"}))
    resolution_counts.to_csv(output / "effectifs_par_resolution.csv", index=False)

    # Valider l'ensemble du dossier transformé : dimensions, lecture et effectifs.
    validation, output_errors = validate_images(resized_root, args.size)
    validation.to_csv(output / "validation_images_standardisees.csv", index=False)
    if output_errors:
        (output / "erreurs_validation.txt").write_text("\n".join(output_errors), encoding="utf-8")

    save_resolution_plot(resolution_counts, output / "resolutions_source.png")
    save_class_plot(class_counts.reset_index(), output / "equilibre_classes.png")
    save_examples(root, inventory, args.size, output / "exemples_avant_apres.png")

    source_values = source_counts.astype(float)
    lines = [
        "AUDIT ET STANDARDISATION DU DATASET ASL",
        f"Source : {root.resolve()}",
        f"Dossier expérimental : {output.resolve()}",
        f"Images source lisibles : {len(inventory):,}",
        f"Images source invalides : {len(source_errors):,}",
        f"Classes : {len(classes)}",
        f"Résolutions natives distinctes : {len(resolution_counts)}",
        f"Résolution de sortie : {args.size} × {args.size}, letterbox sans déformation",
        f"Images standardisées : {len(manifest):,}",
        f"Erreurs de conversion : {len(conversion_errors):,}",
        f"Contrôle dimensions/lisibilité des sorties : {'OK' if not output_errors else 'ÉCHEC'}",
        f"Équilibre source : min {int(source_values.min()):,}, max {int(source_values.max()):,}, ratio max/min {source_values.max() / source_values.min():.3f}",
        "Aucun rééquilibrage de classes : chaque image lisible est conservée une seule fois.",
        "Aucun entraînement lancé.",
        "",
        "Graphiques : resolutions_source.png, equilibre_classes.png, exemples_avant_apres.png",
        "Traçabilité : inventaire_source.csv, manifest_standardisation.csv, effectifs_par_classe.csv, validation_images_standardisees.csv",
    ]
    (output / "rapport_dataset.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines), flush=True)
    return 1 if source_errors or conversion_errors or output_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
