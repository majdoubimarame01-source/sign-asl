"""Fonctions communes de tri, de regroupement et de découpage des données."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

COORD_COLS = [f"{axis}{index}" for index in range(21) for axis in ("x", "y", "z")]
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def natural_key(value: Any) -> tuple[tuple[int, Any], ...]:
    """Trier les noms comme un humain : ``image2`` vient avant ``image10``."""
    parts = re.split(r"(\d+)", str(value))
    return tuple((1, int(part)) if part.isdigit() else (0, part.casefold()) for part in parts)


def sort_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Rendre l'ordre des lignes stable, quel que soit l'ordre des workers."""
    if df.empty:
        return df.reset_index(drop=True)
    order = sorted(
        range(len(df)),
        key=lambda pos: (str(df.iloc[pos]["classe"]).casefold(), natural_key(df.iloc[pos]["image"])),
    )
    return df.iloc[order].reset_index(drop=True)


def make_groups(
    df: pd.DataFrame,
    n_blocks: int = 20,
    source_dir: str | Path | None = None,
) -> np.ndarray:
    """Créer des identifiants de blocs stables séparément pour chaque classe.

    Si ``source_dir`` est fourni, toutes les images du dossier sont utilisées, y compris
    celles dont MediaPipe a échoué. Une image ratée conserve ainsi la place qu'elle
    aurait eue dans le bloc si les landmarks avaient été détectés. Sans dossier source,
    les noms présents dans le tableau servent de base.

    Les blocs reposent sur l'ordre des noms de fichiers : ils ne représentent pas des
    personnes ou des sessions, sauf si les noms ou la structure des sources le garantissent.
    """
    if n_blocks < 2:
        raise ValueError("n_blocks must be at least 2")
    required = {"classe", "image"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns for block assignment: {sorted(missing)}")

    groups = np.empty(len(df), dtype=object)
    source = Path(source_dir) if source_dir is not None else None
    work = df[["classe", "image"]].copy()
    work["_position"] = np.arange(len(df))

    for class_name, class_rows in work.groupby("classe", sort=False):
        # Utiliser de préférence la liste complète des fichiers originaux pour que
        # les échecs de détection ne déplacent pas les frontières des blocs.
        if source is not None:
            class_dir = source / str(class_name)
            if not class_dir.is_dir():
                raise ValueError(f"Source class directory not found: {class_dir}")
            names = sorted(
                (p.name for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT),
                key=natural_key,
            )
        else:
            names = sorted(class_rows["image"].astype(str).unique(), key=natural_key)

        if not names:
            raise ValueError(f"No source images found for class {class_name!r}")
        name_to_group = {}
        # Distribuer l'ordre naturel en blocs contigus et conserver le dernier bloc,
        # qui peut être plus petit à cause de la division entière.
        block_size = max(1, len(names) // n_blocks)
        for position, name in enumerate(names):
            block_number = min(position // block_size, n_blocks - 1)
            name_to_group[name] = f"{class_name}_{block_number}"

        for position, image_name in zip(class_rows["_position"], class_rows["image"]):
            name = str(image_name)
            if name not in name_to_group:
                raise ValueError(
                    f"Image {name!r} from class {class_name!r} is absent from source directory {source}"
                )
            groups[int(position)] = name_to_group[name]
    return groups


def split_by_group(
    df: pd.DataFrame,
    seed: int = 0,
    train_frac: float = 0.65,
    val_frac: float = 0.15,
    test_frac: float = 0.20,
) -> np.ndarray:
    """Répartir les lignes valides sans jamais diviser un bloc entre ensembles.

    Les échecs doivent être retirés avant l'appel. Ils peuvent servir à construire
    les identifiants stables dans ``make_groups``, mais ne reçoivent jamais de split.
    Pour chaque classe, la fonction mélange les identifiants de bloc avec une graine
    fixe, puis réserve d'abord les blocs de test et de validation ; le reste va au train.
    Les ratios demandés portent sur les blocs, pas exactement sur le nombre d'images.
    """
    required = {"classe", "_g", "statut"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing columns for group splitting: {sorted(missing)}")
    if df.empty:
        raise ValueError("No valid rows are available to split.")

    invalid = df["statut"].isna() | df["statut"].ne("ok")
    if invalid.any():
        raise ValueError(
            f"split_by_group received {int(invalid.sum())} invalid row(s); "
            "remove MediaPipe failures before splitting."
        )
    if df[["classe", "_g"]].isna().any().any():
        raise ValueError("Every valid row must have a class and a block ID.")

    fractions = (train_frac, val_frac, test_frac)
    if any(not 0 < fraction < 1 for fraction in fractions) or not np.isclose(sum(fractions), 1.0):
        raise ValueError("Train, validation, and test fractions must be positive and sum to 1.")

    # Une graine rend la répartition reproductible. Chaque classe conserve ses blocs
    # dans un seul ensemble, ce qui évite qu'un bloc identique fuite entre train et test.
    rng = np.random.default_rng(seed)
    block_split: dict[tuple[object, str], str] = {}
    for class_name, rows in df.groupby("classe", sort=True):
        groups = np.asarray(sorted(rows["_g"].astype(str).unique()), dtype=object)
        if len(groups) < 3:
            raise ValueError(
                f"Class {class_name!r} has only {len(groups)} valid block(s); "
                "at least three are required for train, validation, and test."
            )

        shuffled = rng.permutation(groups)
        n_test = max(1, round(len(groups) * test_frac))
        n_val = max(1, round(len(groups) * val_frac))
        if n_test + n_val >= len(groups):
            raise ValueError(
                f"Not enough blocks to create all three splits for class {class_name!r} "
                "with the requested fractions."
            )

        for group in shuffled[:n_test]:
            block_split[(class_name, str(group))] = "test"
        for group in shuffled[n_test:n_test + n_val]:
            block_split[(class_name, str(group))] = "val"
        for group in shuffled[n_test + n_val:]:
            block_split[(class_name, str(group))] = "train"

    return np.asarray(
        [block_split[(class_name, str(group))]
         for class_name, group in zip(df["classe"], df["_g"])],
        dtype=object,
    )
