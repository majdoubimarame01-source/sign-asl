"""Fonctions partagées pour les séquences temporelles de landmarks."""

from __future__ import annotations

import numpy as np


N_FRAMES = 32


def resample_sequence(sequence: np.ndarray, target_frames: int = N_FRAMES) -> np.ndarray:
    """Rééchantillonner une séquence sur une grille temporelle fixe."""
    values = np.asarray(sequence, dtype=np.float32)
    if values.ndim != 2 or values.shape[0] < 2:
        raise ValueError("La séquence doit avoir au moins deux frames et deux dimensions.")
    if target_frames < 2:
        raise ValueError("target_frames doit être supérieur ou égal à 2.")
    if not np.isfinite(values).all():
        raise ValueError("La séquence contient des valeurs NaN ou infinies.")

    source_time = np.linspace(0.0, 1.0, values.shape[0], dtype=np.float32)
    target_time = np.linspace(0.0, 1.0, target_frames, dtype=np.float32)
    output = np.empty((target_frames, values.shape[1]), dtype=np.float32)
    for feature in range(values.shape[1]):
        output[:, feature] = np.interp(target_time, source_time, values[:, feature])
    return output
