"""Prétraitement commun aux classifieurs classiques de gestes WLASL."""

from __future__ import annotations

import numpy as np


N_FRAMES = 32
INPUT_FEATURES = 272
TEMPORAL_BINS = 8
FRAMES_PER_BIN = N_FRAMES // TEMPORAL_BINS


def pool_temporal_features(sequence: np.ndarray) -> np.ndarray:
    """Réduire 32 frames en 8 moyennes temporelles, comme à l'entraînement."""
    features = np.asarray(sequence, dtype=np.float32)
    if features.shape != (N_FRAMES, INPUT_FEATURES):
        raise ValueError(
            f"Séquence attendue : ({N_FRAMES}, {INPUT_FEATURES}), reçu {features.shape}."
        )
    if not np.isfinite(features).all():
        raise ValueError("La séquence comporte des valeurs NaN ou infinies.")
    pooled = features.reshape(TEMPORAL_BINS, FRAMES_PER_BIN, INPUT_FEATURES).mean(axis=1)
    return pooled.reshape(1, -1).astype(np.float32)
