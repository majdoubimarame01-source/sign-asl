"""Normalisation commune des landmarks et définition du MLP."""

from __future__ import annotations

import numpy as np
import torch.nn as nn


def normalize_hands(pts: np.ndarray, is_left: np.ndarray) -> np.ndarray:
    """Centrer, mettre à l'échelle et orienter les landmarks de chaque main.

    Le poignet devient l'origine, la distance poignet-base du majeur fixe l'échelle,
    puis les mains gauches sont réfléchies pour rapprocher les deux orientations.
    Chaque main produit ainsi 21 points × 3 coordonnées = 63 caractéristiques.
    """
    points = np.asarray(pts, dtype=np.float32)
    left = np.asarray(is_left, dtype=bool)
    if points.ndim != 3 or points.shape[1:] != (21, 3):
        raise ValueError(f"Expected landmarks with shape (n, 21, 3); got {points.shape}")
    if left.shape != (len(points),):
        raise ValueError(f"Expected one handedness value per sample; got {left.shape}")
    if not np.isfinite(points).all():
        raise ValueError("Landmarks contain NaN or infinite values")

    # Retirer la position absolue de la main dans l'image en plaçant le poignet à 0.
    normalized = points - points[:, :1, :]
    # Le landmark 9 correspond à la base du majeur ; sa distance au poignet sert
    # d'échelle de référence, pour réduire l'effet de la taille de la main à l'écran.
    scale = np.linalg.norm(normalized[:, 9, :], axis=1)
    if np.any(scale < 1e-6):
        raise ValueError("Cannot normalize a hand whose wrist-to-middle-MCP scale is zero")
    normalized /= scale[:, None, None]
    # Retourner l'axe horizontal des mains gauches pour une représentation commune.
    normalized[left, :, 0] *= -1
    return normalized.reshape(len(points), 63)


def build_mlp(n_classes: int) -> nn.Sequential:
    """Construire le perceptron multicouche partagé entre entraînement et évaluation."""
    if n_classes < 2:
        raise ValueError("The classifier requires at least two classes")
    # Deux couches cachées apprennent les motifs de forme ; BatchNorm et Dropout
    # régularisent l'apprentissage, la dernière couche émet un score par classe.
    return nn.Sequential(
        nn.Linear(63, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(128, n_classes),
    )
