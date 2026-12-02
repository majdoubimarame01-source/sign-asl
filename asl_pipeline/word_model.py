"""Prétraitement temporel des séquences utilisées par le modèle de mots."""

from __future__ import annotations

import numpy as np
from .pose_data import normalize_upper_body_sequence
from .sequence_utils import N_FRAMES, resample_sequence

N_HANDS = 2
N_LANDMARKS = 21
POSITION_FEATURES = 135
BASE_FEATURES = 137
INPUT_FEATURES = BASE_FEATURES + POSITION_FEATURES
POSE_INPUT_FEATURES = 42
HANDS_ONLY_MODE = "hands_only"
HANDS_POSE_MODE = "hands_plus_upper_body_pose"


def feature_count_for_mode(feature_mode: str) -> int:
    """Retourner la largeur attendue du tenseur selon le mode du bundle."""
    if feature_mode == HANDS_ONLY_MODE:
        return INPUT_FEATURES
    if feature_mode == HANDS_POSE_MODE:
        return INPUT_FEATURES + POSE_INPUT_FEATURES
    raise ValueError(f"Mode de caractéristiques inconnu : {feature_mode}")


def combine_feature_sequences(hand_features: np.ndarray,
                              pose_features: np.ndarray) -> np.ndarray:
    """Assembler les caractéristiques mains et pose sans changer leur ordre."""
    hands = np.asarray(hand_features, dtype=np.float32)
    pose = np.asarray(pose_features, dtype=np.float32)
    if hands.ndim != 2 or hands.shape[1] != INPUT_FEATURES:
        raise ValueError(f"Mains attendues avec {INPUT_FEATURES} caractéristiques/frame.")
    if pose.ndim != 2 or pose.shape != (hands.shape[0], POSE_INPUT_FEATURES):
        raise ValueError(
            f"Pose attendue avec la forme (temps, {POSE_INPUT_FEATURES}) "
            "et la même durée que les mains."
        )
    return np.concatenate([hands, pose], axis=1).astype(np.float32)


def normalize_model_sequence(hand_landmarks: np.ndarray, hand_present: np.ndarray,
                             *, feature_mode: str = HANDS_ONLY_MODE,
                             pose_landmarks: np.ndarray | None = None,
                             pose_visibility: np.ndarray | None = None,
                             target_frames: int = N_FRAMES) -> np.ndarray:
    """Préparer une séquence exactement selon le mode déclaré par le modèle.

    L'extraction des mains et l'ajout de la pose utilisent les mêmes normaliseurs
    dans l'entraînement et l'inférence webcam. Les anciens bundles sans
    ``feature_mode`` restent en mode mains seules.
    """
    hands = normalize_sequence(hand_landmarks, hand_present, target_frames)
    if feature_mode == HANDS_ONLY_MODE:
        return hands
    if feature_mode != HANDS_POSE_MODE:
        raise ValueError(f"Mode de caractéristiques inconnu : {feature_mode}")
    if pose_landmarks is None or pose_visibility is None:
        raise ValueError("Ce modèle nécessite les landmarks du haut du corps.")
    pose = normalize_upper_body_sequence(
        pose_landmarks, pose_visibility, target_frames=target_frames
    )
    combined = combine_feature_sequences(hands, pose)
    expected = feature_count_for_mode(feature_mode)
    if combined.shape != (target_frames, expected):
        raise ValueError(f"Caractéristiques combinées invalides : {combined.shape}")
    return combined


def _interpolate_group(values: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Interpoler un groupe de caractéristiques uniquement sur ses frames visibles."""
    output = values.copy()
    indexes = np.flatnonzero(valid)
    if indexes.size == 0:
        return output
    all_indexes = np.arange(len(output))
    for feature in range(output.shape[1]):
        output[:, feature] = np.interp(
            all_indexes, indexes, values[indexes, feature]
        )
    return output


def normalize_sequence(landmarks: np.ndarray, present: np.ndarray,
                       target_frames: int = N_FRAMES) -> np.ndarray:
    """Normaliser deux mains, puis ajouter les vitesses frame par frame.

    ``landmarks`` a la forme (temps, 2, 21, 3), avec la main gauche à l'index 0
    et la droite à l'index 1. La position des points de chaque main est exprimée
    par rapport à son poignet et à la taille de la paume. La position du poignet
    par rapport à l'image garde la trajectoire globale du signe.
    """
    points = np.asarray(landmarks, dtype=np.float32)
    visible = np.asarray(present, dtype=bool)
    if points.ndim != 4 or points.shape[1:] != (N_HANDS, N_LANDMARKS, 3):
        raise ValueError("landmarks doit avoir la forme (temps, 2, 21, 3).")
    if visible.shape != points.shape[:2]:
        raise ValueError("present doit avoir la forme (temps, 2).")
    if points.shape[0] < 4:
        raise ValueError("La vidéo est trop courte : quatre frames au minimum sont requises.")
    if not np.isfinite(points).all():
        raise ValueError("Les landmarks contiennent des valeurs NaN ou infinies.")

    valid_frames = visible.any(axis=1)
    if int(valid_frames.sum()) < 4 or float(valid_frames.mean()) < 0.25:
        raise ValueError("Trop peu de frames contiennent une main détectée.")

    # La main dominante est celle qui est visible et bouge le plus dans la vidéo.
    side_scores = []
    for side in range(N_HANDS):
        side_indexes = np.flatnonzero(visible[:, side])
        motion = 0.0
        if side_indexes.size > 1:
            consecutive = side_indexes[1:] == side_indexes[:-1] + 1
            pairs = side_indexes[:-1][consecutive]
            if pairs.size:
                motion = float(np.linalg.norm(
                    points[pairs + 1, side, 0, :2] - points[pairs, side, 0, :2], axis=1
                ).sum())
        side_scores.append(float(side_indexes.size) + 10.0 * motion)
    dominant = int(np.argmax(side_scores))
    mirror_x = dominant == 0

    raw_scales = []
    for frame in range(len(points)):
        for side in range(N_HANDS):
            if visible[frame, side]:
                scale = float(np.linalg.norm(points[frame, side, 9] - points[frame, side, 0]))
                if scale > 1e-5:
                    raw_scales.append(scale)
    if not raw_scales:
        raise ValueError("Aucune taille de paume exploitable dans la séquence.")
    fallback_scale = float(np.median(raw_scales))

    base = np.zeros((len(points), BASE_FEATURES), dtype=np.float32)
    for frame in range(len(points)):
        available = np.flatnonzero(visible[frame])
        if not available.size:
            continue
        root_side = dominant if visible[frame, dominant] else int(available[0])
        root = points[frame, root_side, 0].copy()
        root_scale = float(np.linalg.norm(points[frame, root_side, 9] - root))
        scale = root_scale if root_scale > 1e-5 else fallback_scale
        if mirror_x:
            root[0] = 1.0 - root[0]
        base[frame, 132:135] = (root - np.array([0.5, 0.5, 0.0], dtype=np.float32)) / scale

        for side in range(N_HANDS):
            if not visible[frame, side]:
                continue
            hand = points[frame, side]
            local = (hand - hand[0:1]) / scale
            wrist_offset = (hand[0] - points[frame, root_side, 0]) / scale
            if mirror_x:
                local[:, 0] *= -1.0
                wrist_offset[0] *= -1.0
            start = side * N_LANDMARKS * 3
            base[frame, start:start + N_LANDMARKS * 3] = local.reshape(-1)
            wrist_start = 126 + side * 3
            base[frame, wrist_start:wrist_start + 3] = wrist_offset
            base[frame, 135 + side] = 1.0

    # Combler les frames sans main par interpolation, tout en gardant les deux
    # indicateurs de présence pour signaler les observations réellement manquantes.
    filled = base.copy()
    for side in range(N_HANDS):
        side_valid = visible[:, side]
        hand_start = side * N_LANDMARKS * 3
        filled[:, hand_start:hand_start + N_LANDMARKS * 3] = _interpolate_group(
            base[:, hand_start:hand_start + N_LANDMARKS * 3], side_valid
        )
        wrist_start = 126 + side * 3
        filled[:, wrist_start:wrist_start + 3] = _interpolate_group(
            base[:, wrist_start:wrist_start + 3], side_valid
        )
    filled[:, 132:135] = _interpolate_group(base[:, 132:135], valid_frames)
    filled[:, 135:137] = base[:, 135:137]

    sampled = resample_sequence(filled, target_frames)
    velocity = np.diff(sampled[:, :POSITION_FEATURES], axis=0, prepend=sampled[:1, :POSITION_FEATURES])
    features = np.concatenate([sampled, velocity], axis=1).astype(np.float32)
    if features.shape != (target_frames, INPUT_FEATURES) or not np.isfinite(features).all():
        raise ValueError("La normalisation a produit des caractéristiques invalides.")
    return features


