"""Références DTW des 14 signes dynamiques copiées depuis le projet source."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastdtw import fastdtw


# Même graphe de connexions que MediaPipe Holistic, ordonné comme dans HandModel.
HAND_CONNECTIONS = tuple(sorted((
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
)))
SRC = np.asarray([edge[0] for edge in HAND_CONNECTIONS], dtype=np.int64)
DST = np.asarray([edge[1] for edge in HAND_CONNECTIONS], dtype=np.int64)
MAX_REFERENCE_FRAMES = 20
MIN_POSE_VISIBILITY = 0.35
BODY_FEATURE_DIM = 14


@dataclass(frozen=True)
class WordReference:
    label: str
    video_id: str
    left: np.ndarray
    right: np.ndarray
    has_left: bool
    has_right: bool
    body: np.ndarray


@dataclass(frozen=True)
class WordPrediction:
    label: str | None
    distance: float
    margin: float
    accepted: bool
    second_label: str | None
    second_distance: float
    reason: str
    candidate_label: str | None = None


def _load_landmarks(path: Path) -> np.ndarray:
    with path.open("rb") as stream:
        values = np.asarray(pickle.load(stream), dtype=np.float32)
    if values.size == 0:
        return np.empty((0, 63), dtype=np.float32)
    if values.ndim == 1:
        if values.size % 63:
            raise ValueError(f"Landmarks invalides : {path}")
        values = values.reshape(-1, 63)
    if values.ndim != 2 or values.shape[1] != 63:
        raise ValueError(f"Landmarks attendus en (n, 63) : {path}, reçu {values.shape}")
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def _load_pose(path: Path) -> np.ndarray:
    """Charge 33 repères Pose par frame, au format x, y, z, visibilité."""
    with path.open("rb") as stream:
        values = np.asarray(pickle.load(stream), dtype=np.float32)
    if values.size == 0:
        return np.empty((0, 132), dtype=np.float32)
    if values.ndim == 1:
        if values.size % 132:
            raise ValueError(f"Pose invalide : {path}")
        values = values.reshape(-1, 132)
    if values.ndim != 2 or values.shape[1] != 132:
        raise ValueError(f"Pose attendue en (n, 132) : {path}, reçu {values.shape}")
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0)


def _body_embedding(pose_frames: np.ndarray, left_frames: np.ndarray,
                    right_frames: np.ndarray) -> np.ndarray:
    """Décrit coudes et position des poignets par rapport aux épaules.

    Le vecteur par frame contient les deux coudes (6 valeurs), les deux poignets
    issus du détecteur de mains (6), puis deux masques de présence. Les épaules
    servent d'origine et d'échelle, sans ajouter des coordonnées quasi constantes.
    """
    poses = np.asarray(pose_frames, dtype=np.float32).reshape(-1, 33, 4)
    left = np.asarray(left_frames, dtype=np.float32).reshape(-1, 63)
    right = np.asarray(right_frames, dtype=np.float32).reshape(-1, 63)
    if len(poses) != len(left) or len(poses) != len(right):
        raise ValueError("Pose et mains doivent contenir le même nombre de frames")

    embeddings: list[np.ndarray] = []
    for pose, left_hand, right_hand in zip(poses, left, right):
        shoulders = pose[[11, 12]]
        if np.min(shoulders[:, 3]) < MIN_POSE_VISIBILITY:
            continue
        center = np.mean(shoulders[:, :3], axis=0)
        scale = float(np.linalg.norm(shoulders[0, :2] - shoulders[1, :2]))
        if not np.isfinite(scale) or scale < 0.02:
            continue

        elbows = (pose[[13, 14], :3] - center) / scale
        wrist_positions: list[np.ndarray] = []
        hand_presence: list[float] = []
        for hand in (left_hand, right_hand):
            present = bool(np.any(np.abs(hand) > 1e-8))
            hand_presence.append(float(present))
            if present:
                wrist_positions.append((hand.reshape(21, 3)[0] - center) / scale)
            else:
                wrist_positions.append(np.zeros(3, dtype=np.float32))
        embeddings.append(np.concatenate((
            elbows.reshape(-1), wrist_positions[0], wrist_positions[1],
            np.asarray(hand_presence, dtype=np.float32),
        )).astype(np.float32))

    if len(embeddings) > MAX_REFERENCE_FRAMES:
        take = np.linspace(0, len(embeddings) - 1, MAX_REFERENCE_FRAMES, dtype=np.int64)
        embeddings = [embeddings[index] for index in take]
    return np.asarray(embeddings, dtype=np.float32).reshape(-1, BODY_FEATURE_DIM)


def _mirror_body_embedding(frames: np.ndarray) -> np.ndarray:
    """Retourne horizontalement les coordonnées du corps pour tolérer le miroir webcam."""
    mirrored = np.asarray(frames, dtype=np.float32).reshape(-1, BODY_FEATURE_DIM).copy()
    elbows = mirrored[:, :6].reshape(-1, 2, 3)
    elbows[:, :, 0] *= -1
    elbows = elbows[:, ::-1, :]
    wrists = mirrored[:, 6:12].reshape(-1, 2, 3)
    wrists[:, :, 0] *= -1
    wrists = wrists[:, ::-1, :]
    presence = mirrored[:, 12:14][:, ::-1]
    mirrored[:, :6] = elbows.reshape(-1, 6)
    mirrored[:, 6:12] = wrists.reshape(-1, 6)
    mirrored[:, 12:14] = presence
    return mirrored


def _hand_embedding(frames: np.ndarray) -> np.ndarray:
    """Convertit une suite de 21×3 points en vecteurs d'angles à 441 valeurs."""
    frames = np.asarray(frames, dtype=np.float32).reshape(-1, 63)
    present = np.any(np.abs(frames) > 1e-8, axis=1)
    frames = frames[present]
    if len(frames) > MAX_REFERENCE_FRAMES:
        take = np.linspace(0, len(frames) - 1, MAX_REFERENCE_FRAMES, dtype=np.int64)
        frames = frames[take]

    embeddings: list[np.ndarray] = []
    for frame in frames:
        points = frame.reshape(21, 3).astype(np.float64, copy=False)
        vectors = points[DST] - points[SRC]
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        valid = norms[:, 0] > 0
        unit = np.zeros_like(vectors)
        unit[valid] = vectors[valid] / norms[valid]
        angles = np.arccos(np.clip(unit @ unit.T, -1.0, 1.0))
        np.fill_diagonal(angles, 0.0)
        angles[~valid, :] = 0.0
        angles[:, ~valid] = 0.0
        embeddings.append(angles.astype(np.float32).ravel())
    return np.asarray(embeddings, dtype=np.float32).reshape(-1, 441)


def _is_present(frames: np.ndarray) -> bool:
    return bool(np.any(np.abs(np.asarray(frames)) > 1e-8))


def _distance(first: np.ndarray, second: np.ndarray) -> float:
    """DTW moyen par paire alignée, moins dépendant de la durée du signe."""
    if len(first) == 0 or len(second) == 0:
        return float("inf")
    total, path = fastdtw(first, second, dist=lambda a, b: float(np.linalg.norm(a - b)))
    return float(total / max(1, len(path)))


class DynamicWordRecognizer:
    """Comparateur DTW avec rejet par distance et marge entre deux mots."""

    def __init__(self, references_dir: str | Path):
        root = Path(references_dir)
        self.references: list[WordReference] = []
        video_dirs = [
            video_dir
            for class_dir in sorted(path for path in root.iterdir() if path.is_dir())
            for video_dir in sorted(path for path in class_dir.iterdir() if path.is_dir())
            if (video_dir / f"lh_{video_dir.name}.pickle").is_file()
            and (video_dir / f"rh_{video_dir.name}.pickle").is_file()
        ]
        pose_flags = [(video_dir / f"pose_{video_dir.name}.pickle").is_file()
                      for video_dir in video_dirs]
        if any(pose_flags) and not all(pose_flags):
            raise ValueError(
                f"Références mélangées dans {root}: chaque vidéo doit contenir pose_<id>.pickle, "
                "ou aucune ne doit en contenir."
            )
        self.uses_body = bool(pose_flags and all(pose_flags))

        for video_dir in video_dirs:
            class_dir = video_dir.parent
            video_id = video_dir.name
            left_raw = _load_landmarks(video_dir / f"lh_{video_id}.pickle")
            right_raw = _load_landmarks(video_dir / f"rh_{video_id}.pickle")
            left_emb, right_emb = _hand_embedding(left_raw), _hand_embedding(right_raw)
            if len(left_emb) == 0 and len(right_emb) == 0:
                continue
            body_emb = np.empty((0, BODY_FEATURE_DIM), dtype=np.float32)
            if self.uses_body:
                pose_raw = _load_pose(video_dir / f"pose_{video_id}.pickle")
                if len(pose_raw) != len(left_raw) or len(pose_raw) != len(right_raw):
                    raise ValueError(f"Mauvais alignement pose/mains pour {class_dir.name}/{video_id}")
                body_emb = _body_embedding(pose_raw, left_raw, right_raw)
                if len(body_emb) == 0:
                    continue
            self.references.append(WordReference(
                label=class_dir.name,
                video_id=video_id,
                left=left_emb,
                right=right_emb,
                has_left=len(left_emb) > 0,
                has_right=len(right_emb) > 0,
                body=body_emb,
            ))
        if not self.references:
            raise FileNotFoundError(f"Aucune référence DTW lisible dans {root}")

    @property
    def labels(self) -> list[str]:
        return sorted({reference.label for reference in self.references})

    @property
    def reference_ids(self) -> dict[str, set[str]]:
        result: dict[str, set[str]] = {}
        for reference in self.references:
            result.setdefault(reference.label, set()).add(reference.video_id)
        return result

    def predict(
        self,
        left_frames: list[np.ndarray],
        right_frames: list[np.ndarray],
        max_distance: float = 24.0,
        min_margin: float = 0.08,
        body_frames: list[np.ndarray] | None = None,
        body_weight: float = 2.0,
    ) -> WordPrediction:
        left = _hand_embedding(np.asarray(left_frames, dtype=np.float32).reshape(-1, 63))
        right = _hand_embedding(np.asarray(right_frames, dtype=np.float32).reshape(-1, 63))
        has_left, has_right = len(left) > 0, len(right) > 0
        if not has_left and not has_right:
            return WordPrediction(None, float("inf"), 0.0, False, None, float("inf"), "aucune main")
        body = np.empty((0, BODY_FEATURE_DIM), dtype=np.float32)
        if self.uses_body:
            if body_frames is None:
                return WordPrediction(None, float("inf"), 0.0, False, None,
                                      float("inf"), "repères du corps absents")
            body = _body_embedding(np.asarray(body_frames, dtype=np.float32).reshape(-1, 132),
                                   np.asarray(left_frames, dtype=np.float32).reshape(-1, 63),
                                   np.asarray(right_frames, dtype=np.float32).reshape(-1, 63))
            if len(body) == 0:
                return WordPrediction(None, float("inf"), 0.0, False, None,
                                      float("inf"), "épaules non détectées")

        # Les références Holistic et le détecteur Tasks peuvent inverser gauche/droite.
        # Le second essai ne change pas la forme, il tolère uniquement cette convention.
        class_distances: dict[str, list[float]] = {}
        for reference in self.references:
            if (has_left, has_right) == (reference.has_left, reference.has_right):
                pairs = [(left, reference.left)] if has_left else []
                if has_right:
                    pairs.append((right, reference.right))
                direct = sum(_distance(query, template) for query, template in pairs)
                swapped = float("inf")
                if has_left and has_right:
                    swapped = _distance(left, reference.right) + _distance(right, reference.left)
                distance = min(direct, swapped)
            elif has_left and not has_right and (reference.has_left != reference.has_right):
                template = reference.left if reference.has_left else reference.right
                distance = _distance(left, template)
            elif has_right and not has_left and (reference.has_left != reference.has_right):
                template = reference.left if reference.has_left else reference.right
                distance = _distance(right, template)
            else:
                distance = float("inf")
            if self.uses_body and body_weight > 0:
                body_direct = _distance(body, reference.body)
                body_mirrored = _distance(_mirror_body_embedding(body), reference.body)
                distance += body_weight * min(body_direct, body_mirrored)
            class_distances.setdefault(reference.label, []).append(distance)

        ranked = sorted(
            ((min(values), label) for label, values in class_distances.items() if values),
            key=lambda item: item[0],
        )
        if not ranked or not np.isfinite(ranked[0][0]):
            return WordPrediction(None, float("inf"), 0.0, False, None, float("inf"), "aucune référence compatible")
        best_distance, best_label = ranked[0]
        second_distance, second_label = ranked[1] if len(ranked) > 1 else (float("inf"), None)
        margin = (
            1.0 if not np.isfinite(second_distance)
            else max(0.0, (second_distance - best_distance) / max(second_distance, 1e-8))
        )
        accepted = best_distance <= max_distance and margin >= min_margin
        if best_distance > max_distance:
            reason = "distance trop élevée"
        elif margin < min_margin:
            reason = "marge trop faible"
        else:
            reason = "accepté"
        return WordPrediction(best_label if accepted else None, best_distance, margin,
                              accepted, second_label, second_distance, reason,
                              candidate_label=best_label)

