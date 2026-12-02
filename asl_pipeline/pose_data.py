"""Extraction et normalisation des points du haut du corps MediaPipe Pose."""

from __future__ import annotations

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from .sequence_utils import N_FRAMES, resample_sequence


# Épaules, coudes et poignets : assez de contexte pour le mouvement des bras,
# sans ajouter les jambes ou le visage à ce pilote de trois mots.
POSE_LANDMARK_IDS = (11, 12, 13, 14, 15, 16)
POSE_LANDMARK_NAMES = ("shoulder_left", "shoulder_right", "elbow_left",
                       "elbow_right", "wrist_left", "wrist_right")
POSE_POSITION_FEATURES = len(POSE_LANDMARK_IDS) * 3
POSE_VISIBILITY_FEATURES = len(POSE_LANDMARK_IDS)
POSE_INPUT_FEATURES = POSE_POSITION_FEATURES * 2 + POSE_VISIBILITY_FEATURES


def extract_pose_frame(result) -> tuple[np.ndarray, np.ndarray]:
    """Extraire épaules, coudes et poignets d'un résultat MediaPipe Pose."""
    points = np.zeros((len(POSE_LANDMARK_IDS), 3), dtype=np.float32)
    visibility = np.zeros(len(POSE_LANDMARK_IDS), dtype=np.float32)
    if not result.pose_landmarks:
        return points, visibility
    landmarks = result.pose_landmarks[0]
    for output_index, landmark_index in enumerate(POSE_LANDMARK_IDS):
        landmark = landmarks[landmark_index]
        points[output_index] = (landmark.x, landmark.y, landmark.z)
        value = getattr(landmark, "visibility", None)
        visibility[output_index] = 1.0 if value is None else float(value)
    return points, visibility


def create_pose_landmarker(model_path: str | Path):
    """Créer le Pose Landmarker vidéo avec des seuils adaptés aux clips WLASL."""
    source = Path(model_path)
    if not source.is_file():
        raise FileNotFoundError(f"Modèle Pose Landmarker absent : {source}")
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(source)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.35,
        min_pose_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def extract_video_pose(video_path: str | Path, landmarker,
                       timestamp_offset_ms: int = 0
                       ) -> tuple[np.ndarray, np.ndarray, int]:
    """Extraire six landmarks corporels et leur visibilité de chaque frame."""
    video = Path(video_path)
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"Vidéo illisible : {video}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        fps = 30.0

    frame_points: list[np.ndarray] = []
    frame_visibility: list[np.ndarray] = []
    frame_index = 0
    last_timestamp = timestamp_offset_ms - 1
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            timestamp_ms = max(
                last_timestamp + 1,
                timestamp_offset_ms + int(frame_index * 1000.0 / fps),
            )
            last_timestamp = timestamp_ms
            result = landmarker.detect_for_video(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms
            )
            points, visibility = extract_pose_frame(result)
            frame_points.append(points)
            frame_visibility.append(visibility)
            frame_index += 1
    finally:
        capture.release()

    points_array = np.asarray(frame_points, dtype=np.float32).reshape(-1, len(POSE_LANDMARK_IDS), 3)
    visibility_array = np.asarray(frame_visibility, dtype=np.float32).reshape(-1, len(POSE_LANDMARK_IDS))
    return points_array, visibility_array, last_timestamp


def normalize_upper_body_sequence(points: np.ndarray, visibility: np.ndarray,
                                  target_frames: int = N_FRAMES,
                                  min_visibility: float = 0.35) -> np.ndarray:
    """Normaliser le haut du corps par le centre et la largeur des épaules.

    La sortie contient les positions normalisées (18), la visibilité des six
    landmarks (6), puis les vitesses des positions (18), soit 42 valeurs/frame.
    Les séquences sans épaules détectées sont gardées sous forme de zéros afin
    que leur ligne reste alignée avec les caractéristiques des mains.
    """
    coordinates = np.asarray(points, dtype=np.float32)
    confidence = np.asarray(visibility, dtype=np.float32)
    expected = (len(POSE_LANDMARK_IDS), 3)
    if coordinates.ndim != 3 or coordinates.shape[1:] != expected:
        raise ValueError(f"points doit avoir la forme (temps, {expected[0]}, 3).")
    if confidence.shape != coordinates.shape[:2]:
        raise ValueError("visibility doit avoir la forme (temps, 6).")
    if len(coordinates) < 2 or target_frames < 2:
        raise ValueError("La séquence doit avoir au moins deux frames.")
    if not np.isfinite(coordinates).all() or not np.isfinite(confidence).all():
        raise ValueError("La pose contient des valeurs NaN ou infinies.")

    # Les deux épaules définissent un repère stable pour comparer l'échelle et
    # la position des bras d'une vidéo à l'autre.
    shoulders_visible = (
        (confidence[:, 0] >= min_visibility)
        & (confidence[:, 1] >= min_visibility)
    )
    positions = np.zeros((len(coordinates), POSE_POSITION_FEATURES), dtype=np.float32)
    point_visible = np.zeros((len(coordinates), POSE_VISIBILITY_FEATURES), dtype=np.float32)
    valid_pose_frames = np.zeros(len(coordinates), dtype=bool)

    for frame_index in np.flatnonzero(shoulders_visible):
        left_shoulder = coordinates[frame_index, 0]
        right_shoulder = coordinates[frame_index, 1]
        shoulder_center = (left_shoulder + right_shoulder) * 0.5
        shoulder_width = float(np.linalg.norm(left_shoulder[:2] - right_shoulder[:2]))
        if shoulder_width <= 1e-5:
            continue
        valid_pose_frames[frame_index] = True
        for landmark_index in range(len(POSE_LANDMARK_IDS)):
            if confidence[frame_index, landmark_index] < min_visibility:
                continue
            start = landmark_index * 3
            positions[frame_index, start:start + 3] = (
                coordinates[frame_index, landmark_index] - shoulder_center
            ) / shoulder_width
            point_visible[frame_index, landmark_index] = 1.0

    if int(valid_pose_frames.sum()) < 2:
        return np.zeros((target_frames, POSE_INPUT_FEATURES), dtype=np.float32)

    # Interpoler séparément les points visibles; les masques de visibilité
    # restent explicites pour que le modèle distingue une absence d'une pose.
    filled_positions = positions.copy()
    all_frames = np.arange(len(coordinates))
    for landmark_index in range(len(POSE_LANDMARK_IDS)):
        valid = (point_visible[:, landmark_index] > 0) & valid_pose_frames
        indexes = np.flatnonzero(valid)
        if indexes.size == 1:
            start = landmark_index * 3
            filled_positions[:, start:start + 3] = positions[indexes[0], start:start + 3]
        elif indexes.size >= 2:
            start = landmark_index * 3
            for coordinate_index in range(3):
                feature_index = start + coordinate_index
                filled_positions[:, feature_index] = np.interp(
                    all_frames, indexes, positions[indexes, feature_index]
                )
    sampled_positions = resample_sequence(filled_positions, target_frames)
    sampled_visibility = resample_sequence(point_visible, target_frames)
    velocity = np.diff(
        sampled_positions, axis=0, prepend=sampled_positions[:1]
    )
    features = np.concatenate(
        [sampled_positions, sampled_visibility, velocity], axis=1
    ).astype(np.float32)
    if features.shape != (target_frames, POSE_INPUT_FEATURES) or not np.isfinite(features).all():
        raise ValueError("La normalisation de la pose a produit des caractéristiques invalides.")
    return features
