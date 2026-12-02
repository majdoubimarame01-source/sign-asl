"""Inférence de mots isolés ASL depuis une webcam ou une vidéo."""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
import torch

from .pose_data import create_pose_landmarker, extract_pose_frame
from .webcam import draw_hand, make_landmarker, select_device
from .word_model import (
    HANDS_ONLY_MODE,
    HANDS_POSE_MODE,
    N_FRAMES,
    normalize_model_sequence,
)
from .word_classical import pool_temporal_features


MIN_LIVE_WINDOW_FRAMES = 12
PREVIEW_INTERVAL_FRAMES = 4
PREVIEW_HISTORY = 5
PREVIEW_VOTES = 3
MAX_HAND_STEP = 0.35
MAX_JOINT_STEP = 0.28


@dataclass(frozen=True)
class FrameRecord:
    """Repères d'une frame conservés pendant l'acquisition d'un geste."""

    points: np.ndarray
    present: np.ndarray
    timestamp: float


@dataclass(frozen=True)
class GestureSegment:
    """Geste terminé et statistiques utilisées pour décider de l'accepter."""

    points: np.ndarray
    present: np.ndarray
    start_time: float
    end_time: float
    motion_path: float
    motion_frames: int


def extract_frame_hands(result) -> tuple[np.ndarray, np.ndarray]:
    """Placer les landmarks de chaque main dans les cases gauche et droite."""
    points = np.zeros((2, 21, 3), dtype=np.float32)
    present = np.zeros(2, dtype=bool)
    for hand_index, hand_landmarks in enumerate(result.hand_landmarks or []):
        side = hand_index
        if hand_index < len(result.handedness or []) and result.handedness[hand_index]:
            category = result.handedness[hand_index][0].category_name.strip().lower()
            side = 0 if category == "left" else 1 if category == "right" else hand_index
        if side not in (0, 1) or present[side]:
            continue
        points[side] = np.asarray(
            [[point.x, point.y, point.z] for point in hand_landmarks], dtype=np.float32
        )
        present[side] = True
    return points, present


class MotionSegmenter:
    """Machine à états avec hystérésis, filtrage du bruit et contrôle de mouvement."""

    def __init__(self, start_speed: float = 0.12, end_speed: float = 0.06,
                 quiet_seconds: float = 0.35, ready_seconds: float = 0.45,
                 min_motion_path: float = 0.025, min_motion_frames: int = 3,
                 start_window: int = 5, start_votes: int = 3,
                 preroll_frames: int = 4, max_segment_frames: int = 150,
                 occlusion_grace_seconds: float = 0.20) -> None:
        if start_speed <= end_speed or end_speed < 0:
            raise ValueError("Le seuil de départ doit dépasser le seuil de repos.")
        if min(quiet_seconds, ready_seconds, min_motion_path) <= 0:
            raise ValueError("Les durées et le mouvement minimum doivent être positifs.")
        if occlusion_grace_seconds < 0:
            raise ValueError("La tolérance d'occlusion ne peut pas être négative.")
        if start_window < 3 or not 1 <= start_votes <= start_window:
            raise ValueError("Fenêtre et nombre de votes de départ invalides.")
        self.start_speed = float(start_speed)
        self.end_speed = float(end_speed)
        self.quiet_seconds = float(quiet_seconds)
        self.ready_seconds = float(ready_seconds)
        self.min_motion_path = float(min_motion_path)
        self.occlusion_grace_seconds = float(occlusion_grace_seconds)
        self.min_motion_frames = int(min_motion_frames)
        self.start_votes = int(start_votes)
        self.max_segment_frames = int(max_segment_frames)
        self.preroll: deque[FrameRecord] = deque(maxlen=preroll_frames)
        self.speed_history: deque[tuple[float, float]] = deque(maxlen=start_window)
        self.segment: list[FrameRecord] = []
        self.previous_center: np.ndarray | None = None
        self.previous_points: np.ndarray | None = None
        self.previous_present: np.ndarray | None = None
        self.previous_time: float | None = None
        self.presence_signature: tuple[bool, bool] | None = None
        self.missing_since: float | None = None
        self.stable_since: float | None = None
        self.quiet_since: float | None = None
        self.armed = False
        self.ready = False
        self.active = False
        self.motion_path = 0.0
        self.motion_frames = 0
        self.last_discard_reason: str | None = None

    @property
    def state(self) -> str:
        """Nommer l'état courant pour l'affichage et le diagnostic."""
        if self.active:
            return "PAUSE" if self.quiet_since is not None else "GESTE EN COURS"
        if self.ready:
            return "PRÊT"
        if self.presence_signature is not None:
            return "STABILISATION"
        return "ACQUISITION DES MAINS"

    def reset(self) -> None:
        """Réinitialiser la détection, par exemple au rebobinage d'une vidéo."""
        self.preroll.clear()
        self.speed_history.clear()
        self.segment.clear()
        self.previous_center = None
        self.previous_points = None
        self.previous_present = None
        self.previous_time = None
        self.presence_signature = None
        self.missing_since = None
        self.stable_since = None
        self.quiet_since = None
        self.armed = False
        self.ready = False
        self.active = False
        self.motion_path = 0.0
        self.motion_frames = 0
        self.last_discard_reason = None

    def arm_for_isolated_video(self, points: np.ndarray, present: np.ndarray,
                               now: float) -> bool:
        """Armer sur la première main d'un clip qui contient un seul signe."""
        frame_points = np.asarray(points, dtype=np.float32)
        frame_present = np.asarray(present, dtype=bool)
        if not frame_present.any():
            return False
        record = FrameRecord(frame_points.copy(), frame_present.copy(), float(now))
        visible = np.flatnonzero(frame_present)
        self.presence_signature = tuple(bool(value) for value in frame_present)
        self.missing_since = None
        self.previous_center = frame_points[visible, 0, :2].mean(axis=0)
        self.previous_points = frame_points.copy()
        self.previous_present = frame_present.copy()
        self.previous_time = float(now)
        self.preroll.clear()
        self.preroll.append(record)
        self.armed = True
        self.ready = True
        self.active = False
        return True

    def _set_previous(self, points: np.ndarray, present: np.ndarray,
                      center: np.ndarray | None, now: float) -> None:
        self.previous_center = None if center is None else center.copy()
        self.previous_points = points.copy() if present.any() else None
        self.previous_present = present.copy() if present.any() else None
        self.previous_time = float(now) if present.any() else None

    def _measure_speed(self, points: np.ndarray, present: np.ndarray,
                       center: np.ndarray, now: float) -> tuple[float, float]:
        """Estimer la vitesse et ignorer les sauts isolés des landmarks."""
        previous_time = float(now) if self.previous_time is None else self.previous_time
        delta = max(float(now) - previous_time, 1e-3)
        wrist_speed = 0.0
        same_hands = (
            self.previous_present is not None
            and np.array_equal(present, self.previous_present)
        )
        if same_hands and self.previous_center is not None:
            wrist_step = float(np.linalg.norm(center - self.previous_center))
            if wrist_step <= MAX_HAND_STEP:
                wrist_speed = wrist_step / delta

        finger_speed = 0.0
        if self.previous_points is not None and self.previous_present is not None:
            common_hands = np.flatnonzero(present & self.previous_present)
            for side in common_hands:
                steps = np.linalg.norm(
                    points[side, :, :2] - self.previous_points[side, :, :2], axis=1
                )
                robust_step = float(np.quantile(steps, 0.70))
                if robust_step <= MAX_JOINT_STEP:
                    finger_speed = max(finger_speed, robust_step / delta)
        return max(wrist_speed, finger_speed), delta

    def _smoothed_speed(self) -> float:
        if not self.speed_history:
            return 0.0
        return float(np.median([value for value, _ in self.speed_history]))

    def _begin_segment(self) -> None:
        self.active = True
        self.armed = False
        self.ready = False
        self.segment = list(self.preroll)
        self.quiet_since = None
        self.last_discard_reason = None
        self.motion_path = 0.0
        self.motion_frames = 0
        samples = list(self.speed_history)
        for index, (speed, timestamp) in enumerate(samples):
            if speed < self.start_speed:
                continue
            if index:
                delta = max(timestamp - samples[index - 1][1], 1e-3)
            else:
                delta = 1.0 / 30.0
            self.motion_frames += 1
            self.motion_path += min(speed * delta, 0.15)

    def _make_segment(self, end_time: float) -> GestureSegment | None:
        if self.motion_frames < self.min_motion_frames:
            self.last_discard_reason = "pas assez de frames en mouvement"
            return None
        if self.motion_path < self.min_motion_path:
            self.last_discard_reason = "amplitude de mouvement trop faible"
            return None
        if len(self.segment) < 4:
            self.last_discard_reason = "geste trop court"
            return None
        return GestureSegment(
            points=np.stack([row.points for row in self.segment]),
            present=np.stack([row.present for row in self.segment]),
            start_time=self.segment[0].timestamp,
            end_time=float(end_time),
            motion_path=float(self.motion_path),
            motion_frames=int(self.motion_frames),
        )

    def flush(self) -> GestureSegment | None:
        """Terminer le dernier segment à la fin d'un fichier vidéo."""
        if not self.active:
            return None
        result = self._make_segment(self.segment[-1].timestamp)
        self.reset()
        return result

    def update(self, points: np.ndarray, present: np.ndarray, now: float
               ) -> tuple[bool, GestureSegment | None]:
        """Mettre à jour l'état; retourner le geste uniquement à sa fermeture."""
        frame_points = np.asarray(points, dtype=np.float32)
        frame_present = np.asarray(present, dtype=bool)
        if frame_points.shape != (2, 21, 3) or frame_present.shape != (2,):
            raise ValueError("Une frame doit avoir la forme (2, 21, 3) et un masque (2,).")
        timestamp = float(now)
        record = FrameRecord(frame_points.copy(), frame_present.copy(), timestamp)
        visible = np.flatnonzero(frame_present)
        self.last_discard_reason = None

        if not self.active:
            if not visible.size:
                if self.armed:
                    if self.missing_since is None:
                        self.missing_since = timestamp
                    if timestamp - self.missing_since <= self.occlusion_grace_seconds:
                        # Garder l'état prêt pendant une courte perte de détection.
                        self.preroll.append(record)
                        self.speed_history.append((0.0, timestamp))
                        return False, None
                self.missing_since = None
                self.preroll.clear()
                self.speed_history.clear()
                self.previous_center = None
                self.previous_points = None
                self.previous_present = None
                self.previous_time = None
                self.presence_signature = None
                self.stable_since = None
                self.armed = False
                self.ready = False
                return False, None

            center = frame_points[visible, 0, :2].mean(axis=0)
            signature = tuple(bool(value) for value in frame_present)
            if signature != self.presence_signature:
                self.presence_signature = signature
                self._set_previous(frame_points, frame_present, center, timestamp)
                if self.armed:
                    # Un changement de masque réinitialise la vitesse de référence,
                    # mais ne supprime pas les votes déjà accumulés.
                    self.ready = True
                    self.missing_since = None
                    self.preroll.append(record)
                    self.speed_history.append((0.0, timestamp))
                else:
                    self.preroll.clear()
                    self.preroll.append(record)
                    self.speed_history.clear()
                    self.stable_since = timestamp
                    self.ready = False
                return False, None

            speed, _ = self._measure_speed(frame_points, frame_present, center, timestamp)
            self._set_previous(frame_points, frame_present, center, timestamp)
            self.preroll.append(record)
            self.speed_history.append((speed, timestamp))
            smoothed_speed = self._smoothed_speed()

            if not self.armed:
                if smoothed_speed <= self.end_speed:
                    if self.stable_since is None:
                        self.stable_since = timestamp
                    if timestamp - self.stable_since >= self.ready_seconds:
                        self.armed = True
                        self.ready = True
                        self.speed_history.clear()
                        self.preroll.clear()
                        self.preroll.append(record)
                else:
                    self.stable_since = None
                    self.ready = False
                if not self.armed:
                    return False, None

            if (len(self.speed_history) >= self.speed_history.maxlen
                    and sum(value >= self.start_speed for value, _ in self.speed_history)
                    >= self.start_votes):
                self._begin_segment()
            return self.active, None

        # Geste déjà commencé : une détection perdue n'injecte aucune vitesse.
        self.segment.append(record)
        if visible.size:
            self.missing_since = None
            center = frame_points[visible, 0, :2].mean(axis=0)
            speed, delta = self._measure_speed(frame_points, frame_present, center, timestamp)
            self._set_previous(frame_points, frame_present, center, timestamp)
        else:
            if self.missing_since is None:
                self.missing_since = timestamp
            # Une image sans main ne doit ajouter aucun déplacement au chemin.
            speed, delta = 0.0, 1.0 / 30.0
            self._set_previous(frame_points, frame_present, None, timestamp)

        self.speed_history.append((speed, timestamp))
        smoothed_speed = self._smoothed_speed()
        if speed >= self.start_speed:
            self.motion_frames += 1
            self.motion_path += min(speed * delta, 0.15)

        brief_occlusion = (
            not visible.size
            and self.missing_since is not None
            and timestamp - self.missing_since <= self.occlusion_grace_seconds
        )
        if brief_occlusion:
            self.quiet_since = None
        elif smoothed_speed <= self.end_speed:
            if self.quiet_since is None:
                self.quiet_since = self.missing_since if self.missing_since is not None else timestamp
        else:
            self.quiet_since = None

        quiet_long_enough = (
            self.quiet_since is not None
            and timestamp - self.quiet_since >= self.quiet_seconds
        )
        segment_too_long = len(self.segment) >= self.max_segment_frames
        if not quiet_long_enough and not segment_too_long:
            return True, None

        completed = self._make_segment(timestamp)
        self.active = False
        self.segment.clear()
        self.speed_history.clear()
        self.quiet_since = None
        self.motion_path = 0.0
        self.motion_frames = 0
        if quiet_long_enough and visible.size:
            # La pause qui ferme le mot réarme immédiatement le mot suivant.
            center = frame_points[visible, 0, :2].mean(axis=0)
            self._set_previous(frame_points, frame_present, center, timestamp)
            self.presence_signature = tuple(bool(value) for value in frame_present)
            self.missing_since = None
            self.preroll.clear()
            self.preroll.append(record)
            self.armed = True
            self.ready = True
            self.stable_since = None
        else:
            self._set_previous(frame_points, frame_present, None, timestamp)
            self.presence_signature = None
            self.missing_since = None
            self.preroll.clear()
            self.armed = False
            self.ready = False
            self.stable_since = timestamp if visible.size else None
        return False, completed


def load_word_model(model_path: str | Path, device: torch.device):
    """Charger le bundle ExtraTrees conservé pour l'inférence webcam."""
    source = Path(model_path)
    if not source.is_file():
        raise FileNotFoundError(f"Modèle de mots absent : {source}")
    if source.suffix.lower() in {".joblib", ".pkl"}:
        bundle = joblib.load(source)
        required = {
            "model_type", "estimator", "classes", "threshold", "input_features",
            "n_frames", "temporal_bins", "frames_per_bin", "feature_mode",
        }
        missing = required.difference(bundle)
        if missing:
            raise ValueError(f"Bundle classique incomplet, clés manquantes : {sorted(missing)}")
        if bundle["model_type"] != "temporal_extratrees":
            raise ValueError(f"Type de modèle classique non pris en charge : {bundle['model_type']}")
        if (int(bundle["input_features"]) != 272 or int(bundle["n_frames"]) != 32
                or int(bundle["temporal_bins"]) != 8 or int(bundle["frames_per_bin"]) != 4
                or bundle["feature_mode"] != HANDS_ONLY_MODE):
            raise ValueError("Schéma du bundle ExtraTrees incompatible avec l'inférence webcam.")
        estimator = bundle["estimator"]
        if not hasattr(estimator, "predict_proba"):
            raise ValueError("Le classifieur classique doit fournir predict_proba().")
        classes = [str(value) for value in bundle["classes"]]
        if [str(value) for value in estimator.classes_] != classes:
            raise ValueError("L'ordre des classes de l'estimateur diffère de celui du bundle.")
        return estimator, None, None, classes, float(bundle["threshold"]), HANDS_ONLY_MODE
    raise ValueError("Le lanceur mots conserve uniquement le bundle ExtraTrees (.joblib).")


def load_runtime_parameters(model_path: str | Path) -> tuple[dict[str, float], float]:
    """Lire les réglages de segmentation et de rejet du bundle ExtraTrees."""
    source = Path(model_path)
    if source.suffix.lower() not in {".joblib", ".pkl"}:
        raise ValueError("Le lanceur mots accepte uniquement un modèle ExtraTrees (.joblib).")
    bundle = joblib.load(source)
    saved = bundle.get("segmentation_parameters", {})
    defaults = {
        "start_speed": 0.12,
        "end_speed": 0.06,
        "ready_seconds": 0.45,
        "quiet_seconds": 0.35,
        "min_motion_path": 0.025,
        "occlusion_grace_seconds": 0.20,
    }
    if not isinstance(saved, dict):
        saved = {}
    segmentation = {
        key: float(saved.get(key, default))
        for key, default in defaults.items()
    }
    return segmentation, float(bundle.get("min_margin", 0.08))


def predict_sequence(model, mean, std,
                     classes: list[str], points: np.ndarray, present: np.ndarray,
                     device: torch.device, feature_mode: str = HANDS_ONLY_MODE,
                     pose_points: np.ndarray | None = None,
                     pose_visibility: np.ndarray | None = None
                     ) -> tuple[str, float, float, np.ndarray]:
    """Classer une séquence normalisée avec ExtraTrees."""
    features = normalize_model_sequence(
        points,
        present,
        feature_mode=feature_mode,
        pose_landmarks=pose_points,
        pose_visibility=pose_visibility,
        target_frames=N_FRAMES,
    )
    if hasattr(model, "predict_proba"):
        probabilities = np.asarray(model.predict_proba(pool_temporal_features(features))[0], dtype=np.float64)
        if probabilities.shape != (len(classes),) or not np.isfinite(probabilities).all():
            raise ValueError("Le modèle ExtraTrees a renvoyé des probabilités invalides.")
        ranking = np.argsort(probabilities)
        best_index = int(ranking[-1])
        confidence = float(probabilities[best_index])
        margin = confidence - float(probabilities[ranking[-2]])
        return classes[best_index], confidence, margin, probabilities
    raise ValueError("Le classifieur chargé ne fournit pas predict_proba().")


def _backend_candidates(name: str) -> list[tuple[str, int]]:
    backends = {
        "dshow": [("DSHOW", cv2.CAP_DSHOW)],
        "msmf": [("MSMF", cv2.CAP_MSMF)],
        "any": [("ANY", cv2.CAP_ANY)],
        "auto": [("DSHOW", cv2.CAP_DSHOW), ("MSMF", cv2.CAP_MSMF), ("ANY", cv2.CAP_ANY)],
    }
    return backends[name]


def open_video_source(video_path: Path | None, camera_indices: list[int],
                      backend: str):
    """Ouvrir un fichier ou essayer plusieurs caméras/backends sans planter."""
    if video_path is not None:
        if not video_path.is_file():
            raise FileNotFoundError(f"Fichier vidéo absent : {video_path}")
        capture = cv2.VideoCapture(str(video_path), cv2.CAP_ANY)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"OpenCV ne peut pas ouvrir la vidéo : {video_path}")
        ok, first_frame = capture.read()
        if not ok:
            capture.release()
            raise RuntimeError(f"La vidéo ne contient aucune frame lisible : {video_path}")
        return capture, first_frame, True, str(video_path), []

    attempts: list[str] = []
    for index in camera_indices:
        for backend_name, backend_id in _backend_candidates(backend):
            capture = cv2.VideoCapture(index, backend_id)
            if capture.isOpened():
                ok, first_frame = capture.read()
                if ok:
                    return capture, first_frame, False, f"caméra {index}/{backend_name}", attempts
            capture.release()
            attempts.append(f"index {index}, backend {backend_name}")
    raise RuntimeError(
        "Aucune caméra n'a fourni d'image. Essais : " + ", ".join(attempts)
        + ". Vérifie que la caméra est branchée, libre et autorisée pour Python."
    )


def draw_pose(frame: np.ndarray, points: np.ndarray, visibility: np.ndarray) -> None:
    """Dessiner les six articulations corporelles si le modèle les utilise."""
    links = ((0, 1), (0, 2), (2, 4), (1, 3), (3, 5))
    height, width = frame.shape[:2]
    visible = visibility >= 0.35
    for first, second in links:
        if visible[first] and visible[second]:
            a = tuple(np.round(points[first, :2] * [width, height]).astype(int))
            b = tuple(np.round(points[second, :2] * [width, height]).astype(int))
            cv2.line(frame, a, b, (255, 180, 80), 2, cv2.LINE_AA)
    for index in np.flatnonzero(visible):
        point = tuple(np.round(points[index, :2] * [width, height]).astype(int))
        cv2.circle(frame, point, 5, (80, 195, 255), -1, cv2.LINE_AA)


def draw_status(frame: np.ndarray, *, state: str, candidate: str,
                confidence: float, margin: float, threshold: float,
                min_margin: float, phrase: str, fps: float, source: str) -> None:
    """Afficher les étapes, le score, la marge et la phrase courante."""
    height, width = frame.shape[:2]
    panel_h = min(164, max(128, height // 3))
    overlay = frame.copy()
    cv2.rectangle(overlay, (12, 12), (width - 12, panel_h), (17, 34, 48), -1)
    cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
    cv2.putText(frame, f"{source} | {state} | {fps:.0f} FPS", (28, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.63, (238, 244, 248), 2, cv2.LINE_AA)
    if candidate == "?":
        candidate_line = "Analyse du geste..." if state in {"GESTE EN COURS", "PAUSE"} else "En attente"
    elif state == "MOT VALIDÉ":
        candidate_line = f"Validé : {candidate}  {confidence:.0%}  Δ {margin:.0%}"
    elif state == "GESTE REJETÉ":
        candidate_line = f"Rejeté : {candidate}  {confidence:.0%}  Δ {margin:.0%}"
    else:
        candidate_line = f"Aperçu : {candidate}  {confidence:.0%}  Δ {margin:.0%}"
    cv2.putText(frame, candidate_line, (28, 77), cv2.FONT_HERSHEY_SIMPLEX,
                0.78, (125, 225, 189), 2, cv2.LINE_AA)
    cv2.putText(frame, f"Seuil {threshold:.0%} | marge min. {min_margin:.0%}", (28, 106),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 224, 232), 1, cv2.LINE_AA)
    cv2.putText(frame, f"Phrase : {phrase[-65:]}", (28, panel_h - 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 231, 237), 2, cv2.LINE_AA)


def _prediction_accepted(confidence: float, margin: float,
                         threshold: float, min_margin: float) -> bool:
    return confidence >= threshold and margin >= min_margin


def _body_slice(records: list[tuple[np.ndarray, np.ndarray]], start: int, end: int
                ) -> tuple[np.ndarray | None, np.ndarray | None]:
    rows = records[start:end]
    if not rows:
        return None, None
    return np.stack([row[0] for row in rows]), np.stack([row[1] for row in rows])


def _predict_gesture(segment: GestureSegment, pose_segment: list[tuple[np.ndarray, np.ndarray]],
                     *, model, mean, std, classes, device, feature_mode,
                     threshold: float, min_margin: float, phrase: list[str]) -> tuple[str, float, float, bool]:
    """Valider un mot terminé et l'ajouter à la phrase au plus une fois."""
    body_points = body_visibility = None
    if feature_mode == HANDS_POSE_MODE:
        if len(pose_segment) != len(segment.points):
            raise ValueError(
                f"Séquence pose désalignée ({len(pose_segment)} frames pour "
                f"{len(segment.points)} frames de mains)."
            )
        body_points = np.stack([row[0] for row in pose_segment])
        body_visibility = np.stack([row[1] for row in pose_segment])
        shoulder_valid = (body_visibility[:, 0] >= 0.35) & (body_visibility[:, 1] >= 0.35)
        if float(shoulder_valid.mean()) < 0.25:
            raise ValueError("Trop peu de frames où les deux épaules sont visibles.")

    word, confidence, margin, _ = predict_sequence(
        model, mean, std, classes, segment.points, segment.present, device,
        feature_mode, body_points, body_visibility,
    )
    accepted = _prediction_accepted(confidence, margin, threshold, min_margin)
    if accepted:
        phrase.append(word)
        print(f"Mot validé : {word} | score={confidence:.1%} | marge={margin:.1%}")
    else:
        print(
            f"Geste rejeté : {word} | score={confidence:.1%}/{threshold:.1%}, "
            f"marge={margin:.1%}/{min_margin:.1%}"
        )
    return word, confidence, margin, accepted


def _read_evaluation_labels(path: Path | None) -> list[str]:
    """Lire la liste des mots que les participants doivent signer, un par ligne."""
    if path is None:
        return []
    if not path.is_file():
        raise FileNotFoundError(f"Fichier des mots d'évaluation absent : {path}")
    labels = [line.strip().lower() for line in path.read_text(encoding="utf-8-sig").splitlines()]
    return [label for label in labels if label and not label.startswith("#")]


def run_stream(*, model_path: Path, landmarker_path: Path, pose_landmarker_path: Path,
               requested_device: str, video_path: Path | None,
               camera_indices: list[int], camera_backend: str,
               threshold_override: float | None, min_margin: float | None,
               start_speed: float | None, end_speed: float | None,
               quiet_seconds: float | None, ready_seconds: float | None,
               min_motion_path: float | None,
               occlusion_grace_seconds: float | None,
               video_single_sign: bool, video_loop: bool,
               evaluation_labels_path: Path | None = None,
               participant_id: str = "participant_1",
               evaluation_output: Path | None = None) -> int:
    """Lancer la lecture source, la segmentation et la construction de phrase."""
    if video_path is None and not camera_indices:
        raise ValueError("Fournis au moins un index de caméra ou un fichier --video.")
    if video_path is not None and (camera_indices or video_loop):
        raise ValueError("--camera-indices et --video-loop ne s'utilisent pas avec --video.")
    if video_single_sign and video_path is None:
        raise ValueError("--video-single-sign nécessite --video.")
    if video_single_sign and video_loop:
        raise ValueError("--video-single-sign et --video-loop sont incompatibles.")
    device = select_device(torch, requested_device)
    model, mean, std, classes, model_threshold, feature_mode = load_word_model(model_path, device)
    evaluation_labels = _read_evaluation_labels(evaluation_labels_path)
    unknown_labels = sorted(set(evaluation_labels).difference(classes))
    if unknown_labels:
        raise ValueError(f"Mots d'évaluation absents du vocabulaire du modèle : {unknown_labels}")
    if evaluation_labels and video_path is not None:
        raise ValueError("L'évaluation avec étiquettes est réservée à une session webcam en direct.")
    if evaluation_labels and evaluation_output is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        evaluation_output = (
            Path(__file__).resolve().parents[1] / "results" / "experiments"
            / "wlasl_word_pilot" / f"webcam_eval_{stamp}.csv"
        )
    saved_segmentation, saved_min_margin = load_runtime_parameters(model_path)
    start_speed = saved_segmentation["start_speed"] if start_speed is None else start_speed
    end_speed = saved_segmentation["end_speed"] if end_speed is None else end_speed
    ready_seconds = saved_segmentation["ready_seconds"] if ready_seconds is None else ready_seconds
    quiet_seconds = saved_segmentation["quiet_seconds"] if quiet_seconds is None else quiet_seconds
    min_motion_path = saved_segmentation["min_motion_path"] if min_motion_path is None else min_motion_path
    occlusion_grace_seconds = (
        saved_segmentation["occlusion_grace_seconds"]
        if occlusion_grace_seconds is None else occlusion_grace_seconds
    )
    min_margin = saved_min_margin if min_margin is None else min_margin
    if not 0.0 <= min_margin <= 1.0:
        raise ValueError("--min-margin doit être compris entre 0 et 1.")
    if occlusion_grace_seconds < 0:
        raise ValueError("--occlusion-grace-seconds ne peut pas être négatif.")
    threshold = model_threshold if threshold_override is None else float(threshold_override)
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("Le seuil doit être compris entre 0 et 1.")
    initial_threshold = threshold
    initial_min_margin = min_margin
    if not landmarker_path.is_file():
        raise FileNotFoundError(f"MediaPipe Hand Landmarker absent : {landmarker_path}")
    if feature_mode == HANDS_POSE_MODE and not pose_landmarker_path.is_file():
        raise FileNotFoundError(
            f"Ce modèle utilise la pose; Pose Landmarker absent : {pose_landmarker_path}"
        )

    capture, pending_frame, is_file, source_label, _ = open_video_source(
        video_path, camera_indices, camera_backend
    )
    source_fps = float(capture.get(cv2.CAP_PROP_FPS)) if is_file else 0.0
    if not np.isfinite(source_fps) or source_fps <= 0:
        source_fps = 30.0
    video_duration = float(capture.get(cv2.CAP_PROP_FRAME_COUNT)) / source_fps if is_file else 0.0

    segmenter = MotionSegmenter(
        start_speed=start_speed,
        end_speed=end_speed,
        quiet_seconds=quiet_seconds,
        ready_seconds=ready_seconds,
        min_motion_path=min_motion_path,
        occlusion_grace_seconds=occlusion_grace_seconds,
    )
    live_points: deque[np.ndarray] = deque(maxlen=N_FRAMES)
    live_present: deque[np.ndarray] = deque(maxlen=N_FRAMES)
    live_pose: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=N_FRAMES)
    pose_preroll: deque[tuple[np.ndarray, np.ndarray]] = deque(maxlen=4)
    pose_segment: list[tuple[np.ndarray, np.ndarray]] = []
    preview_history: deque[tuple[str, float, float]] = deque(maxlen=PREVIEW_HISTORY)
    phrase: list[str] = []
    candidate = "?"
    confidence = margin = 0.0
    status_message = ""
    status_until = 0.0
    frame_index = 0
    last_preview_frame = -PREVIEW_INTERVAL_FRAMES
    last_task_timestamp = -1
    fps_started = time.monotonic()
    fps_count = 0
    processed_frame_count = 0
    stream_started = time.monotonic()
    frame_loop_times: deque[float] = deque(maxlen=5000)
    fps = 0.0
    loop_offset = 0.0
    whole_video: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = []
    evaluation_records: list[dict[str, object]] = []
    evaluation_index = 0

    def record_evaluation(*, outcome: str, predicted: str = "", score: float = 0.0,
                          score_margin: float = 0.0, accepted: bool = False,
                          segment: GestureSegment | None = None) -> None:
        nonlocal evaluation_index
        if evaluation_index >= len(evaluation_labels):
            return
        evaluation_records.append({
            "participant_id": participant_id,
            "trial_number": evaluation_index + 1,
            "expected_word": evaluation_labels[evaluation_index],
            "predicted_word": predicted,
            "confidence": f"{score:.6f}",
            "margin": f"{score_margin:.6f}",
            "threshold": f"{threshold:.6f}",
            "minimum_margin": f"{min_margin:.6f}",
            "accepted": bool(accepted),
            "outcome": outcome,
            "segment_frames": len(segment.points) if segment is not None else 0,
            "motion_path": f"{segment.motion_path:.6f}" if segment is not None else "",
            "duration_seconds": (
                f"{segment.end_time - segment.start_time:.3f}" if segment is not None else ""
            ),
        })
        evaluation_index += 1

    try:
        with ExitStack() as stack:
            hand_landmarker = stack.enter_context(make_landmarker(landmarker_path, num_hands=2))
            pose_landmarker = (
                stack.enter_context(create_pose_landmarker(pose_landmarker_path))
                if feature_mode == HANDS_POSE_MODE else None
            )

            while True:
                frame_loop_started = time.perf_counter()
                if pending_frame is not None:
                    ok, captured = True, pending_frame
                    pending_frame = None
                else:
                    ok, captured = capture.read()
                if not ok:
                    if is_file and video_loop:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        loop_offset += video_duration
                        segmenter.reset()
                        live_points.clear()
                        live_present.clear()
                        live_pose.clear()
                        pose_preroll.clear()
                        pose_segment.clear()
                        preview_history.clear()
                        whole_video.clear()
                        frame_index = 0
                        continue
                    if is_file and video_single_sign and whole_video:
                        sample_segmenter = MotionSegmenter(
                            start_speed=start_speed,
                            end_speed=end_speed,
                            quiet_seconds=quiet_seconds,
                            ready_seconds=ready_seconds,
                            min_motion_path=min_motion_path,
                            occlusion_grace_seconds=occlusion_grace_seconds,
                        )
                        first_visible = next(
                            (index for index, item in enumerate(whole_video) if item[1].any()), None
                        )
                        segment = None
                        if first_visible is not None:
                            first = whole_video[first_visible]
                            sample_segmenter.arm_for_isolated_video(first[0], first[1], first[4])
                            for item in whole_video[first_visible + 1:]:
                                _, segment = sample_segmenter.update(item[0], item[1], item[4])
                                if segment is not None:
                                    break
                            if segment is None:
                                segment = sample_segmenter.flush()
                        if segment is not None:
                            selected_pose = [
                                (item[2], item[3]) for item in whole_video
                                if segment.start_time <= item[4] <= segment.end_time
                            ]
                            try:
                                word, confidence, margin, accepted = _predict_gesture(
                                    segment, selected_pose, model=model, mean=mean, std=std,
                                    classes=classes, device=device, feature_mode=feature_mode,
                                    threshold=threshold, min_margin=min_margin, phrase=phrase,
                                )
                                candidate = word if accepted else "?"
                            except ValueError as error:
                                print(f"Vidéo ignorée : {error}")
                        else:
                            print("Aucun segment avec mouvement suffisant dans la vidéo.")
                    elif is_file:
                        final_segment = segmenter.flush()
                        if final_segment is not None:
                            try:
                                _predict_gesture(
                                    final_segment, pose_segment, model=model, mean=mean, std=std,
                                    classes=classes, device=device, feature_mode=feature_mode,
                                    threshold=threshold, min_margin=min_margin, phrase=phrase,
                                )
                            except ValueError as error:
                                print(f"Dernier geste ignoré : {error}")
                    break

                frame_index += 1
                fps_count += 1
                processed_frame_count += 1
                now = (loop_offset + (frame_index - 1) / source_fps) if is_file else time.monotonic()
                rgb = np.ascontiguousarray(cv2.cvtColor(captured, cv2.COLOR_BGR2RGB))
                # ``now`` comprend déjà l'offset du rebobinage pour les fichiers.
                task_timestamp = max(last_task_timestamp + 1, int(now * 1000.0))
                last_task_timestamp = task_timestamp
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                hand_result = hand_landmarker.detect_for_video(mp_image, task_timestamp)
                points, present = extract_frame_hands(hand_result)
                if pose_landmarker is not None:
                    pose_result = pose_landmarker.detect_for_video(mp_image, task_timestamp)
                    pose_points, pose_visibility = extract_pose_frame(pose_result)
                else:
                    pose_points = np.zeros((6, 3), dtype=np.float32)
                    pose_visibility = np.zeros(6, dtype=np.float32)

                for side in range(2):
                    if present[side]:
                        draw_hand(captured, points[side], (112, 232, 184) if side == 1 else (82, 178, 255))
                if pose_landmarker is not None:
                    draw_pose(captured, pose_points, pose_visibility)

                if video_single_sign:
                    whole_video.append((points.copy(), present.copy(), pose_points.copy(),
                                        pose_visibility.copy(), now))
                    display_state = "LECTURE DU SIGNE"
                    active = False
                    ready = False
                else:
                    pose_preroll.append((pose_points.copy(), pose_visibility.copy()))
                    was_active = segmenter.active
                    active, completed = segmenter.update(points, present, now)
                    if active and not was_active:
                        pose_segment = list(pose_preroll)
                        live_points.clear()
                        live_present.clear()
                        live_pose.clear()
                        preview_history.clear()
                        candidate, confidence, margin = "?", 0.0, 0.0
                        status_message = ""
                        status_until = 0.0
                        last_preview_frame = frame_index - PREVIEW_INTERVAL_FRAMES
                    elif was_active:
                        pose_segment.append((pose_points.copy(), pose_visibility.copy()))
                    live_points.append(points.copy())
                    live_present.append(present.copy())
                    live_pose.append((pose_points.copy(), pose_visibility.copy()))
                    display_state = segmenter.state
                    ready = segmenter.ready

                    if (active and len(live_points) >= MIN_LIVE_WINDOW_FRAMES
                            and frame_index - last_preview_frame >= PREVIEW_INTERVAL_FRAMES):
                        last_preview_frame = frame_index
                        try:
                            body_points = body_visibility = None
                            if feature_mode == HANDS_POSE_MODE:
                                body_points = np.stack([row[0] for row in live_pose])
                                body_visibility = np.stack([row[1] for row in live_pose])
                            label, score, score_margin, _ = predict_sequence(
                                model, mean, std, classes, np.stack(live_points),
                                np.stack(live_present), device, feature_mode,
                                body_points, body_visibility,
                            )
                            preview_history.append((label, score, score_margin))
                            votes = [
                                row for row in preview_history
                                if row[0] == label
                                and _prediction_accepted(row[1], row[2], threshold, min_margin)
                            ]
                            if len(votes) >= PREVIEW_VOTES:
                                candidate = label
                                confidence = float(np.mean([row[1] for row in votes]))
                                margin = float(np.mean([row[2] for row in votes]))
                            else:
                                candidate, confidence, margin = "?", score, score_margin
                        except ValueError:
                            candidate, confidence, margin = "?", 0.0, 0.0

                    if completed is not None:
                        try:
                            word, confidence, margin, accepted = _predict_gesture(
                                completed, pose_segment, model=model, mean=mean, std=std,
                                classes=classes, device=device, feature_mode=feature_mode,
                                threshold=threshold, min_margin=min_margin, phrase=phrase,
                            )
                            candidate = word
                            status_message = "MOT VALIDÉ" if accepted else "GESTE REJETÉ"
                            status_until = time.monotonic() + 1.2
                            record_evaluation(
                                outcome="accepted" if accepted else "rejected",
                                predicted=word, score=confidence, score_margin=margin,
                                accepted=accepted, segment=completed,
                            )
                        except ValueError as error:
                            candidate, confidence, margin = "?", 0.0, 0.0
                            status_message = "GESTE IGNORÉ"
                            status_until = time.monotonic() + 1.2
                            print(f"Geste ignoré : {error}")
                            record_evaluation(outcome="error", segment=completed)
                        pose_segment.clear()
                        live_points.clear()
                        live_present.clear()
                        live_pose.clear()
                        preview_history.clear()
                    elif was_active and not active and segmenter.last_discard_reason:
                        print(f"Geste ignoré : {segmenter.last_discard_reason}.")
                        status_message = "MOUVEMENT INSUFFISANT"
                        status_until = time.monotonic() + 1.2

                elapsed = time.monotonic() - fps_started
                if elapsed >= 1.0:
                    fps = fps_count / elapsed
                    fps_count = 0
                    fps_started = time.monotonic()
                if status_message and time.monotonic() >= status_until:
                    status_message = ""
                    candidate, confidence, margin = "?", 0.0, 0.0
                draw_status(
                    captured,
                    state=(status_message if time.monotonic() < status_until else display_state),
                    candidate=candidate,
                    confidence=confidence,
                    margin=margin,
                    threshold=threshold,
                    min_margin=min_margin,
                    phrase=" ".join(phrase),
                    fps=fps,
                    source=source_label,
                )
                if evaluation_index < len(evaluation_labels):
                    expected_line = (
                        f"ÉVALUATION {evaluation_index + 1}/{len(evaluation_labels)}"
                        f" — faites : {evaluation_labels[evaluation_index]}"
                    )
                    cv2.putText(captured, expected_line, (18, captured.shape[0] - 43),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (128, 245, 215), 2, cv2.LINE_AA)
                controls = "Q quitter | C effacer | Backspace annuler | +/- seuil | ,/. marge"
                if evaluation_labels:
                    controls += " | X noter sans segment"
                cv2.putText(captured, controls, (18, captured.shape[0] - 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
                cv2.imshow("Reconnaissance de mots ASL", captured)
                delay = max(1, int(1000.0 / source_fps)) if is_file else 1
                key = cv2.waitKey(delay) & 0xFF
                frame_loop_times.append(time.perf_counter() - frame_loop_started)
                if key in (ord("q"), ord("Q"), 27):
                    break
                if key in (ord("c"), ord("C")):
                    phrase.clear()
                    candidate, confidence, margin = "?", 0.0, 0.0
                elif key in (8, 127) and phrase:
                    phrase.pop()
                elif key in (ord("+"), ord("=")):
                    threshold = min(0.99, threshold + 0.05)
                elif key in (ord("-"), ord("_")):
                    threshold = max(0.05, threshold - 0.05)
                elif key in (ord("["), ord(",")):
                    min_margin = max(0.0, min_margin - 0.02)
                elif key in (ord("]"), ord(".")):
                    min_margin = min(0.5, min_margin + 0.02)
                elif key in (ord("x"), ord("X")) and evaluation_labels:
                    record_evaluation(outcome="no_segment")
                    print("Essai marqué sans segment de mouvement; mot attendu passé au suivant.")
    finally:
        capture.release()
        cv2.destroyAllWindows()
    total_seconds = max(time.monotonic() - stream_started, 1e-6)
    average_fps = processed_frame_count / total_seconds
    loop_p95_ms = (
        1000.0 * float(np.quantile(frame_loop_times, 0.95))
        if frame_loop_times else 0.0
    )
    fps_label = "Débit de lecture vidéo" if is_file else "Débit moyen webcam"
    print(f"{fps_label} : {average_fps:.1f} FPS | boucle frame p95 : {loop_p95_ms:.1f} ms")
    print(f"Phrase finale : {' '.join(phrase)}")
    if evaluation_output is not None and evaluation_labels:
        evaluation_output.parent.mkdir(parents=True, exist_ok=True)
        columns = [
            "participant_id", "trial_number", "expected_word", "predicted_word",
            "confidence", "margin", "threshold", "minimum_margin", "accepted",
            "outcome", "segment_frames",
            "motion_path", "duration_seconds",
        ]
        with evaluation_output.open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(evaluation_records)
        attempted = len(evaluation_records)
        accepted_rows = [row for row in evaluation_records if row["accepted"]]
        classified_rows = [row for row in evaluation_records if row["outcome"] in {"accepted", "rejected"}]
        correct = sum(
            bool(row["accepted"]) and row["predicted_word"] == row["expected_word"]
            for row in evaluation_records
        )
        accepted_correct = sum(row["predicted_word"] == row["expected_word"] for row in accepted_rows)
        summary = {
            "participant_id": participant_id,
            "model": str(model_path),
            "trials_completed": attempted,
            "trials_planned": len(evaluation_labels),
            "overall_accuracy_counting_rejects_wrong": correct / attempted if attempted else None,
            "accepted_only_accuracy": accepted_correct / len(accepted_rows) if accepted_rows else None,
            "classifier_rejection_rate": (
                sum(row["outcome"] == "rejected" for row in classified_rows) / len(classified_rows)
                if classified_rows else None
            ),
            "no_segment_count": sum(row["outcome"] == "no_segment" for row in evaluation_records),
            "no_segment_rate": (
                sum(row["outcome"] == "no_segment" for row in evaluation_records) / attempted
                if attempted else None
            ),
            "error_count": sum(row["outcome"] == "error" for row in evaluation_records),
            "trials_unattempted": len(evaluation_labels) - attempted,
            "accepted_count": len(accepted_rows),
            "average_fps": average_fps,
            "frame_loop_p95_ms": loop_p95_ms,
            "threshold_at_start": initial_threshold,
            "threshold_at_end": threshold,
            "minimum_margin_at_start": initial_min_margin,
            "minimum_margin_at_end": min_margin,
            "csv": str(evaluation_output),
            "note": "Les rejets comptent comme erreurs dans l'accuracy globale; le taux de rejet ne porte que sur les gestes classifiés.",
        }
        summary_path = evaluation_output.with_suffix(".summary.json")
        summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Évaluation webcam CSV : {evaluation_output}")
        print(f"Résumé webcam : {summary_path}")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True,
                        help="bundle PyTorch (.pt) ou modèle ExtraTrees (.joblib)")
    parser.add_argument("--landmarker", type=Path,
                        default=root / "assets" / "mediapipe" / "hand_landmarker.task")
    parser.add_argument("--pose-landmarker", type=Path,
                        default=root / "assets" / "mediapipe" / "pose_landmarker_lite.task",
                        help="nécessaire uniquement pour un bundle entraîné avec la pose")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--video", type=Path, help="lire une vidéo locale sans webcam")
    source.add_argument("--camera", type=int, help="index de webcam unique")
    parser.add_argument("--camera-indices", nargs="+", type=int,
                        help="indices à essayer, par exemple --camera-indices 0 1 2")
    parser.add_argument("--camera-backend", choices=("auto", "dshow", "msmf", "any"),
                        default="auto", help="backend OpenCV; auto essaie DSHOW, MSMF puis ANY")
    parser.add_argument("--video-single-sign", action="store_true",
                        help="traiter le fichier comme un clip isolé contenant un seul signe")
    parser.add_argument("--video-loop", action="store_true", help="relire la vidéo en boucle")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--threshold", type=float, default=None,
                        help="remplacer le seuil du bundle; les touches +/- le modifient en direct")
    parser.add_argument("--min-margin", type=float, default=None,
                        help="écart minimum; sinon reprend celui calibré avec le modèle")
    parser.add_argument("--start-speed", type=float, default=None,
                        help="seuil de départ; sinon reprend celui du modèle")
    parser.add_argument("--end-speed", type=float, default=None,
                        help="seuil de repos; sinon reprend celui du modèle")
    parser.add_argument("--quiet-seconds", type=float, default=None,
                        help="durée de pause de fin; sinon reprend celle du modèle")
    parser.add_argument("--ready-seconds", type=float, default=None,
                        help="stabilité initiale; sinon reprend celle du modèle")
    parser.add_argument("--min-motion-path", type=float, default=None,
                        help="amplitude minimale cumulée avant d'accepter un segment")
    parser.add_argument("--occlusion-grace-seconds", type=float, default=None,
                        help="tolérance de perte de main; sinon reprend celle du modèle")
    parser.add_argument("--evaluation-labels", type=Path, default=None,
                        help="mots à signer pour une mesure webcam, un mot par ligne")
    parser.add_argument("--participant-id", default="participant_1",
                        help="identifiant anonyme du signataire, par exemple P02")
    parser.add_argument("--evaluation-output", type=Path, default=None,
                        help="CSV de résultats; sinon nom daté créé sous results/experiments")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.video is not None and (args.camera is not None or args.camera_indices is not None):
        raise SystemExit("Erreur : --camera/--camera-indices ne s'utilisent pas avec --video.")
    camera_indices = [] if args.video is not None else (
        args.camera_indices if args.camera_indices is not None
        else [args.camera if args.camera is not None else 0]
    )
    try:
        return run_stream(
            model_path=args.model,
            landmarker_path=args.landmarker,
            pose_landmarker_path=args.pose_landmarker,
            requested_device=args.device,
            video_path=args.video,
            camera_indices=camera_indices,
            camera_backend=args.camera_backend,
            threshold_override=args.threshold,
            min_margin=args.min_margin,
            start_speed=args.start_speed,
            end_speed=args.end_speed,
            quiet_seconds=args.quiet_seconds,
            ready_seconds=args.ready_seconds,
            min_motion_path=args.min_motion_path,
            occlusion_grace_seconds=args.occlusion_grace_seconds,
            video_single_sign=args.video_single_sign,
            video_loop=args.video_loop,
            evaluation_labels_path=args.evaluation_labels,
            participant_id=args.participant_id,
            evaluation_output=args.evaluation_output,
        )
    except (FileNotFoundError, ValueError, RuntimeError, cv2.error) as error:
        raise SystemExit(f"Erreur : {error}") from error


if __name__ == "__main__":
    raise SystemExit(main())
