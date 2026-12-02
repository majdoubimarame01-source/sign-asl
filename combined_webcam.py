"""Démo webcam : lettres ASL, suggestions lexicales et mots dynamiques DTW."""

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
import mediapipe as mp
import numpy as np
import torch

from asl_pipeline.webcam import (
    draw_hand,
    load_classifier,
    make_landmarker,
    predict_landmarks,
    select_device,
    supported_demo_class,
)
from asl_pipeline.gestures import FingerGestureSelector, count_extended_fingers
from asl_pipeline.language import WordSuggester
from dynamic_words import DynamicWordRecognizer, WordPrediction


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "mlp_bundle_A-Z_pondere.pt"
DEFAULT_LANDMARKER = ROOT / "assets" / "mediapipe" / "hand_landmarker.task"
DEFAULT_POSE_LANDMARKER = ROOT / "assets" / "mediapipe" / "pose_landmarker_lite.task"
DEFAULT_REFERENCES = ROOT / "data" / "word_references_body"
ZERO_HAND = np.zeros(63, dtype=np.float32)
WINDOW_TITLE = "Combined ASL — lettres + mots"


@dataclass
class HandFrame:
    left: np.ndarray
    right: np.ndarray
    detected: list[tuple[np.ndarray, str, float]]
    letter: str | None
    confidence: float
    letter_hand: str | None
    pose: np.ndarray


@dataclass
class MotionFrame:
    timestamp: float
    left: np.ndarray
    right: np.ndarray
    pose: np.ndarray
    speed: float


class MotionSegmenter:
    """Ouvre un segment après un mouvement soutenu et le ferme après une pause."""

    def __init__(self, start_speed: float, stop_speed: float, pause_seconds: float,
                 min_duration: float, max_duration: float, pre_roll: float = 0.30):
        self.start_speed = start_speed
        self.stop_speed = stop_speed
        self.pause_seconds = pause_seconds
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.pre_roll_seconds = pre_roll
        self.history: deque[MotionFrame] = deque(maxlen=24)
        self.active: list[MotionFrame] = []
        self.active_since: float | None = None
        self.quiet_since: float | None = None
        self.start_counter = 0
        self.peak_speed = 0.0
        self.last_frame: MotionFrame | None = None
        self.smoothed_speed = 0.0

    def reset(self) -> None:
        """Oublie toute séquence en cours pour repartir après un relâchement."""
        self.history.clear()
        self.active.clear()
        self.active_since = None
        self.quiet_since = None
        self.start_counter = 0
        self.peak_speed = 0.0
        self.last_frame = None
        self.smoothed_speed = 0.0

    @staticmethod
    def _hand_speed(previous: np.ndarray, current: np.ndarray, delta: float) -> float:
        if not np.any(np.abs(previous) > 1e-8) or not np.any(np.abs(current) > 1e-8):
            return 0.0
        before = previous.reshape(21, 3)
        after = current.reshape(21, 3)
        scale = max(float(np.linalg.norm(before[9, :2] - before[0, :2])), 0.025)
        old_shape = (before - before[0]) / scale
        new_shape = (after - after[0]) / scale
        articulation = float(np.mean(np.linalg.norm(new_shape[:, :2] - old_shape[:, :2], axis=1)))
        wrist = float(np.linalg.norm(after[0, :2] - before[0, :2]) / scale)
        return (0.65 * articulation + 0.35 * wrist) / max(delta, 1e-3)

    def update(self, timestamp: float, left: np.ndarray, right: np.ndarray,
               ignore_side: str | None = None,
               pose: np.ndarray | None = None) -> tuple[list[MotionFrame] | None, float, str]:
        left = np.asarray(left, dtype=np.float32).reshape(63).copy()
        right = np.asarray(right, dtype=np.float32).reshape(63).copy()
        if ignore_side == "Left":
            left = ZERO_HAND.copy()
        elif ignore_side == "Right":
            right = ZERO_HAND.copy()
        raw = 0.0
        if self.last_frame is not None:
            dt = max(timestamp - self.last_frame.timestamp, 1e-3)
            raw = max(
                self._hand_speed(self.last_frame.left, left, dt),
                self._hand_speed(self.last_frame.right, right, dt),
            )
        self.smoothed_speed = 0.45 * raw + 0.55 * self.smoothed_speed
        pose_values = (np.zeros(132, dtype=np.float32) if pose is None
                       else np.asarray(pose, dtype=np.float32).reshape(132).copy())
        current = MotionFrame(timestamp, left, right, pose_values, self.smoothed_speed)
        self.last_frame = current
        self.history.append(current)
        just_closed: list[MotionFrame] | None = None

        if not self.active:
            if self.smoothed_speed >= self.start_speed:
                self.start_counter += 1
            else:
                self.start_counter = 0
            if self.start_counter >= 3:
                self.active = [item for item in self.history
                               if timestamp - item.timestamp <= self.pre_roll_seconds]
                self.active_since = self.active[0].timestamp if self.active else timestamp
                self.peak_speed = self.smoothed_speed
                self.quiet_since = None
                self.start_counter = 0
                return None, self.smoothed_speed, "mouvement détecté"
            return None, self.smoothed_speed, "pose stable"

        self.active.append(current)
        self.peak_speed = max(self.peak_speed, self.smoothed_speed)
        if self.smoothed_speed < self.stop_speed:
            if self.quiet_since is None:
                self.quiet_since = timestamp
        else:
            self.quiet_since = None

        elapsed = timestamp - (self.active_since if self.active_since is not None else timestamp)
        quiet_elapsed = 0.0 if self.quiet_since is None else timestamp - self.quiet_since
        if elapsed >= self.max_duration or (quiet_elapsed >= self.pause_seconds and elapsed >= self.min_duration):
            just_closed = self.active
            self.active = []
            self.active_since = None
            self.quiet_since = None
            self.start_counter = 0
            self.peak_speed = 0.0
            return just_closed, self.smoothed_speed, "fin du mouvement"
        return None, self.smoothed_speed, "signe en cours"

    def flush(self) -> list[MotionFrame] | None:
        if not self.active:
            return None
        result = self.active
        self.active = []
        return result


class CombinedInput:
    """Machine d'état lettres/mots avec verrou jusqu'au retrait des mains."""

    def __init__(self, stable_seconds: float, letter_threshold: float,
                 motion_start: float, motion_stop: float, pause_seconds: float,
                 min_motion_seconds: float, max_motion_seconds: float,
                 word_max_distance: float, word_min_margin: float, body_weight: float,
                 rearm_seconds: float):
        self.stable_seconds = stable_seconds
        self.letter_threshold = letter_threshold
        self.word_max_distance = word_max_distance
        self.word_min_margin = word_min_margin
        self.body_weight = body_weight
        self.rearm_seconds = max(0.0, rearm_seconds)
        self.segmenter = MotionSegmenter(motion_start, motion_stop, pause_seconds,
                                         min_motion_seconds, max_motion_seconds)
        self.text = ""
        self.candidate: str | None = None
        self.candidate_since: float | None = None
        self.last_letter: str | None = None
        self.rearm_lock = False
        self.absent_since: float | None = None
        self.status = "Montrez une main"
        self.last_result = "—"
        self.last_detail = ""
        self.new_prediction: WordPrediction | None = None
        self.quiet_letter: str | None = None
        self.quiet_letter_since: float | None = None
        self.visual_progress = 0.0
        self.visual_label = ""
        self.visual_mode = "idle"
        self.completed_letter: str | None = None
        self.completed_until = 0.0

    def clear(self) -> None:
        self.text = ""
        self.candidate = None
        self.candidate_since = None
        self.last_letter = None
        self.last_result = "—"
        self.last_detail = ""
        self.status = "Texte effacé"
        self.visual_progress = 0.0
        self.visual_label = ""
        self.visual_mode = "idle"
        self.completed_letter = None
        self.completed_until = 0.0

    def backspace(self) -> None:
        self.text = self.text[:-1]

    def _consume_word(self, result: WordPrediction) -> None:
        if result.accepted and result.label:
            # Les lettres épelées restent concaténées; un signe dynamique
            # ouvre automatiquement le mot suivant dans la même phrase.
            word = result.label.strip().upper()
            if self.text and not self.text.endswith((" ", "\n")):
                self.text += " "
            self.text += word + " "
            self.last_result = word
            self.status = f"Mot ajouté : {word}"
            self.visual_mode = "word"
            self.visual_label = word
            self.visual_progress = 1.0
        else:
            self.last_result = "?"
            self.status = "Signe dynamique non reconnu"
            self.visual_mode = "rejected"
            self.visual_label = "Mot non reconnu"
            self.visual_progress = 0.0
        self.last_detail = (
            f"DTW={result.distance:.2f} | marge={result.margin:.0%} | {result.reason}"
        )
        self.candidate = None
        self.candidate_since = None
        # Après un mot reconnu, attendre que toutes les mains quittent l'image
        # avant d'autoriser une nouvelle lettre ou un nouveau signe.
        self.rearm_lock = bool(result.accepted and result.label)
        self.absent_since = None

    def update(self, sample: HandFrame, timestamp: float, recognizer: DynamicWordRecognizer,
               ignore_motion_side: str | None = None) -> tuple[float, str]:
        self.new_prediction = None
        self.visual_mode = "idle"
        self.visual_label = ""
        self.visual_progress = 0.0
        if timestamp < self.completed_until and self.completed_letter:
            self.visual_mode = "complete"
            self.visual_label = self.completed_letter
            self.visual_progress = 1.0
        has_hand = bool(sample.detected)

        # Le verrou arrête aussi le calcul de mouvement, afin qu'un déplacement
        # fait pendant le relâchement ne devienne pas un segment à prédire.
        if self.rearm_lock:
            self.quiet_letter = None
            self.quiet_letter_since = None
            if has_hand:
                if (self.absent_since is not None
                        and timestamp - self.absent_since >= self.rearm_seconds):
                    # La main a été retirée assez longtemps puis est revenue.
                    self.rearm_lock = False
                    self.absent_since = None
                    self.last_letter = None
                    self.segmenter.reset()
                else:
                    self.absent_since = None
                    self.candidate = None
                    self.candidate_since = None
                    self.status = f"Retirez les mains {self.rearm_seconds:.1f} s, puis remettez-les"
                    self.visual_mode = "locked"
                    return self.segmenter.smoothed_speed, self.status
            else:
                if self.absent_since is None:
                    self.absent_since = timestamp
                elapsed_absent = timestamp - self.absent_since
                if elapsed_absent >= self.rearm_seconds:
                    self.rearm_lock = False
                    self.absent_since = None
                    self.last_letter = None
                    self.segmenter.reset()
                    self.candidate = None
                    self.candidate_since = None
                    self.status = "Prêt — montrez un signe"
                    self.visual_mode = "idle"
                    return 0.0, self.status
                self.candidate = None
                self.candidate_since = None
                self.status = (
                    f"Retirez les mains {self.rearm_seconds:.1f} s "
                    f"({elapsed_absent:.1f}/{self.rearm_seconds:.1f} s)"
                )
                self.visual_mode = "locked"
                return 0.0, self.status

        closed, speed, segment_status = self.segmenter.update(
            timestamp, sample.left, sample.right, ignore_side=ignore_motion_side,
            pose=sample.pose,
        )

        # Suivre en parallèle une pose de lettre stable. Le déplacement pour
        # former V, par exemple, ne doit pas être envoyé au classifieur de mots.
        if (sample.letter is not None
                and sample.confidence > self.letter_threshold
                and speed < self.segmenter.stop_speed):
            if sample.letter != self.quiet_letter:
                self.quiet_letter = sample.letter
                self.quiet_letter_since = timestamp
        else:
            self.quiet_letter = None
            self.quiet_letter_since = None

        if closed:
            stable_letter_pose = (
                sample.letter is not None
                and sample.confidence > self.letter_threshold
                and self.quiet_letter == sample.letter
                and self.quiet_letter_since is not None
                and timestamp - self.quiet_letter_since >= min(0.25, self.segmenter.pause_seconds)
            )
            if stable_letter_pose:
                # Laisser le flux continuer vers l'ajout de lettre ci-dessous.
                # La séquence de landmarks du segment court n'est pas un mot.
                closed = None
            else:
                self.new_prediction = recognizer.predict(
                    [frame.left for frame in closed], [frame.right for frame in closed],
                    self.word_max_distance, self.word_min_margin,
                    body_frames=[frame.pose for frame in closed],
                    body_weight=self.body_weight,
                )
                self._consume_word(self.new_prediction)
                return speed, self.status

        if self.segmenter.active:
            self.candidate = None
            self.candidate_since = None
            self.visual_mode = "motion"
            self.visual_label = "Capture du mot"
            self.status = f"{segment_status} — arrêtez le mouvement {self.segmenter.pause_seconds:.2f}s pour prédire"
            return speed, self.status

        if not has_hand:
            self.candidate = None
            self.candidate_since = None
            self.status = "Main absente — prêt"
            return speed, self.status

        label = sample.letter
        confidence = sample.confidence
        if label is None or confidence <= self.letter_threshold:
            self.candidate = None
            self.candidate_since = None
            if speed >= self.segmenter.stop_speed:
                self.visual_mode = "motion"
                self.visual_label = "Capture du mot"
            self.status = f"Confiance insuffisante — exige > {self.letter_threshold:.0%}"
            return speed, self.status
        if speed >= self.segmenter.stop_speed:
            self.candidate = None
            self.candidate_since = None
            self.visual_mode = "motion"
            self.visual_label = "Capture du mot"
            self.status = "Pose détectée, mais main encore en mouvement"
            return speed, self.status
        if label == self.last_letter:
            self.status = f"Lettre {label} déjà ajoutée — changez de pose"
            return speed, self.status
        if label != self.candidate:
            self.candidate = label
            self.candidate_since = timestamp
            self.visual_mode = "stability"
            self.visual_label = label
            self.status = f"Maintenez {label} pendant {self.stable_seconds:.1f} s"
            return speed, self.status

        assert self.candidate_since is not None
        elapsed = timestamp - self.candidate_since
        self.visual_mode = "stability"
        self.visual_label = label
        self.visual_progress = min(1.0, elapsed / max(self.stable_seconds, 1e-6))
        if elapsed >= self.stable_seconds:
            self.text += label
            self.last_letter = label
            self.last_result = label
            self.last_detail = f"MLP={confidence:.0%} | stable {elapsed:.1f}s"
            self.completed_letter = label
            self.completed_until = timestamp + 0.60
            self.rearm_lock = True
            self.absent_since = None
            self.visual_mode = "complete"
            self.visual_progress = 1.0
            self.candidate = None
            self.candidate_since = None
            self.status = f"Lettre {label} ajoutée"
        else:
            self.status = f"Maintenez {label} — {elapsed:.1f}/{self.stable_seconds:.1f} s"
        return speed, self.status


def _pose_values(result) -> np.ndarray:
    """Retourner les 33 repères Pose (x, y, z, visibilité) ou des zéros."""
    values = np.zeros((33, 4), dtype=np.float32)
    if result is not None and result.pose_landmarks:
        values = np.asarray([
            [point.x, point.y, point.z, float(getattr(point, "visibility", 1.0))]
            for point in result.pose_landmarks[0]
        ], dtype=np.float32).reshape(33, 4)
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0).reshape(132)


def _parse_hands(result, model, mean, std, classes, device, writing_hand: str,
                 mirror: bool, pose_result=None) -> HandFrame:
    left, right = ZERO_HAND.copy(), ZERO_HAND.copy()
    pose = _pose_values(pose_result)
    detected: list[tuple[np.ndarray, str, float]] = []
    best_letter: tuple[str, float, str] | None = None
    if not result.hand_landmarks:
        return HandFrame(left, right, detected, None, 0.0, None, pose)
    for landmarks, handedness_result in zip(result.hand_landmarks, result.handedness):
        points = np.asarray([[point.x, point.y, point.z] for point in landmarks], dtype=np.float32)
        handedness = handedness_result[0].category_name
        score = float(getattr(handedness_result[0], "score", 1.0))
        # Les images vidéo originales ne sont pas miroitées ; le fallback de côté
        # est toléré aussi par le DTW. On inverse seulement quand on miroir l'entrée.
        subject_hand = handedness
        if mirror:
            subject_hand = "Left" if handedness == "Right" else "Right"
        if subject_hand == "Left":
            left = points.reshape(63)
        else:
            right = points.reshape(63)
        detected.append((points, subject_hand, score))
        label, confidence = predict_landmarks(model, mean, std, classes, points, handedness, device)
        supported = supported_demo_class(label)
        wanted = writing_hand == "auto" or subject_hand == writing_hand
        if wanted and supported and (best_letter is None or confidence > best_letter[1]):
            best_letter = (label, confidence, subject_hand)
    if best_letter is None:
        return HandFrame(left, right, detected, None, 0.0, None, pose)
    return HandFrame(left, right, detected, best_letter[0], best_letter[1], best_letter[2], pose)


def _make_pose_landmarker(model_path: str | Path):
    """Créer MediaPipe Pose en mode vidéo pour la branche dynamique."""
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.35,
        min_pose_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def _draw_upper_body(frame: np.ndarray, pose_values: np.ndarray) -> None:
    """Afficher épaules, coudes et poignets pour contrôler le suivi Pose."""
    height, width = frame.shape[:2]
    points = np.asarray(pose_values, dtype=np.float32).reshape(33, 4)
    connections = ((11, 12), (11, 13), (13, 15), (12, 14), (14, 16))
    indexes = {index for edge in connections for index in edge}
    valid = {
        index: (int(np.clip(points[index, 0], 0, 1) * width),
                int(np.clip(points[index, 1], 0, 1) * height))
        for index in indexes if points[index, 3] >= 0.35
    }
    for first, second in connections:
        if first in valid and second in valid:
            cv2.line(frame, valid[first], valid[second], (255, 200, 90), 3, cv2.LINE_AA)
    for point in valid.values():
        cv2.circle(frame, point, 5, (255, 240, 150), -1, cv2.LINE_AA)


def _open_camera(index: int):
    backends = []
    for name in ("CAP_DSHOW", "CAP_MSMF", "CAP_ANY"):
        backend = getattr(cv2, name, None)
        if backend is not None:
            backends.append(backend)
    tried: set[int] = set()
    for backend in backends:
        if int(backend) in tried:
            continue
        tried.add(int(backend))
        capture = cv2.VideoCapture(index, backend)
        if capture.isOpened():
            return capture
        capture.release()
    raise RuntimeError(f"Impossible d'ouvrir la caméra {index}. Vérifie son index et les permissions Windows.")


def _draw_ui(frame: np.ndarray, state: CombinedInput, sample: HandFrame,
             speed: float, threshold: float, segment_active: bool,
             suggestions: list[str], selector_message: str) -> None:
    height, width = frame.shape[:2]
    panel_height = min(235, max(225, height // 3))
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, panel_height), (18, 25, 38), -1)
    cv2.addWeighted(overlay, 0.82, frame, 0.18, 0, frame)
    if segment_active or state.visual_mode == "motion":
        mode = "MOT EN MOUVEMENT"
    elif state.visual_mode == "suggestion":
        mode = "CHOIX NLP"
    else:
        mode = "LETTRE STATIQUE"
    current_letter = sample.letter or "?"
    lines = [
        f"COMBINED ASL  |  {mode}  |  vitesse {speed:.2f}",
        f"MLP instantané : {current_letter} {sample.confidence:.0%} (seuil {threshold:.0%})  |  dernier : {state.last_result} {state.last_detail}",
        f"État : {state.status}",
        f"Phrase : {state.text[-65:] or '—'}",
        "Lettres collées | signe dynamique = mot entier | ESPACE sépare | RETOUR efface | C vide | Q quitte",
    ]
    for index, text in enumerate(lines):
        color = (120, 235, 190) if index == 0 else (245, 247, 250)
        cv2.putText(frame, text[: max(24, width // 10)], (16, 28 + index * 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58 if index == 0 else 0.50,
                    color, 1, cv2.LINE_AA)

    suggestion_y = 154
    cv2.putText(frame, selector_message[: max(24, width // 10)], (16, suggestion_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (220, 230, 240), 1, cv2.LINE_AA)
    if suggestions:
        chip_x = 16
        chip_top, chip_bottom = 163, 187
        for index, word in enumerate(suggestions[:3], start=1):
            label = f"{index}: {word}"
            (label_width, _), _baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1
            )
            chip_width = label_width + 20
            if chip_x + chip_width > width - 12:
                break
            cv2.rectangle(frame, (chip_x, chip_top), (chip_x + chip_width, chip_bottom),
                          (48, 84, 91), -1)
            cv2.rectangle(frame, (chip_x, chip_top), (chip_x + chip_width, chip_bottom),
                          (112, 232, 184), 1)
            cv2.putText(frame, label, (chip_x + 10, chip_bottom - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 250, 250), 1, cv2.LINE_AA)
            chip_x += chip_width + 10

    if state.visual_mode == "stability":
        caption = f"LETTRE {state.visual_label} · stabilité {state.visual_progress:.0%}"
        bar_color = (112, 232, 184)
    elif state.visual_mode == "complete":
        caption = f"LETTRE {state.visual_label} VALIDÉE"
        bar_color = (80, 255, 150)
    elif state.visual_mode == "motion":
        caption = "MOUVEMENT EN COURS · capture du mot, prédiction à la pause"
        bar_color = (60, 170, 255)
    elif state.visual_mode == "word":
        caption = f"MOT {state.visual_label} RECONNU"
        bar_color = (60, 210, 255)
    elif state.visual_mode == "rejected":
        caption = "MOT DYNAMIQUE NON RECONNU"
        bar_color = (90, 130, 245)
    elif state.visual_mode == "locked":
        caption = "RELÂCHE LES MAINS POUR LE SIGNE SUIVANT"
        bar_color = (100, 145, 190)
    else:
        caption = "Pose stable > 80 % = lettre · mouvement continu = mot"
        bar_color = (150, 165, 185)

    bar_left, bar_right = 16, max(17, width - 16)
    caption_y = panel_height - 26
    bar_top, bar_bottom = panel_height - 18, panel_height - 8
    cv2.putText(frame, caption[: max(24, width // 10)], (bar_left, caption_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, (230, 238, 247), 1, cv2.LINE_AA)
    cv2.rectangle(frame, (bar_left, bar_top), (bar_right, bar_bottom), (55, 70, 88), -1)
    if state.visual_mode == "motion":
        # Segment orange mobile : le signe est en cours de capture.
        travel = max(1, bar_right - bar_left)
        pulse_width = max(1, int(travel * 0.22))
        offset = int((travel - pulse_width) * ((time.monotonic() * 0.8) % 1.0))
        cv2.rectangle(frame, (bar_left + offset, bar_top),
                      (bar_left + offset + pulse_width, bar_bottom), bar_color, -1)
    else:
        fill_width = int((bar_right - bar_left) * np.clip(state.visual_progress, 0.0, 1.0))
        if fill_width > 0:
            cv2.rectangle(frame, (bar_left, bar_top),
                          (bar_left + fill_width, bar_bottom), bar_color, -1)

def _run_stream(source, source_name: str, args, model, mean, std, classes,
                device, recognizer: DynamicWordRecognizer, show: bool,
                evaluator_label: str | None = None) -> dict:
    if isinstance(source, int):
        cap = _open_camera(source)
    else:
        cap = cv2.VideoCapture(str(source))
        if not cap.isOpened():
            raise RuntimeError(f"Impossible d'ouvrir la vidéo : {source}")
    fps_source = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps_source < 1:
        fps_source = 30.0
    state = CombinedInput(
        args.stable_seconds, args.letter_threshold,
        args.motion_start, args.motion_stop, args.pause_seconds,
        args.min_motion_seconds, args.max_motion_seconds,
        args.word_max_distance, args.word_min_margin, args.body_weight,
        args.rearm_seconds,
    )
    suggester = WordSuggester() if show else None
    gesture_selector = FingerGestureSelector(hold_seconds=0.65) if show else None
    selector_hand_lock_side: str | None = None
    selector_release_since: float | None = None
    suggestion_text_cache: str | None = None
    suggestions: list[str] = []
    start_wall = time.perf_counter()
    frame_count = 0
    last_timestamp_ms = 0
    predictions: list[WordPrediction] = []
    if show:
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
        if not args.windowed:
            try:
                cv2.setWindowProperty(WINDOW_TITLE, cv2.WND_PROP_FULLSCREEN,
                                      cv2.WINDOW_FULLSCREEN)
            except cv2.error as exc:
                print(f"Plein écran indisponible, fenêtre normale utilisée : {exc}")
    try:
        with ExitStack() as stack:
            landmarker = stack.enter_context(make_landmarker(args.landmarker, num_hands=2))
            pose_landmarker = (
                stack.enter_context(_make_pose_landmarker(args.pose_landmarker))
                if recognizer.uses_body else None
            )
            while True:
                ok, captured = cap.read()
                if not ok or captured is None:
                    break
                frame_count += 1
                if args.mirror and isinstance(source, int):
                    frame = cv2.flip(captured, 1)
                else:
                    frame = captured.copy()
                if isinstance(source, int):
                    timestamp = time.monotonic()
                    timestamp_ms = max(last_timestamp_ms + 1, int(timestamp * 1000))
                else:
                    timestamp = (frame_count - 1) / fps_source
                    timestamp_ms = max(last_timestamp_ms + 1, int(timestamp * 1000))
                last_timestamp_ms = timestamp_ms
                rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = landmarker.detect_for_video(image, timestamp_ms)
                pose_result = (
                    pose_landmarker.detect_for_video(image, timestamp_ms)
                    if pose_landmarker is not None else None
                )
                sample = _parse_hands(result, model, mean, std, classes, device,
                                      args.writing_hand, args.mirror and isinstance(source, int),
                                      pose_result=pose_result)
                if suggester is not None and state.text != suggestion_text_cache:
                    suggestions = suggester.suggestions(state.text)
                    suggestion_text_cache = state.text
                hands_by_side = {side: points for points, side, _ in sample.detected}
                writing_side = (
                    args.writing_hand if args.writing_hand in ("Left", "Right")
                    else sample.letter_hand
                )
                other_side = (
                    "Left" if writing_side == "Right" else "Right"
                ) if writing_side in ("Left", "Right") else None
                writing_points = hands_by_side.get(writing_side) if writing_side else None
                other_points = hands_by_side.get(other_side) if other_side else None
                finger_count = count_extended_fingers(other_points) if other_points is not None else None

                # Le mouvement de la main libre sert au choix des suggestions.
                # On ne le transmet donc pas au segmenteur DTW pendant ce geste.
                writing_speed = float("inf")
                if writing_side and writing_points is not None:
                    previous = state.segmenter.last_frame
                    if previous is None:
                        writing_speed = 0.0
                    else:
                        previous_points = previous.left if writing_side == "Left" else previous.right
                        delta = max(timestamp - previous.timestamp, 1e-3)
                        writing_speed = state.segmenter._hand_speed(previous_points, writing_points, delta)

                if selector_hand_lock_side is not None:
                    if hands_by_side.get(selector_hand_lock_side) is None or finger_count is None:
                        selector_hand_lock_side = None
                        selector_release_since = None
                    elif finger_count == 0:
                        if selector_release_since is None:
                            selector_release_since = timestamp
                        elif timestamp - selector_release_since >= 0.20:
                            selector_hand_lock_side = None
                            selector_release_since = None
                    else:
                        selector_release_since = None

                selection_mode = bool(
                    suggestions and writing_points is not None and other_points is not None
                    and other_side is not None and not state.segmenter.active
                    and writing_speed < state.segmenter.stop_speed
                )
                ignored_motion_side = selector_hand_lock_side
                if ignored_motion_side is None and selection_mode:
                    ignored_motion_side = other_side

                # Empêcher la main d'épellation de valider une nouvelle lettre
                # pendant que l'autre main maintient le choix 1, 2 ou 3.
                sample_for_input = sample
                if selection_mode or selector_hand_lock_side is not None:
                    sample_for_input = HandFrame(
                        sample.left, sample.right, sample.detected,
                        None, 0.0, sample.letter_hand, sample.pose,
                    )

                speed, status = state.update(
                    sample_for_input, timestamp, recognizer,
                    ignore_motion_side=ignored_motion_side,
                )
                if state.new_prediction is not None:
                    predictions.append(state.new_prediction)
                if suggester is not None and state.text != suggestion_text_cache:
                    suggestions = suggester.suggestions(state.text)
                    suggestion_text_cache = state.text

                selector_message = "Suggestions indisponibles"
                selected_option = None
                if gesture_selector is not None and suggester is not None:
                    option_count = len(suggestions) if selection_mode and not state.segmenter.active else 0
                    selected_option = gesture_selector.update(finger_count, option_count, timestamp)
                    if gesture_selector.candidate is not None:
                        selector_message = (
                            f"Maintiens {gesture_selector.candidate} doigt(s) : "
                            f"{gesture_selector.elapsed(timestamp):.1f}/{gesture_selector.hold_seconds:.2f}s"
                        )
                    elif selector_hand_lock_side is not None:
                        selector_message = "Mot choisi · baisse l'autre main à 0 doigt pour continuer"
                    elif suggestions:
                        selector_message = "Autre main : 1/2/3 doigts 0,65 s · Espace avant un signe dynamique"
                    elif state.text and not state.text.endswith(" "):
                        selector_message = "Épelle encore : les suggestions arrivent après 2 lettres"
                    else:
                        selector_message = "Suggestions disponibles après au moins 2 lettres"

                    if selected_option is not None and suggestions:
                        state.text, completed_word = suggester.accept(state.text, selected_option)
                        state.rearm_lock = True
                        state.absent_since = None
                        state.last_result = completed_word.upper()
                        state.last_detail = f"Suggestion NLP {selected_option}/3"
                        state.status = f"Mot choisi : {completed_word} — retirez les mains pour continuer"
                        state.visual_mode = "suggestion"
                        state.visual_label = completed_word.upper()
                        state.visual_progress = 1.0
                        selector_hand_lock_side = other_side
                        selector_release_since = None
                        selector_message = "Mot choisi · baisse l'autre main à 0 doigt pour continuer"

                # Rafraîchir les choix après qu'une nouvelle lettre a été ajoutée.
                if suggester is not None and state.text != suggestion_text_cache:
                    suggestions = suggester.suggestions(state.text)
                    suggestion_text_cache = state.text
                for points, side, _ in sample.detected:
                    draw_hand(frame, points, (112, 232, 184) if side == writing_side else (82, 178, 255))
                if recognizer.uses_body:
                    _draw_upper_body(frame, sample.pose)

                if show:
                    _draw_ui(frame, state, sample, speed, args.letter_threshold,
                             bool(state.segmenter.active), suggestions, selector_message)
                    cv2.imshow(WINDOW_TITLE, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key == ord("c"):
                        state.clear()
                    elif key == 8:
                        state.backspace()
                    elif key == 32:
                        if state.text and not state.text.endswith(" "):
                            state.text += " "
    finally:
        cap.release()
        if show:
            cv2.destroyAllWindows()
    tail = state.segmenter.flush()
    if tail:
        result_word = recognizer.predict([x.left for x in tail], [x.right for x in tail],
                                         args.word_max_distance, args.word_min_margin,
                                         body_frames=[x.pose for x in tail],
                                         body_weight=args.body_weight)
        state._consume_word(result_word)
        predictions.append(result_word)
    elapsed = time.perf_counter() - start_wall
    predicted_words = [item.label for item in predictions if item.accepted and item.label]
    return {
        "source": source_name,
        "frames": frame_count,
        "elapsed_seconds": elapsed,
        "fps": frame_count / elapsed if elapsed else 0.0,
        "label": evaluator_label,
        "predicted_words": predicted_words,
        "top_word": predicted_words[0] if predicted_words else "",
        "text": state.text,
        "segments": len(predictions),
        "accepted": len(predicted_words),
        "last_distance": predictions[-1].distance if predictions else None,
        "last_margin": predictions[-1].margin if predictions else None,
        "uses_body_landmarks": recognizer.uses_body,
        "body_weight": args.body_weight if recognizer.uses_body else 0.0,
    }


def evaluate_root(args, model, mean, std, classes, device, recognizer) -> int:
    root = Path(args.evaluate_root)
    reference_ids = recognizer.reference_ids
    records: list[dict] = []
    words = sorted(reference_ids)
    for word in words:
        class_dir = root / word
        if not class_dir.is_dir():
            print(f"[ABSENT] {word}: dossier vidéo introuvable")
            continue
        files = sorted(class_dir.glob("*.mp4"))
        held_out = [path for path in files if path.stem not in reference_ids.get(word, set())]
        for path in held_out:
            print(f"Test {word}/{path.name} ...", flush=True)
            row = _run_stream(path, str(path), args, model, mean, std, classes,
                              device, recognizer, False, evaluator_label=word)
            records.append(row)
            got = row["top_word"] or "rejeté"
            print(f"  vrai={word:<12} prédit={got:<12} segments={row['segments']} fps={row['fps']:.1f}")
    if not records:
        raise RuntimeError(f"Aucune vidéo de test hors références dans {root}")

    correct = sum(row["top_word"] == row["label"] for row in records)
    covered = sum(bool(row["top_word"]) for row in records)
    accuracy = correct / len(records)
    coverage = covered / len(records)
    selective_accuracy = correct / covered if covered else 0.0
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = ROOT / "results" / f"heldout_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    report = {
        "video_count": len(records),
        "classes_with_holdout_videos": sorted({row["label"] for row in records}),
        "accuracy_including_rejections": accuracy,
        "coverage": coverage,
        "accuracy_when_accepted": selective_accuracy,
        "mean_inference_fps": float(np.mean([row["fps"] for row in records])),
        "word_max_distance": args.word_max_distance,
        "word_min_margin": args.word_min_margin,
        "motion_start": args.motion_start,
        "motion_stop": args.motion_stop,
        "csv": str(csv_path),
    }
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\nRÉSUMÉ HORS RÉFÉRENCES")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print("Classes sans clip hors références : " + ", ".join(sorted(set(words) - set(report["classes_with_holdout_videos"]))))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="index caméra OpenCV")
    parser.add_argument("--video", help="lire une vidéo à la place de la webcam")
    parser.add_argument("--evaluate-root", help="tester les clips hors références sous <racine>/<mot>/*.mp4")
    parser.add_argument("--headless", action="store_true", help="ne pas ouvrir la fenêtre vidéo (tests/clips)")
    parser.add_argument("--windowed", action="store_true", help="afficher une fenêtre normale au lieu du plein écran")
    parser.add_argument("--model", default=str(DEFAULT_MODEL))
    parser.add_argument("--landmarker", default=str(DEFAULT_LANDMARKER))
    parser.add_argument("--pose-landmarker", default=str(DEFAULT_POSE_LANDMARKER),
                        help="modèle MediaPipe Pose utilisé seulement avec une banque de références corps")
    parser.add_argument("--references", default=str(DEFAULT_REFERENCES))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--writing-hand", choices=("Right", "Left", "auto"), default="Right")
    parser.add_argument("--mirror", action="store_true", help="miroiter l'entrée caméra")
    parser.add_argument("--stable-seconds", type=float, default=0.70,
                        help="durée de pose stable requise pour ajouter une lettre")
    parser.add_argument("--letter-threshold", type=float, default=0.80,
                        help="confiance minimale; la lettre doit dépasser strictement ce seuil")
    parser.add_argument("--rearm-seconds", type=float, default=0.50,
                        help="durée pendant laquelle toutes les mains doivent être absentes avant une nouvelle détection")
    parser.add_argument("--motion-start", type=float, default=0.35, help="vitesse normalisée pour déclencher un segment")
    parser.add_argument("--motion-stop", type=float, default=0.22, help="seuil bas de vitesse pour la pause")
    parser.add_argument("--pause-seconds", type=float, default=0.35)
    parser.add_argument("--min-motion-seconds", type=float, default=0.20)
    parser.add_argument("--max-motion-seconds", type=float, default=4.0)
    parser.add_argument("--word-max-distance", type=float, default=None,
                         help="seuil de rejet DTW (automatique : 24 mains seules, 32 mains+corps)")
    parser.add_argument("--word-min-margin", type=float, default=0.08)
    parser.add_argument("--body-weight", type=float, default=2.0,
                        help="poids des repères épaules/coudes/poignets pour les références corps")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    for path, label in ((args.model, "modèle lettres"), (args.landmarker, "MediaPipe mains"),
                        (args.references, "références DTW")):
        if not Path(path).exists():
            raise FileNotFoundError(f"{label} introuvable : {path}")
    device = select_device(torch, args.device)
    model, mean, std, classes = load_classifier(args.model, device)
    recognizer = DynamicWordRecognizer(args.references)
    if args.word_max_distance is None:
        args.word_max_distance = 32.0 if recognizer.uses_body else 24.0
    if recognizer.uses_body and not Path(args.pose_landmarker).is_file():
        raise FileNotFoundError(f"Modèle MediaPipe Pose introuvable : {args.pose_landmarker}")
    print(f"Modèle lettres: {len(classes)} classes | appareil: {device}")
    feature_mode = "mains + haut du corps" if recognizer.uses_body else "mains seules"
    print(f"Mots DTW: {len(recognizer.labels)} classes | références: {len(recognizer.references)} vidéos | {feature_mode}")
    if recognizer.uses_body:
        print(f"Poids des repères du corps: {args.body_weight:g}")
    if args.evaluate_root:
        return evaluate_root(args, model, mean, std, classes, device, recognizer)
    if args.video:
        row = _run_stream(args.video, args.video, args, model, mean, std, classes,
                          device, recognizer, not args.headless)
        print(json.dumps(row, indent=2, ensure_ascii=False))
        return 0
    row = _run_stream(args.camera, f"camera:{args.camera}", args, model, mean, std,
                      classes, device, recognizer, True)
    print(f"Caméra fermée — texte final : {row['text']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
