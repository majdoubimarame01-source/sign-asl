"""Démo webcam : lettres ASL statiques, suggestions de mots et sélection à deux mains."""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
import torch

from asl_pipeline.gestures import FingerGestureSelector, count_extended_fingers
from asl_pipeline.language import WordSuggester
from asl_pipeline.modeling import build_mlp, normalize_hands
from asl_pipeline.speech import SpeechAssistant
from asl_pipeline.vision import read_image

# Connexions entre les 21 landmarks utilisées pour dessiner le squelette sur l'image.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)
# La démo classe des images fixes ; les trajectoires de J et Z ne sont pas modélisées.
MOVEMENT_CLASSES = frozenset({"J", "Z"})


def supported_demo_class(label: str) -> bool:
    """Indiquer si une classe peut être épelée avec le classifieur statique."""
    return label not in MOVEMENT_CLASSES


@dataclass(frozen=True)
class ControllerState:
    """État de saisie à afficher après le traitement d'une image webcam."""

    text: str
    status: str
    candidate: str | None
    confidence: float
    committed: str | None = None


@dataclass(frozen=True)
class VerificationState:
    """État du contrôle temporaire d'une lettre cible."""
    target: str
    status: str
    remaining: float
    detected: str | None = None
    committed: bool = False


@dataclass(frozen=True)
class DetectedHand:
    """Prédiction et identité physique associés à une main détectée."""
    handedness: str
    subject_hand: str
    points: np.ndarray
    label: str
    confidence: float


class LetterController:
    """Valider une lettre assez confiante après une durée de stabilité.

    Une autre lettre peut suivre directement. Pour répéter la même lettre, la main
    doit d'abord être absente pendant ``rearm_seconds`` afin de réarmer la saisie.
    """

    def __init__(self, threshold: float = 0.80, stable_seconds: float = 1.0,
                 rearm_seconds: float = 0.35) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if stable_seconds <= 0 or rearm_seconds < 0:
            raise ValueError("stable_seconds must be positive and rearm_seconds non-negative")
        self.threshold = threshold
        self.stable_seconds = stable_seconds
        self.rearm_seconds = rearm_seconds
        self.text = ""
        self._candidate: str | None = None
        self._candidate_since: float | None = None
        self._last_committed: str | None = None
        self._no_hand_since: float | None = None

    def reset(self) -> None:
        """Effacer le texte et réinitialiser l'état de stabilisation."""
        self.text = ""
        self._candidate = None
        self._candidate_since = None
        self._last_committed = None
        self._no_hand_since = None

    def clear_candidate(self) -> None:
        """Annuler la lettre en cours de stabilisation sans effacer le texte."""
        self._candidate = None
        self._candidate_since = None

    def backspace(self) -> None:
        """Supprimer le dernier caractère du texte."""
        self.text = self.text[:-1]

    def add_space(self) -> None:
        """Ajouter un espace seulement si le texte n'en a pas déjà un à la fin."""
        if self.text and not self.text.endswith(" "):
            self.text += " "

    def commit_verified(self, label: str) -> None:
        """Ajouter une lettre validée par le test guidé, ou effacer avec ``del``."""
        if label == "del":
            self.backspace()
        else:
            self.text += label
        self._last_committed = label
        self._candidate = None
        self._candidate_since = None

    def candidate_elapsed(self, now: float) -> float:
        """Retourner le temps écoulé depuis le début de la prédiction candidate."""
        if self._candidate_since is None:
            return 0.0
        return max(0.0, now - self._candidate_since)

    def update(self, label: str | None, confidence: float, now: float,
               hand_present: bool = True) -> ControllerState:
        """Mettre à jour le texte à partir de la classe et de la confiance courantes."""
        confidence = float(confidence)
        committed = None

        if not hand_present:
            self._candidate = None
            self._candidate_since = None
            if self._no_hand_since is None:
                self._no_hand_since = now
            elif now - self._no_hand_since >= self.rearm_seconds:
                self._last_committed = None
            return ControllerState(self.text, "no_hand", None, confidence)

        self._no_hand_since = None
        if label is None or confidence < self.threshold:
            self._candidate = None
            self._candidate_since = None
            return ControllerState(self.text, "uncertain", None, confidence)

        if label == self._last_committed:
            self._candidate = None
            self._candidate_since = None
            return ControllerState(self.text, "committed", label, confidence)

        if label != self._candidate:
            self._candidate = label
            self._candidate_since = now
            return ControllerState(self.text, "stabilizing", label, confidence)

        assert self._candidate_since is not None
        if now - self._candidate_since < self.stable_seconds:
            return ControllerState(self.text, "stabilizing", label, confidence)

        if label == "del":
            self.backspace()
        else:
            self.text += label
        self._last_committed = label
        self._candidate = None
        self._candidate_since = None
        committed = label
        return ControllerState(self.text, "committed", label, confidence, committed)


class LetterVerifier:
    """Guider l'utilisateur sur une cible pendant une fenêtre de dix secondes."""

    def __init__(self, threshold: float = 0.80, stable_seconds: float = 1.0,
                 duration_seconds: float = 10.0) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        if stable_seconds <= 0 or duration_seconds <= 0:
            raise ValueError("stable_seconds and duration_seconds must be positive")
        self.threshold = threshold
        self.stable_seconds = stable_seconds
        self.duration_seconds = duration_seconds
        self.target: str | None = None
        self.started_at: float | None = None
        self.match_started_at: float | None = None
        self.active = False
        self.last_state: VerificationState | None = None

    def start(self, target: str, now: float) -> None:
        """Démarrer le contrôle d'une cible statique autorisée."""
        target = target.upper()
        if len(target) != 1 or target not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            raise ValueError("Choisissez une lettre de A a Z")
        if not supported_demo_class(target):
            raise ValueError("J et Z demandent un mouvement et sont exclues de cette demo")
        self.target = target
        self.started_at = now
        self.match_started_at = None
        self.active = True
        self.last_state = VerificationState(target, "waiting", self.duration_seconds)

    def cancel(self) -> None:
        """Annuler le contrôle actif sans modifier le texte."""
        self.active = False
        self.match_started_at = None

    def update(self, detected: str | None, confidence: float, now: float) -> VerificationState | None:
        """Signaler incertain, différent, en cours, réussi ou expiré."""
        if not self.active or self.target is None or self.started_at is None:
            return self.last_state
        remaining = max(0.0, self.duration_seconds - (now - self.started_at))
        status = "uncertain"
        committed = False

        if detected is not None and confidence >= self.threshold:
            if not supported_demo_class(detected):
                status = "unsupported"
                self.match_started_at = None
            elif detected == self.target:
                if self.match_started_at is None:
                    self.match_started_at = now
                if now - self.match_started_at >= self.stable_seconds:
                    status = "success"
                    committed = True
                    self.active = False
                else:
                    status = "matching"
            else:
                status = "mismatch"
                self.match_started_at = None
        else:
            self.match_started_at = None

        if self.active and remaining <= 0.0:
            status = "timeout"
            self.active = False
        state = VerificationState(self.target, status, remaining, detected, committed)
        self.last_state = state
        return state


def select_device(torch_module, requested: str) -> torch.device:
    """Résoudre auto/CPU/CUDA et refuser une demande CUDA indisponible."""
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch_module.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return torch.device("cuda")
    return torch.device("cuda" if torch_module.cuda.is_available() else "cpu")


def load_classifier(model_path: str | Path, device: torch.device):
    """Charger un bundle MLP PyTorch ou un classifieur scikit-learn sérialisé."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"Classifier bundle not found: {model_path}")

    if model_path.suffix.lower() == ".joblib":
        bundle = joblib.load(model_path)
        required = {"model_type", "estimator", "mean", "std", "classes", "n_classes"}
        missing = required.difference(bundle)
        if missing:
            raise ValueError(f"Classifier bundle is missing fields: {sorted(missing)}")
        if bundle["model_type"] != "sklearn" or not hasattr(bundle["estimator"], "predict_proba"):
            raise ValueError("The joblib bundle must contain a scikit-learn estimator with predict_proba")
        model = bundle["estimator"]
        mean = np.asarray(bundle["mean"], dtype=np.float32)
        std = np.asarray(bundle["std"], dtype=np.float32)
        classes = list(bundle["classes"])
        n_classes = int(bundle["n_classes"])
        if len(classes) != n_classes or len(model.classes_) != n_classes:
            raise ValueError("Classifier class list does not match the estimator classes")
    else:
        # The .pt bundle is produced by day3_train_gpu.py and contains NumPy arrays.
        bundle = torch.load(model_path, map_location=device, weights_only=False)
        required = {"state", "mean", "std", "classes", "n_classes"}
        missing = required.difference(bundle)
        if missing:
            raise ValueError(f"Classifier bundle is missing fields: {sorted(missing)}")
        classes = list(bundle["classes"])
        n_classes = int(bundle["n_classes"])
        if len(classes) != n_classes:
            raise ValueError("Classifier class list does not match n_classes")
        model = build_mlp(n_classes).to(device)
        model.load_state_dict(bundle["state"])
        model.eval()
        mean = np.asarray(bundle["mean"], dtype=np.float32)
        std = np.asarray(bundle["std"], dtype=np.float32)

    if mean.shape != (63,) or std.shape != (63,) or not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise ValueError("Classifier normalization arrays must be finite vectors of length 63")
    if np.any(std <= 0):
        raise ValueError("Classifier standard deviations must be positive")
    return model, mean, std, classes


@torch.inference_mode()
def predict_landmarks(model, mean: np.ndarray, std: np.ndarray, classes: list[str],
                      points: np.ndarray, handedness: str, device: torch.device):
    """Normaliser une main, produire ses probabilités et retourner la meilleure classe."""
    points = np.asarray(points, dtype=np.float32)
    if points.shape != (21, 3):
        raise ValueError(f"Expected one hand with 21 xyz points, got {points.shape}")
    features = normalize_hands(points[None, :, :], np.array([handedness == "Left"]))
    standardized = (features - mean) / std
    if isinstance(model, torch.nn.Module):
        tensor = torch.as_tensor(standardized, dtype=torch.float32, device=device)
        probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
    else:
        probabilities = np.asarray(model.predict_proba(standardized)[0], dtype=np.float64)
    if probabilities.shape != (len(classes),) or not np.isfinite(probabilities).all():
        raise ValueError("Classifier returned invalid class probabilities")
    index = int(np.argmax(probabilities))
    return classes[index], float(probabilities[index])


def make_landmarker(model_path: str | Path, num_hands: int = 1):
    """Créer le suivi MediaPipe VIDEO pour une ou deux mains."""
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def analyze_image(image_path: str | Path, model_path: str | Path, landmarker_path: str | Path,
                  threshold: float, device: torch.device) -> int:
    """Exécuter une prédiction ponctuelle sur une image sans ouvrir la caméra."""
    image = read_image(image_path)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    model, mean, std, classes = load_classifier(model_path, device)
    with make_landmarker(landmarker_path) as landmarker:
        rgb = np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        result = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), 1)
    if not result.hand_landmarks:
        print("Aucune main détectée.")
        return 1
    points = np.array([[point.x, point.y, point.z] for point in result.hand_landmarks[0]], dtype=np.float32)
    handedness = result.handedness[0][0].category_name
    label, confidence = predict_landmarks(model, mean, std, classes, points, handedness, device)
    shown = label if confidence >= threshold and supported_demo_class(label) else "?"
    reason = "" if supported_demo_class(label) else ", J/Z hors périmètre"
    print(f"Prédiction image : {shown} (classe={label}, confiance={confidence:.3f}, "
          f"seuil={threshold:.2f}{reason})")
    return 0


def draw_hand(frame, points: np.ndarray, color: tuple[int, int, int] = (40, 210, 40)) -> None:
    """Dessiner un squelette contrasté pour distinguer les deux rôles de main."""
    height, width = frame.shape[:2]
    pixels = [(int(x * width), int(y * height)) for x, y, _ in points]
    for start, end in HAND_CONNECTIONS:
        # Un contour sombre conserve le contraste sur les vêtements et le décor.
        cv2.line(frame, pixels[start], pixels[end], (18, 23, 32), 6, cv2.LINE_AA)
        cv2.line(frame, pixels[start], pixels[end], color, 3, cv2.LINE_AA)
    for x, y in pixels:
        cv2.circle(frame, (x, y), 6, (18, 23, 32), -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 4, color, -1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 1, (245, 249, 252), -1, cv2.LINE_AA)


def draw_panel(frame, box: tuple[int, int, int, int], color: tuple[int, int, int],
               alpha: float = 0.88, radius: int = 12) -> None:
    """Dessiner un panneau sombre arrondi et translucide sur la vidéo."""
    x1, y1, x2, y2 = box
    radius = max(0, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    layer = frame.copy()
    cv2.rectangle(layer, (x1 + radius, y1), (x2 - radius, y2), color, -1)
    cv2.rectangle(layer, (x1, y1 + radius), (x2, y2 - radius), color, -1)
    for center in ((x1 + radius, y1 + radius), (x2 - radius, y1 + radius),
                   (x1 + radius, y2 - radius), (x2 - radius, y2 - radius)):
        cv2.circle(layer, center, radius, color, -1, cv2.LINE_AA)
    cv2.addWeighted(layer, alpha, frame, 1.0 - alpha, 0, frame)


def draw_progress_bar(frame, x: int, y: int, width: int, height: int,
                      progress: float, color: tuple[int, int, int]) -> None:
    """Afficher une barre de progression bornée entre 0 et 100 %."""
    if width <= 0 or height <= 0:
        return
    progress = float(np.clip(progress, 0.0, 1.0))
    cv2.rectangle(frame, (x, y), (x + width, y + height), (54, 62, 76), -1)
    fill_width = int(width * progress)
    if fill_width:
        cv2.rectangle(frame, (x, y), (x + fill_width, y + height), color, -1)


def render_overlay(frame, prediction: str, confidence: float, state: ControllerState,
                   threshold: float, stable_seconds: float, candidate_elapsed: float,
                   suggestions: list[str], selector_message: str, role_message: str,
                   verification_message: str) -> None:
    """Construire une interface webcam lisible avec état, texte et commandes."""
    height, width = frame.shape[:2]
    if width < 360 or height < 250:
        # Garder une version compacte si la webcam fournit une petite résolution.
        cv2.rectangle(frame, (0, 0), (width, min(height, 150)), (18, 23, 32), -1)
        compact = [
            f"ASL  |  {prediction}  |  {confidence:.0%}",
            f"{state.status}  {min(candidate_elapsed, stable_seconds):.1f}/{stable_seconds:.1f}s",
            f"TEXTE: {state.text[-24:] or '-'}",
            "  ".join(f"{index + 1}:{word}" for index, word in enumerate(suggestions)) or selector_message,
            role_message,
            "ESPACE espace | RETOUR effacer | C vider | Q quitter",
        ]
        for index, line in enumerate(compact):
            cv2.putText(frame, line[: max(12, width // 8)], (8, 20 + index * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43, (245, 248, 252), 1, cv2.LINE_AA)
        return

    # Palette BGR : bleu nuit pour les panneaux, menthe pour la saisie,
    # ambre pour la main de sélection et corail pour une confiance insuffisante.
    white = (245, 248, 252)
    muted = (169, 183, 199)
    mint = (112, 232, 184)
    amber = (82, 178, 255)
    coral = (92, 106, 246)
    navy = (19, 25, 37)
    panel = (24, 31, 45)
    font = cv2.FONT_HERSHEY_DUPLEX

    # Barre supérieure : nom du mode et légende des couleurs des deux mains.
    header_height = max(44, min(58, int(height * 0.12)))
    draw_panel(frame, (8, 8, width - 8, header_height), navy, alpha=0.90, radius=10)
    cv2.circle(frame, (25, 31), 5, mint, -1, cv2.LINE_AA)
    cv2.putText(frame, "ASL  /  CLAVIER VISUEL", (39, 36), font, 0.53, white, 1, cv2.LINE_AA)
    cv2.circle(frame, (width - 194, 30), 5, mint, -1, cv2.LINE_AA)
    cv2.putText(frame, "EPELLATION", (width - 182, 35), font, 0.40, white, 1, cv2.LINE_AA)
    cv2.circle(frame, (width - 72, 30), 5, amber, -1, cv2.LINE_AA)
    cv2.putText(frame, "CHOIX", (width - 61, 35), font, 0.40, white, 1, cv2.LINE_AA)

    # Bandeau inférieur en deux cartes, pour laisser la main visible au centre.
    panel_height = max(164, min(205, int(height * 0.34)))
    panel_x1, panel_x2 = 10, width - 10
    panel_y1 = max(header_height + 12, height - panel_height - 10)
    panel_y2 = height - 8
    draw_panel(frame, (panel_x1, panel_y1, panel_x2, panel_y2), panel, alpha=0.91, radius=14)
    usable_width = panel_x2 - panel_x1
    split_x = panel_x1 + max(210, int(usable_width * 0.39))
    split_x = min(split_x, panel_x2 - 170)
    cv2.line(frame, (split_x, panel_y1 + 12), (split_x, panel_y2 - 12),
             (62, 73, 91), 1, cv2.LINE_AA)

    # Carte lettre : classe prédite, confiance et temps de stabilité.
    left_x = panel_x1 + 15
    card_top = panel_y1 + 24
    displayed_letter = prediction if prediction else "?"
    letter_color = mint if confidence >= threshold and displayed_letter != "?" else coral
    cv2.putText(frame, "LETTRE DETECTEE", (left_x, card_top), font, 0.39, muted, 1, cv2.LINE_AA)
    cv2.putText(frame, displayed_letter, (left_x + 2, card_top + 61), font, 1.75,
                letter_color, 2, cv2.LINE_AA)
    detail_x = left_x + 77
    cv2.putText(frame, f"{confidence:.0%} confiance", (detail_x, card_top + 27),
                font, 0.48, white, 1, cv2.LINE_AA)
    state_labels = {
        "stabilizing": "MAINTENEZ LA POSE",
        "committed": "LETTRE AJOUTEE",
        "verified": "CIBLE VALIDEE",
        "uncertain": "AJUSTEZ LA MAIN",
        "no_hand": "MAIN ABSENTE",
        "word_selected": "MOT AJOUTE",
    }
    state_label = state_labels.get(state.status, "VERIFICATION" if state.status.startswith("verify_")
                                   else state.status.upper())
    cv2.putText(frame, state_label[:22], (detail_x, card_top + 49), font, 0.36,
                mint if state.status in {"stabilizing", "committed", "verified"} else muted,
                1, cv2.LINE_AA)
    bar_width = max(70, split_x - detail_x - 14)
    conf_color = mint if confidence >= threshold else coral
    draw_progress_bar(frame, detail_x, card_top + 60, bar_width, 6, confidence, conf_color)
    stable_progress = min(candidate_elapsed / stable_seconds, 1.0) if stable_seconds > 0 else 0.0
    if state.status in {"committed", "verified"}:
        stable_progress = 1.0
    stable_text_y = min(panel_y2 - 21, card_top + 91)
    cv2.putText(frame, f"STABILITE  {min(candidate_elapsed, stable_seconds):.1f}/{stable_seconds:.1f}s",
                (detail_x, stable_text_y), font, 0.34, muted, 1, cv2.LINE_AA)
    draw_progress_bar(frame, detail_x, stable_text_y + 8, bar_width, 5, stable_progress, mint)

    # Carte de saisie : texte épelé, propositions et retour des gestes.
    right_x = split_x + 15
    right_width = panel_x2 - right_x - 12
    cv2.putText(frame, "TEXTE SAISI", (right_x, card_top), font, 0.39, muted, 1, cv2.LINE_AA)
    has_action_column = right_width >= 470
    action_x = right_x + int(right_width * 0.58) if has_action_column else panel_x2 - 12
    text_column_width = action_x - right_x - (16 if has_action_column else 0)
    typed_text = state.text[-max(18, min(44, text_column_width // 13)):] or "Commencez a epeler..."
    cv2.putText(frame, typed_text, (right_x, card_top + 29), font, 0.57, white, 1, cv2.LINE_AA)
    cv2.putText(frame, role_message[:max(18, text_column_width // 8)],
                (right_x, card_top + 49), font, 0.30, muted, 1, cv2.LINE_AA)

    suggestion_y = card_top + 75
    suggestion_limit_x = action_x - 10 if has_action_column else panel_x2 - 12
    if suggestions:
        chip_x = right_x
        for index, word in enumerate(suggestions[:3]):
            label = f"{index + 1}  {word}"
            (text_width, _), _ = cv2.getTextSize(label, font, 0.40, 1)
            chip_width = text_width + 18
            if chip_x + chip_width > suggestion_limit_x:
                break
            draw_panel(frame, (chip_x, suggestion_y - 15, chip_x + chip_width, suggestion_y + 9),
                       (42, 56, 69), alpha=0.96, radius=8)
            cv2.putText(frame, label, (chip_x + 9, suggestion_y + 2), font, 0.40,
                        mint if index == 0 else white, 1, cv2.LINE_AA)
            chip_x += chip_width + 7
    else:
        cv2.putText(frame, "SUGGESTIONS APRES 2 LETTRES", (right_x, suggestion_y + 2),
                    font, 0.37, muted, 1, cv2.LINE_AA)

    if has_action_column:
        cv2.line(frame, (action_x, panel_y1 + 12), (action_x, panel_y2 - 12),
                 (62, 73, 91), 1, cv2.LINE_AA)
        cv2.putText(frame, "CHOIX PAR L'AUTRE MAIN", (action_x + 12, card_top),
                    font, 0.38, muted, 1, cv2.LINE_AA)
        finger_x = action_x + 12
        for number in (1, 2, 3):
            label = f"{number} DOIGT" if number == 1 else f"{number} DOIGTS"
            cv2.putText(frame, label, (finger_x, card_top + 31), font, 0.38,
                        amber, 1, cv2.LINE_AA)
            finger_x += int((panel_x2 - action_x - 20) / 3)
        action_width = panel_x2 - action_x - 20
        cv2.putText(frame, selector_message[:max(18, action_width // 7)],
                    (action_x + 12, card_top + 58), font, 0.32,
                    amber if "gardez" in selector_message else white, 1, cv2.LINE_AA)
        cv2.putText(frame, verification_message[:max(18, action_width // 7)],
                    (action_x + 12, card_top + 82), font, 0.31, muted, 1, cv2.LINE_AA)
    else:
        feedback_y = min(panel_y2 - 38, card_top + 103)
        cv2.putText(frame, selector_message[:max(16, right_width // 8)], (right_x, feedback_y),
                    font, 0.34, amber if "gardez" in selector_message else muted, 1, cv2.LINE_AA)
        cv2.putText(frame, verification_message[:max(16, right_width // 8)],
                    (right_x, feedback_y + 18), font, 0.31, white, 1, cv2.LINE_AA)

    # Raccourcis dans le pied du panneau : visibles sans masquer le squelette des mains.
    footer = "[ESPACE] espace  [RETOUR] effacer  [C] vider  [T] lire  [Q] quitter"
    cv2.putText(frame, footer, (panel_x1 + 15, panel_y2 - 6), font, 0.32, muted, 1, cv2.LINE_AA)


def run_camera(camera_index: int, model_path: str | Path, landmarker_path: str | Path,
               threshold: float, stable_seconds: float, rearm_seconds: float,
               device: torch.device, mirror: bool = False,
               writing_hand: str = "Right") -> int:
    """Boucle webcam complète : détecter les mains, épeler, suggérer et éditer le texte."""
    # Charger une seule fois le modèle et préparer les états de saisie, de vérification,
    # de suggestions et de sélection gestuelle avant d'ouvrir la caméra.
    model, mean, std, classes = load_classifier(model_path, device)
    controller = LetterController(threshold, stable_seconds, rearm_seconds)
    verifier = LetterVerifier(threshold, stable_seconds, duration_seconds=10.0)
    suggester = WordSuggester()
    gesture_selector = FingerGestureSelector(hold_seconds=0.65)
    # Par défaut, la main droite épelle. ``auto`` garde l'ancien choix par première
    # main isolée, et la touche M permet toujours de remplacer le choix manuellement.
    primary_subject_hand: str | None = None if writing_hand == "auto" else writing_hand
    verify_pending = False
    verification_message = "V: verifier une lettre cible A-I ou K-Y (10s)"
    verification_feedback_until = 0.0
    role_notice = ""
    role_notice_until = 0.0
    speech_notice = ""
    speech_notice_until = 0.0
    # Acquérir les images OpenCV ; le bloc finally libère toujours la caméra et les fenêtres.
    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(f"Could not open camera {camera_index}; check camera permissions or try --camera N")

    speech_assistant = SpeechAssistant()
    last_timestamp_ms = 0
    try:
        with make_landmarker(landmarker_path, num_hands=2) as landmarker:
            while True:
                success, captured = camera.read()
                if not success:
                    raise RuntimeError("Could not read a frame from the webcam")
                # OpenCV fournit du BGR ; MediaPipe attend du RGB. Le timestamp doit
                # croître à chaque image en mode VIDEO, même si la capture est rapide.
                frame = cv2.flip(captured, 1) if mirror else captured
                rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                timestamp_ms = max(last_timestamp_ms + 1, int(time.monotonic() * 1000))
                last_timestamp_ms = timestamp_ms
                result = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms
                )
                now = time.monotonic()
                predicted = "?"
                confidence = 0.0
                elapsed = 0.0
                raw_label = None
                detected_hands: list[DetectedHand] = []
                # Classer chaque main détectée avec le même modèle et conserver sa
                # latéralité pour distinguer la main qui épelle de l'autre main.
                for landmarks, handedness_result in zip(result.hand_landmarks, result.handedness):
                    points = np.array(
                        [[point.x, point.y, point.z] for point in landmarks], dtype=np.float32
                    )
                    handedness = handedness_result[0].category_name
                    label, hand_confidence = predict_landmarks(
                        model, mean, std, classes, points, handedness, device
                    )
                    # MediaPipe inverse Left/Right si l'image passée au modèle est miroir.
                    # On garde son étiquette pour normaliser, et on calcule le côté physique
                    # pour respecter --writing-hand dans les deux modes d'affichage.
                    subject_hand = handedness
                    if mirror:
                        subject_hand = "Left" if handedness == "Right" else "Right"
                    detected_hands.append(
                        DetectedHand(handedness, subject_hand, points, label, hand_confidence)
                    )

                # Choisir la main d'épellation quand elle est montrée seule ; M permet
                # ensuite de la sélectionner à nouveau sans ambiguïté.
                if primary_subject_hand is None and len(detected_hands) == 1:
                    primary_subject_hand = detected_hands[0].subject_hand
                main_hand = next(
                    (hand for hand in detected_hands if hand.subject_hand == primary_subject_hand), None
                )
                secondary_hand = next(
                    (hand for hand in detected_hands if hand.subject_hand != primary_subject_hand), None
                ) if main_hand is not None else None
                if main_hand is not None:
                    raw_label = main_hand.label
                    confidence = main_hand.confidence
                    supported = supported_demo_class(raw_label)
                    predicted = raw_label if confidence >= threshold and supported else "?"
                secondary_count = None
                if secondary_hand is not None:
                    secondary_count = count_extended_fingers(secondary_hand.points)
                for hand in detected_hands:
                    color = (112, 232, 184) if hand is main_hand else (82, 178, 255)
                    draw_hand(frame, hand.points, color)

                if verifier.active:
                    verify_state = verifier.update(raw_label, confidence, now)
                    assert verify_state is not None
                    if verify_state.status == "matching":
                        match_elapsed = 0.0 if verifier.match_started_at is None else now - verifier.match_started_at
                        verification_message = (
                            f"Cible {verify_state.target} correcte: gardez la main "
                            f"{max(0.0, stable_seconds - match_elapsed):.1f}s "
                            f"(timer {verify_state.remaining:.1f}s)"
                        )
                    elif verify_state.status == "mismatch":
                        verification_message = (
                            f"Cible {verify_state.target}, detecte {verify_state.detected}: ajustez la main "
                            f"({verify_state.remaining:.1f}s)"
                        )
                    elif verify_state.status == "unsupported":
                        verification_message = f"J/Z demandent un mouvement; ajustez la main ({verify_state.remaining:.1f}s)"
                    elif verify_state.status == "timeout":
                        verification_message = f"Temps ecoule pour {verify_state.target}; V pour recommencer"
                        verification_feedback_until = now + 2.0
                    else:
                        verification_message = (
                            f"Cible {verify_state.target}: incertain, ajustez la main "
                            f"({verify_state.remaining:.1f}s)"
                        )
                    state = ControllerState(controller.text, f"verify_{verify_state.status}",
                                            verify_state.target, confidence)
                    if verify_state.committed:
                        controller.commit_verified(verify_state.target)
                        state = ControllerState(controller.text, "verified", verify_state.target,
                                                confidence, verify_state.target)
                        verification_message = f"Lettre {verify_state.target} validee et ajoutee"
                        verification_feedback_until = now + 2.0
                elif verify_pending:
                    controller.clear_candidate()
                    state = ControllerState(controller.text, "select_target", None, confidence)
                    verification_message = "Choisissez une cible A-I ou K-Y; timer de 10s apres selection"
                else:
                    supported_label = raw_label if raw_label and supported_demo_class(raw_label) else None
                    state = controller.update(supported_label, confidence if supported_label else 0.0,
                                              now, hand_present=raw_label is not None)
                    if state.candidate:
                        elapsed = controller.candidate_elapsed(now)
                    if now >= verification_feedback_until:
                        verification_message = "V: verifier une lettre cible A-I ou K-Y (10s)"

                if verify_pending:
                    verification_message = "Choisissez la cible A-I ou K-Y; timer de 10s apres selection"

                # Les suggestions viennent du dernier préfixe anglais ; l'autre main
                # confirme une option en gardant 1, 2 ou 3 doigts pendant 0,65 s.
                suggestions = suggester.suggestions(controller.text)
                available_options = 0 if verifier.active or verify_pending else len(suggestions)
                selected_option = gesture_selector.update(secondary_count, available_options, now)
                if gesture_selector.candidate is not None:
                    selector_message = (
                        f"{gesture_selector.candidate} doigt(s): gardez {gesture_selector.elapsed(now):.1f}/"
                        f"{gesture_selector.hold_seconds:.1f}s"
                    )
                elif suggestions:
                    selector_message = "Main libre: levez 1, 2 ou 3 doigts pour choisir"
                elif controller.text and not controller.text.endswith(" "):
                    selector_message = "Epellez encore pour obtenir des suggestions"
                else:
                    selector_message = "Suggestions apres au moins 2 lettres"
                if selected_option is not None:
                    controller.text, completed_word = suggester.accept(controller.text, selected_option)
                    state = ControllerState(controller.text, "word_selected", completed_word,
                                            confidence, completed_word)
                    suggestions = []
                    selector_message = f"Mot {completed_word} choisi; baissez les doigts pour continuer"

                if now < role_notice_until:
                    role_message = role_notice
                elif now < speech_notice_until:
                    role_message = speech_notice
                elif primary_subject_hand is None:
                    role_message = "Montrez seule la main qui epele; M pour la choisir"
                elif main_hand is None:
                    role_message = (
                        f"Main qui epele ({primary_subject_hand}) absente; montrez-la ou M pour choisir"
                    )
                elif secondary_hand is None:
                    role_message = f"Main qui epele: {primary_subject_hand}; autre main pour choisir; M seule"
                else:
                    role_message = f"Main: {primary_subject_hand}; autre: {secondary_count} doigt(s); M seule"

                # Mettre à jour l'interface avant de traiter les touches pour garder
                # chaque retour visuel synchronisé avec l'image courante.
                render_overlay(frame, predicted, confidence, state, threshold, stable_seconds,
                               elapsed, suggestions, selector_message, role_message,
                               verification_message)
                cv2.imshow("ASL | Clavier visuel", frame)
                key = cv2.waitKey(1) & 0xFF
                # Commandes clavier : sortie, vérification guidée, sélection de main,
                # espace, effacement ou remise à zéro du texte.
                if key in (27, ord("q"), ord("Q")):
                    break
                if verify_pending and ord("A") <= key <= ord("Z"):
                    target = chr(key)
                    try:
                        verifier.start(target, time.monotonic())
                        controller.clear_candidate()
                        verify_pending = False
                    except ValueError as exc:
                        verification_message = str(exc)
                        verification_feedback_until = time.monotonic() + 3.0
                        verify_pending = False
                elif verify_pending and key in (8, 127):
                    verify_pending = False
                    verification_message = "Verification annulee"
                    verification_feedback_until = time.monotonic() + 2.0
                elif key in (ord("v"), ord("V")):
                    if verifier.active:
                        verifier.cancel()
                        controller.clear_candidate()
                        verify_pending = False
                        verification_message = "Verification annulee"
                        verification_feedback_until = time.monotonic() + 2.0
                    else:
                        verify_pending = not verify_pending
                        verification_message = ("Verification annulee" if not verify_pending
                                                else "Choisissez la cible A-I ou K-Y au clavier")
                        verification_feedback_until = time.monotonic() + 2.0
                elif key in (ord("m"), ord("M")):
                    if len(detected_hands) == 1:
                        primary_subject_hand = detected_hands[0].subject_hand
                        controller.clear_candidate()
                        role_notice = f"Main qui epele choisie: {primary_subject_hand}"
                    else:
                        role_notice = "Montrez seule la main qui epele, puis appuyez sur M"
                    role_notice_until = time.monotonic() + 2.5
                elif key in (ord("t"), ord("T")):
                    ok, speech_notice = speech_assistant.speak(controller.text)
                    speech_notice_until = time.monotonic() + 3.0
                    if not ok:
                        print(speech_notice)
                elif key == ord(" "):
                    controller.add_space()
                elif key in (8, 127):
                    controller.backspace()
                elif key in (ord("c"), ord("C")):
                    controller.reset()
    finally:
        speech_assistant.close()
        camera.release()
        cv2.destroyAllWindows()
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Déclarer les options de la démo et les chemins par défaut du projet."""
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=str(project_root / "results" / "baseline" /
                                               "03_training_recovered" / "mlp_bundle.pt"),
                        help="MLP .pt bundle or scikit-learn .joblib classifier bundle")
    parser.add_argument("--landmarker", default=str(project_root / "assets" / "mediapipe" /
                                                     "hand_landmarker.task"),
                        help="MediaPipe HandLandmarker task file")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--threshold", type=float, default=0.80,
                        help="initial softmax rejection threshold; tune on webcam validation data")
    parser.add_argument("--stable-seconds", type=float, default=1.0,
                        help="seconds a confident letter must remain stable before commit")
    parser.add_argument("--rearm-seconds", type=float, default=0.35,
                        help="neutral time needed to repeat the same letter")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--writing-hand", choices=("Right", "Left", "auto"), default="Right",
                        help="hand used to spell: Right (default), Left, or auto-select the first isolated hand")
    parser.add_argument("--mirror", action="store_true", help="mirror the camera frame before detection")
    parser.add_argument("--image", help="run a one-frame inference check instead of opening a webcam")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Valider les options puis choisir le contrôle image ou la boucle webcam."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")
    if args.stable_seconds <= 0 or args.rearm_seconds < 0:
        parser.error("--stable-seconds must be positive and --rearm-seconds non-negative")
    try:
        device = select_device(torch, args.device)
        if not Path(args.landmarker).is_file():
            raise FileNotFoundError(f"MediaPipe task file not found: {args.landmarker}")
        if args.image:
            return analyze_image(args.image, args.model, args.landmarker, args.threshold, device)
        print(
            f"Device: {device} | writing hand: {args.writing_hand} | "
            f"threshold: {args.threshold:.2f} (initial) | stable: {args.stable_seconds:.1f}s"
        )
        return run_camera(
            args.camera, args.model, args.landmarker, args.threshold,
            args.stable_seconds, args.rearm_seconds, device, args.mirror,
            args.writing_hand,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
