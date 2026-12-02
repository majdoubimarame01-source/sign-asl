"""Heuristiques légères pour choisir un mot avec un à trois doigts."""

from __future__ import annotations

import numpy as np


FINGER_TIP_PIP_PAIRS = ((8, 6), (12, 10), (16, 14), (20, 18))


def count_extended_fingers(points: np.ndarray, ratio: float = 1.18) -> int:
    """Compter les doigts non-pouce étendus avec leurs distances au poignet.

    La règle compare la distance de la pointe et de l'articulation PIP au poignet.
    Elle fonctionne mieux paume vers la caméra et sert uniquement au choix tenu
    d'une suggestion ; elle ne reconnaît pas les lettres ASL.
    """
    points = np.asarray(points, dtype=np.float32)
    if points.shape != (21, 3) or not np.isfinite(points).all():
        raise ValueError("expected finite MediaPipe landmarks with shape (21, 3)")
    if ratio <= 1.0:
        raise ValueError("ratio must be greater than 1")

    wrist = points[0, :2]
    count = 0
    for tip_index, pip_index in FINGER_TIP_PIP_PAIRS:
        tip_distance = float(np.linalg.norm(points[tip_index, :2] - wrist))
        pip_distance = float(np.linalg.norm(points[pip_index, :2] - wrist))
        if tip_distance > pip_distance * ratio:
            count += 1
    return count


class FingerGestureSelector:
    """Valider une sélection une fois par maintien, puis attendre le relâchement."""

    def __init__(self, hold_seconds: float = 0.65) -> None:
        if hold_seconds <= 0:
            raise ValueError("hold_seconds must be positive")
        self.hold_seconds = hold_seconds
        self._candidate: int | None = None
        self._started_at: float | None = None
        self._armed = True

    @property
    def candidate(self) -> int | None:
        """Nombre de doigts actuellement maintenu comme candidat."""
        return self._candidate

    def elapsed(self, now: float) -> float:
        """Durée pendant laquelle le geste candidat est resté stable."""
        if self._started_at is None:
            return 0.0
        return max(0.0, now - self._started_at)

    def update(self, finger_count: int | None, option_count: int, now: float) -> int | None:
        """Renvoyer l'option choisie après maintien, ou rien si le geste n'est pas valide."""
        if option_count < 0:
            raise ValueError("option_count cannot be negative")
        if finger_count is None or finger_count == 0:
            self._candidate = None
            self._started_at = None
            self._armed = True
            return None
        if finger_count not in (1, 2, 3) or finger_count > option_count:
            self._candidate = None
            self._started_at = None
            return None
        if option_count == 0:
            self._candidate = None
            self._started_at = None
            return None
        if not self._armed:
            return None
        if finger_count != self._candidate:
            self._candidate = finger_count
            self._started_at = now
            return None
        if self.elapsed(now) >= self.hold_seconds:
            self._armed = False
            self._candidate = None
            self._started_at = None
            return finger_count
        return None
