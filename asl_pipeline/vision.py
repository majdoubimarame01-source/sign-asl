"""Image I/O helpers that work with non-ASCII Windows paths."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def read_image(path: str | Path):
    """Read an image from disk, returning ``None`` if it is missing or unreadable."""
    try:
        encoded = np.fromfile(str(path), dtype=np.uint8)
        if encoded.size == 0:
            return None
        return cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    except Exception:  # noqa: BLE001 - image decoders raise backend-specific exceptions
        return None


def write_jpeg(path: str | Path, image) -> bool:
    """Write a JPEG through NumPy's file API so Unicode paths work on Windows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        success, encoded = cv2.imencode(".jpg", image)
        if not success:
            return False
        encoded.tofile(str(path))
    except Exception:  # noqa: BLE001 - preview output must not invalidate landmark extraction
        return False
    return True
