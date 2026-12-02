"""Extraire un mouvement MediaPipe de référence par classe pour l'avatar 3D.

Le script lit une vidéo de chaque sous-dossier de ``mot/``, extrait la pose du
haut du corps et les 21 points de chaque main, puis crée le catalogue utilisé
par la page Three.js. Les vidéos et les modèles restent dans le dossier
``combined`` pour rendre l'extraction reproductible.
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
VIDEO_ROOT = ROOT / "mot"
OUTPUT_DIR = ROOT / "assets" / "three_upper_body" / "motions"
REFERENCE_FILE = ROOT / "assets" / "three_upper_body" / "dtw_reference_words.json"
MANIFEST_FILE = ROOT / "assets" / "three_upper_body" / "motion_manifest.csv"
HAND_MODEL = ROOT / "assets" / "mediapipe" / "hand_landmarker.task"
POSE_MODEL = ROOT / "assets" / "mediapipe" / "pose_landmarker_lite.task"

# Clips de référence choisis parmi les vidéos conservées dans mot/.
PREFERRED_VIDEO_IDS = {
    "airplane": "01729",
    "car": "09237",
    "different": "16192",
    "father": "21204",
    "go": "24943",
    "i": "28791",
    "music": "37364",
    "play": "43168",
    "read": "46267",
    "sit": "51916",
    "student": "55337",
    "teach": "57059",
    "understand": "60547",
}


def choose_video(class_dir: Path) -> Path:
    """Utiliser le clip de référence défini, sinon le clip central trié."""
    preferred = PREFERRED_VIDEO_IDS.get(class_dir.name.casefold())
    if preferred:
        candidate = class_dir / f"{preferred}.mp4"
        if candidate.is_file():
            return candidate

    videos = sorted(
        path for path in class_dir.iterdir()
        if path.is_file() and path.suffix.casefold() in {".mp4", ".avi", ".mov", ".mkv"}
    )
    if not videos:
        raise FileNotFoundError(f"Aucune vidéo dans {class_dir}")
    return videos[len(videos) // 2]


def shrink(frame: np.ndarray, max_side: int = 640) -> np.ndarray:
    """Réduire l'image pour MediaPipe sans changer les coordonnées normalisées."""
    height, width = frame.shape[:2]
    scale = max_side / max(height, width)
    if scale >= 1:
        return frame
    return cv2.resize(
        frame,
        (max(1, int(width * scale)), max(1, int(height * scale))),
        interpolation=cv2.INTER_AREA,
    )


def flatten_landmarks(landmarks: Any, count: int) -> list[float]:
    """Aplatir x, y, z en remplissant d'éventuelles coordonnées absentes."""
    values: list[float] = []
    for landmark in list(landmarks or [])[:count]:
        values.extend((round(float(landmark.x), 5), round(float(landmark.y), 5), round(float(landmark.z), 5)))
    values.extend([0.0] * max(0, count * 3 - len(values)))
    return values


def assign_hands(result: Any) -> dict[str, list[float]]:
    """Séparer les mains gauche/droite selon l'étiquette MediaPipe."""
    hands = {"left_hand": [0.0] * 63, "right_hand": [0.0] * 63}
    detections: list[tuple[str, list[float]]] = []
    for landmarks, handedness in zip(result.hand_landmarks or [], result.handedness or []):
        label = handedness[0].category_name.strip().lower() if handedness else ""
        detections.append((label, flatten_landmarks(landmarks, 21)))

    # Sur certains clips, les deux détections portent la même étiquette. La
    # position horizontale permet alors d'attribuer un côté de façon stable.
    if len(detections) == 2 and detections[0][0] == detections[1][0]:
        detections.sort(key=lambda item: item[1][0])
        detections[0] = ("right", detections[0][1])
        detections[1] = ("left", detections[1][1])

    for label, values in detections:
        key = "left_hand" if label == "left" else "right_hand" if label == "right" else None
        if key and not any(hands[key]):
            hands[key] = values
    return hands


def open_landmarkers():
    """Créer MediaPipe Tasks en mode vidéo pour conserver le suivi temporel."""
    hand_options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.35,
        min_hand_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    pose_options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(POSE_MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.35,
        min_pose_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    return (
        mp.tasks.vision.HandLandmarker.create_from_options(hand_options),
        mp.tasks.vision.PoseLandmarker.create_from_options(pose_options),
    )


def extract_video(video_path: Path, hand_detector: Any, pose_detector: Any) -> dict[str, Any]:
    """Extraire pose et mains pour chaque frame décodée de la vidéo."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Vidéo illisible : {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 1:
        fps = 30.0

    frames: list[dict[str, list[float]]] = []
    frames_with_hands = 0
    frames_with_pose = 0
    frame_index = 0
    last_timestamp = -1
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break

            rgb = np.ascontiguousarray(cv2.cvtColor(shrink(frame), cv2.COLOR_BGR2RGB))
            timestamp = max(last_timestamp + 1, int(round(frame_index * 1000.0 / fps)))
            last_timestamp = timestamp
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            pose_result = pose_detector.detect_for_video(image, timestamp)
            hand_result = hand_detector.detect_for_video(image, timestamp)

            pose_points = [0.0] * 99
            if pose_result.pose_landmarks:
                pose_points = flatten_landmarks(pose_result.pose_landmarks[0], 33)
                frames_with_pose += 1
            hand_points = assign_hands(hand_result)
            if any(hand_points["left_hand"]) or any(hand_points["right_hand"]):
                frames_with_hands += 1
            frames.append({"pose": pose_points, **hand_points})
            frame_index += 1
    finally:
        capture.release()

    if len(frames) < 2:
        raise RuntimeError(f"La vidéo contient moins de deux frames décodables : {video_path}")

    return {
        "fps": round(fps, 3),
        "duration_ms": int(round(len(frames) * 1000.0 / fps)),
        "frames_with_hands": frames_with_hands,
        "frames_with_pose": frames_with_pose,
        "frames": frames,
    }


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Écrire d'abord un fichier temporaire, puis remplacer le JSON final."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    """Extraire un clip par classe et écrire le catalogue et l'inventaire."""
    if not VIDEO_ROOT.is_dir():
        raise SystemExit(f"Dossier des classes introuvable : {VIDEO_ROOT}")
    if not HAND_MODEL.is_file() or not POSE_MODEL.is_file():
        raise SystemExit(
            "Modèles MediaPipe manquants dans assets/mediapipe : "
            "hand_landmarker.task et pose_landmarker_lite.task sont requis."
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    class_dirs = sorted(path for path in VIDEO_ROOT.iterdir() if path.is_dir())
    if not class_dirs:
        raise SystemExit(f"Aucune classe trouvée dans {VIDEO_ROOT}")

    extracted: list[dict[str, Any]] = []
    for class_dir in class_dirs:
        video = choose_video(class_dir)
        hand_detector, pose_detector = open_landmarkers()
        try:
            print(f"{class_dir.name}: {video.relative_to(ROOT).as_posix()}", flush=True)
            motion = extract_video(video, hand_detector, pose_detector)
        finally:
            hand_detector.close()
            pose_detector.close()

        word = class_dir.name.casefold()
        payload = {
            "word": word,
            "video_id": video.stem,
            "source": video.relative_to(ROOT).as_posix(),
            "fps": motion["fps"],
            "duration_ms": motion["duration_ms"],
            "frames_with_hands": motion["frames_with_hands"],
            "frames_with_pose": motion["frames_with_pose"],
            "frames": motion["frames"],
        }
        write_json_atomic(OUTPUT_DIR / f"{word}.json", payload)
        extracted.append(payload)
        print(
            f"  {len(payload['frames'])} frames · "
            f"mains {payload['frames_with_hands']} · pose {payload['frames_with_pose']}",
            flush=True,
        )

    references = {
        "description": (
            "Un clip de vf/combined/mot par classe. L'avatar rejoue par retargeting "
            "les landmarks de pose et des mains extraits par MediaPipe."
        ),
        "references": [
            {"word": item["word"], "video_id": item["video_id"]}
            for item in extracted
        ],
    }
    write_json_atomic(REFERENCE_FILE, references)

    with MANIFEST_FILE.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "word", "video_id", "source", "video_exists", "fps", "duration_ms",
                "frames", "frames_with_pose", "frames_with_hands",
            ),
        )
        writer.writeheader()
        for item in extracted:
            writer.writerow({
                "word": item["word"],
                "video_id": item["video_id"],
                "source": item["source"],
                "video_exists": (ROOT / item["source"]).is_file(),
                "fps": item["fps"],
                "duration_ms": item["duration_ms"],
                "frames": len(item["frames"]),
                "frames_with_pose": item["frames_with_pose"],
                "frames_with_hands": item["frames_with_hands"],
            })

    print(f"\n{len(extracted)} classes extraites.", flush=True)
    print(f"Catalogue : {REFERENCE_FILE}", flush=True)
    print(f"Inventaire : {MANIFEST_FILE}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
