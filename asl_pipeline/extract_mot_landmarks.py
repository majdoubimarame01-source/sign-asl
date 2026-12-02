"""Extraire les repères MediaPipe d'une vidéo par classe pour l'avatar 3D.

Chaque dossier de ``vf/combined/mot`` est une classe. Le script choisit une
vidéo, lit le corps (33 points) et les deux mains (21 points), puis écrit un
JSON que le prototype Three.js rejoue quand on saisit le mot.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
VIDEO_ROOT = PROJECT_ROOT / "vf" / "combined" / "mot"
OUTPUT_DIR = PROJECT_ROOT / "assets" / "three_upper_body" / "motions"
REFERENCE_FILE = PROJECT_ROOT / "assets" / "three_upper_body" / "dtw_reference_words.json"
HAND_MODEL = PROJECT_ROOT / "assets" / "mediapipe" / "hand_landmarker.task"
POSE_MODEL = PROJECT_ROOT / "assets" / "mediapipe" / "pose_landmarker_lite.task"

# Clips déjà utilisés comme référence quand le fichier est présent.
# airplane/01730.mp4 n'est pas dans ce dossier : 01729.mp4 le remplace.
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
    """Prendre le clip de référence s'il existe, sinon une vidéo du dossier."""
    preferred = PREFERRED_VIDEO_IDS.get(class_dir.name.casefold())
    if preferred:
        candidate = class_dir / f"{preferred}.mp4"
        if candidate.is_file():
            return candidate
    videos = sorted(class_dir.glob("*.mp4"))
    if not videos:
        raise FileNotFoundError(f"Aucune vidéo dans {class_dir}")
    return videos[len(videos) // 2]


def shrink(frame: np.ndarray, max_side: int = 640) -> np.ndarray:
    """Réduire les grandes images : les coordonnées MediaPipe restent normalisées."""
    height, width = frame.shape[:2]
    scale = max_side / max(height, width)
    if scale >= 1:
        return frame
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def flatten_landmarks(landmarks, count: int) -> list[float]:
    values: list[float] = []
    for landmark in list(landmarks)[:count]:
        values.extend((round(float(landmark.x), 5), round(float(landmark.y), 5), round(float(landmark.z), 5)))
    if len(values) < count * 3:
        values.extend([0.0] * (count * 3 - len(values)))
    return values


def assign_hands(result) -> dict[str, list[float]]:
    """Ranger chaque main à gauche ou à droite, y compris si les étiquettes se répètent."""
    hands = {"left_hand": [0.0] * 63, "right_hand": [0.0] * 63}
    detections = []
    for landmarks, handedness in zip(result.hand_landmarks or [], result.handedness or []):
        label = handedness[0].category_name.strip().lower() if handedness else ""
        flat = flatten_landmarks(landmarks, 21)
        detections.append([label, flat])

    if len(detections) == 2 and detections[0][0] == detections[1][0]:
        detections.sort(key=lambda item: item[1][0])
        # Convention MediaPipe miroir : le côté gauche de l'image est la main Right.
        detections[0][0] = "right"
        detections[1][0] = "left"

    for label, flat in detections:
        key = "left_hand" if label == "left" else "right_hand" if label == "right" else ""
        if key and hands[key] == [0.0] * 63:
            hands[key] = flat
    return hands


def extract_video(video_path: Path, hands, pose) -> dict[str, object]:
    """Lire toutes les images et conserver corps + deux mains."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Vidéo illisible : {video_path}")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 1:
        fps = 30.0

    frames = []
    detected_hands = 0
    frame_index = 0
    last_timestamp = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                break
            rgb = np.ascontiguousarray(cv2.cvtColor(shrink(frame), cv2.COLOR_BGR2RGB))
            timestamp = int(round(frame_index * 1000.0 / fps))
            if timestamp <= last_timestamp:
                timestamp = last_timestamp + 1
            last_timestamp = timestamp
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            pose_result = pose.detect_for_video(image, timestamp)
            hand_result = hands.detect_for_video(image, timestamp)
            pose_points = [0.0] * 99
            if pose_result.pose_landmarks:
                pose_points = flatten_landmarks(pose_result.pose_landmarks[0], 33)
            hand_points = assign_hands(hand_result)
            if any(abs(value) > 1e-6 for value in hand_points["left_hand"] + hand_points["right_hand"]):
                detected_hands += 1
            frames.append({"pose": pose_points, **hand_points})
            frame_index += 1
    finally:
        capture.release()

    if len(frames) < 2:
        raise RuntimeError(f"Pas assez d'images dans {video_path}")
    return {
        "fps": round(fps, 3),
        "duration_ms": int(round(len(frames) * 1000.0 / fps)),
        "frames_with_hands": detected_hands,
        "frames": frames,
    }


def open_landmarkers():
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


def update_reference_catalog(extracted: list[dict[str, str]]) -> None:
    """Pointer le catalogue de l'avatar vers les clips réellement extraits."""
    try:
        catalog = json.loads(REFERENCE_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        catalog = {"description": "Vidéos de référence rejouées par l'avatar 3D.", "references": []}

    by_word = {
        str(item.get("word", "")).casefold(): item
        for item in catalog.get("references", [])
        if item.get("word")
    }
    for item in extracted:
        by_word[item["word"].casefold()] = {"word": item["word"], "video_id": item["video_id"]}
    catalog["description"] = (
        "Une vidéo par classe de vf/combined/mot. L'avatar rejoue les repères MediaPipe extraits."
    )
    catalog["references"] = [by_word[key] for key in sorted(by_word)]
    REFERENCE_FILE.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    if not VIDEO_ROOT.is_dir():
        raise SystemExit(f"Dossier des classes introuvable : {VIDEO_ROOT}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    class_dirs = sorted(path for path in VIDEO_ROOT.iterdir() if path.is_dir())
    extracted = []
    for class_dir in class_dirs:
        hands, pose = open_landmarkers()
        try:
            video = choose_video(class_dir)
            print(f"{class_dir.name}: {video.name}", flush=True)
            motion = extract_video(video, hands, pose)
            payload = {
                "word": class_dir.name,
                "video_id": video.stem,
                "source": video.relative_to(PROJECT_ROOT).as_posix(),
                "fps": motion["fps"],
                "duration_ms": motion["duration_ms"],
                "frames_with_hands": motion["frames_with_hands"],
                "frames": motion["frames"],
            }
            destination = OUTPUT_DIR / f"{class_dir.name.casefold()}.json"
            destination.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            print(
                f"  {len(payload['frames'])} images, {payload['frames_with_hands']} avec mains, "
                f"{payload['duration_ms']} ms",
                flush=True,
            )
            extracted.append({"word": class_dir.name, "video_id": video.stem})
        finally:
            hands.close()
            pose.close()

    update_reference_catalog(extracted)
    print(f"{len(extracted)} classes écrites dans {OUTPUT_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
