import argparse
import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import cv2
import mediapipe

from config import (
    DATASET_DIR,
    MAX_CLASSES,
    MAX_VIDEOS_PER_CLASS,
    SELECTED_CLASSES,
    VIDEOS_DIR,
)
from sign_recorder import SignRecorder
from utils.dataset_utils import load_dataset, load_reference_signs
from utils.mediapipe_utils import mediapipe_detection
from webcam_manager import WebcamManager

PROJECT_ROOT = Path(__file__).resolve().parents[1]
AVATAR_REFERENCE_FILE = PROJECT_ROOT / "assets" / "three_upper_body" / "dtw_reference_words.json"


def load_avatar_references() -> dict[str, str]:
    """Lire le petit vocabulaire de référence partagé avec l’avatar Three.js."""
    payload = json.loads(AVATAR_REFERENCE_FILE.read_text(encoding="utf-8"))
    return {
        str(item["word"]): str(item["video_id"])
        for item in payload["references"]
    }


def publish_avatar_word(url: str, word: str, allowed_words: set[str]) -> bool:
    """Envoyer un mot reconnu à l’interface 3D locale, si le serveur répond."""
    normalized = word.casefold()
    if normalized not in allowed_words:
        return False

    body = json.dumps({"word": normalized}).encode("utf-8")
    request = Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=0.5) as response:
            return response.status == 201
    except (OSError, URLError, TimeoutError) as error:
        print(f"[WARN] Avatar 3D indisponible ({error}). Lance son serveur sur le port indiqué.")
        return False


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sign Language Recognition using MediaPipe and DTW"
    )
    parser.add_argument(
        "--videos-dir",
        default=VIDEOS_DIR,
        help="Path to root dataset folder containing <sign_name>/<video>.mp4",
    )
    parser.add_argument(
        "--dataset-dir",
        default=DATASET_DIR,
        help="Directory where extracted landmark pickles are stored",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=SELECTED_CLASSES,
        help="Optional subset of sign class names to load (e.g. --classes about apple)",
    )
    parser.add_argument(
        "--max-classes",
        type=int,
        default=MAX_CLASSES,
        help="Optional limit on the number of sign classes to load",
    )
    parser.add_argument(
        "--max-videos-per-class",
        type=int,
        default=MAX_VIDEOS_PER_CLASS,
        help="Optional limit on the number of videos loaded per class",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel worker processes for landmark extraction",
    )
    parser.add_argument(
        "--skip-extraction",
        action="store_true",
        help="Skip extracting new videos and load only already-extracted landmarks",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=50,
        help="Number of frames recorded per sign in webcam mode",
    )
    parser.add_argument(
        "--video",
        default=None,
        help="Optional path to a video file to classify instead of using the webcam",
    )
    parser.add_argument(
        "--avatar-url",
        default=None,
        help="Optional local avatar endpoint; enables the 14 configured DTW references",
    )
    return parser.parse_args()


def predict_from_video(
    video_path: str,
    sign_recorder: SignRecorder,
    avatar_url: str | None = None,
    avatar_words: set[str] | None = None,
):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Unable to open video file: {video_path}")

    sign_recorder.record()
    sign_recorder.recorded_results = []

    with mediapipe.solutions.holistic.Holistic(
        min_detection_confidence=0.5, min_tracking_confidence=0.5
    ) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            _, results = mediapipe_detection(frame, holistic)
            sign_recorder.recorded_results.append(results)
    cap.release()

    if not sign_recorder.recorded_results:
        print(f"No frames read from video: {video_path}")
        return

    sign_recorder.compute_distances()
    predicted = sign_recorder._get_sign_predicted()
    print(f"\nPredicted sign for '{video_path}': {predicted}")
    print("\nTop 10 closest matches:")
    print(sign_recorder.reference_signs[["name", "distance"]].head(10))
    if avatar_url and avatar_words:
        publish_avatar_word(avatar_url, str(predicted), avatar_words)


def run_webcam(
    sign_recorder: SignRecorder,
    avatar_url: str | None = None,
    avatar_words: set[str] | None = None,
):
    webcam_manager = WebcamManager()
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    with mediapipe.solutions.holistic.Holistic(
        min_detection_confidence=0.5, min_tracking_confidence=0.5
    ) as holistic:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            _, results = mediapipe_detection(frame, holistic)
            was_recording = sign_recorder.is_recording
            sign_detected, is_recording = sign_recorder.process_results(results)
            if (
                avatar_url
                and avatar_words
                and was_recording
                and not is_recording
                and sign_detected.casefold() in avatar_words
            ):
                publish_avatar_word(avatar_url, sign_detected, avatar_words)
            webcam_manager.update(frame, results, sign_detected, is_recording)

            pressed_key = cv2.waitKey(1) & 0xFF
            if pressed_key == ord("r"):
                sign_recorder.record()
            elif pressed_key == ord("q"):
                break

        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    args = parse_args()

    avatar_references = load_avatar_references() if args.avatar_url else {}
    selected_classes = list(avatar_references) if avatar_references else args.classes
    skip_extraction = args.skip_extraction or bool(args.avatar_url)
    max_videos_per_class = None if args.avatar_url else args.max_videos_per_class

    videos = load_dataset(
        videos_dir=args.videos_dir,
        dataset_dir=args.dataset_dir,
        selected_classes=selected_classes,
        max_classes=args.max_classes,
        max_videos_per_class=max_videos_per_class,
        workers=args.workers,
        skip_extraction=skip_extraction,
    )

    avatar_words = {word.casefold() for word in avatar_references}
    if avatar_references:
        available = {
            (str(item[0]).casefold(), str(item[1])): item
            for item in videos
        }
        missing = [
            f"{word}/{video_id}"
            for word, video_id in avatar_references.items()
            if (word.casefold(), video_id) not in available
        ]
        if missing:
            raise RuntimeError(
                "Références DTW manquantes pour le pont avatar: " + ", ".join(missing)
            )
        videos = [
            available[(word.casefold(), video_id)]
            for word, video_id in avatar_references.items()
        ]
        print(f"Pont avatar actif : {len(videos)} références exactes, {len(avatar_words)} mots.")

    reference_signs = load_reference_signs(videos, dataset_dir=args.dataset_dir)
    if reference_signs.empty:
        raise RuntimeError(
            "No reference signs could be loaded. "
            "Check your --videos-dir / --classes / --skip-extraction settings."
        )

    sign_recorder = SignRecorder(reference_signs, seq_len=args.seq_len)

    if args.video:
        predict_from_video(args.video, sign_recorder, args.avatar_url, avatar_words)
    else:
        run_webcam(sign_recorder, args.avatar_url, avatar_words)
