import argparse
import os

from config import (
    DATASET_DIR,
    MAX_CLASSES,
    MAX_VIDEOS_PER_CLASS,
    SELECTED_CLASSES,
    VIDEOS_DIR,
)
from utils.dataset_utils import load_dataset


def parse_args():
    parser = argparse.ArgumentParser(
        description="Pre-extract MediaPipe Holistic landmarks from the video dataset"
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
        help="Optional subset of sign class names to extract",
    )
    parser.add_argument(
        "--max-classes",
        type=int,
        default=MAX_CLASSES,
        help="Optional limit on the number of sign classes to extract",
    )
    parser.add_argument(
        "--max-videos-per-class",
        type=int,
        default=MAX_VIDEOS_PER_CLASS,
        help="Optional limit on the number of videos extracted per class",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="Number of parallel worker processes",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ready_videos = load_dataset(
        videos_dir=args.videos_dir,
        dataset_dir=args.dataset_dir,
        selected_classes=args.classes,
        max_classes=args.max_classes,
        max_videos_per_class=args.max_videos_per_class,
        workers=args.workers,
        skip_extraction=False,
    )
    print(f"Extraction finished. Total ready videos: {len(ready_videos)}")
