import os
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm

from config import (
    DATASET_DIR,
    MAX_CLASSES,
    MAX_VIDEOS_PER_CLASS,
    SELECTED_CLASSES,
    VIDEOS_DIR,
)
from models.sign_model import SignModel
from utils.landmark_utils import load_array, save_landmarks_from_video

VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")


def _is_extracted(sign_name: str, video_id: str, dataset_dir: str) -> bool:
    base_dir = os.path.join(dataset_dir, sign_name, video_id)
    required_files = (
        f"pose_{video_id}.pickle",
        f"lh_{video_id}.pickle",
        f"rh_{video_id}.pickle",
    )
    return all(os.path.exists(os.path.join(base_dir, fname)) for fname in required_files)


def _extract_worker(task):
    sign_name, video_id, video_path, dataset_dir = task
    return save_landmarks_from_video(
        video_path, sign_name=sign_name, video_id=video_id, dataset_dir=dataset_dir
    )


def discover_videos(
    videos_dir: str = VIDEOS_DIR,
    selected_classes=SELECTED_CLASSES,
    max_classes=MAX_CLASSES,
    max_videos_per_class=MAX_VIDEOS_PER_CLASS,
):
    """Discover videos organized as <videos_dir>/<sign_name>/<video_id>.mp4."""
    if not os.path.isdir(videos_dir):
        raise FileNotFoundError(
            f"Videos directory not found: {videos_dir}. "
            "Check SL_VIDEOS_DIR, config.py, or --videos-dir."
        )

    class_dirs = sorted(
        entry.name
        for entry in os.scandir(videos_dir)
        if entry.is_dir()
    )

    if selected_classes:
        selected_set = {c.strip() for c in selected_classes if c.strip()}
        selected_lower = {c.lower(): c for c in selected_set}
        filtered_dirs = []
        for cls in class_dirs:
            if cls in selected_set or cls.lower() in selected_lower:
                filtered_dirs.append(cls)
        missing_classes = selected_set - set(filtered_dirs)
        if missing_classes:
            # Check case-insensitive matches before warning
            found_lower = {c.lower() for c in filtered_dirs}
            truly_missing = [c for c in missing_classes if c.lower() not in found_lower]
            if truly_missing:
                print(f"[WARN] Requested classes not found in {videos_dir}: {sorted(truly_missing)}")
        class_dirs = filtered_dirs

    if max_classes is not None:
        class_dirs = class_dirs[:max_classes]

    videos = []
    for sign_name in class_dirs:
        sign_path = os.path.join(videos_dir, sign_name)
        video_files = sorted(
            entry.name
            for entry in os.scandir(sign_path)
            if entry.is_file() and entry.name.lower().endswith(VIDEO_EXTENSIONS)
        )
        if max_videos_per_class is not None:
            video_files = video_files[:max_videos_per_class]

        for file_name in video_files:
            video_id = os.path.splitext(file_name)[0]
            video_path = os.path.join(sign_path, file_name)
            videos.append((sign_name, video_id, video_path))

    return videos


def discover_extracted_videos(
    dataset_dir: str = DATASET_DIR,
    selected_classes=SELECTED_CLASSES,
    max_classes=MAX_CLASSES,
    max_videos_per_class=MAX_VIDEOS_PER_CLASS,
):
    """Discover already-extracted landmark folders under <dataset_dir>/<sign_name>/<video_id>/."""
    if not os.path.isdir(dataset_dir):
        return []

    class_dirs = sorted(
        entry.name for entry in os.scandir(dataset_dir) if entry.is_dir()
    )
    if selected_classes:
        selected_lower = {c.strip().lower() for c in selected_classes if c.strip()}
        class_dirs = [c for c in class_dirs if c.lower() in selected_lower]
    if max_classes is not None:
        class_dirs = class_dirs[:max_classes]

    videos = []
    for sign_name in class_dirs:
        sign_path = os.path.join(dataset_dir, sign_name)
        video_dirs = sorted(
            entry.name for entry in os.scandir(sign_path) if entry.is_dir()
        )
        if max_videos_per_class is not None:
            video_dirs = video_dirs[:max_videos_per_class]
        for video_id in video_dirs:
            if _is_extracted(sign_name, video_id, dataset_dir):
                videos.append((sign_name, video_id, ""))
    return videos


def load_dataset(
    videos_dir: str = VIDEOS_DIR,
    dataset_dir: str = DATASET_DIR,
    selected_classes=SELECTED_CLASSES,
    max_classes=MAX_CLASSES,
    max_videos_per_class=MAX_VIDEOS_PER_CLASS,
    workers: int = 1,
    skip_extraction: bool = False,
):
    """Discover videos, extract missing landmarks, and return ready-to-load entries."""
    os.makedirs(dataset_dir, exist_ok=True)

    if skip_extraction and not os.path.isdir(videos_dir):
        return discover_extracted_videos(
            dataset_dir=dataset_dir,
            selected_classes=selected_classes,
            max_classes=max_classes,
            max_videos_per_class=max_videos_per_class,
        )

    videos = discover_videos(
        videos_dir=videos_dir,
        selected_classes=selected_classes,
        max_classes=max_classes,
        max_videos_per_class=max_videos_per_class,
    )

    if not skip_extraction:
        videos_not_in_dataset = [
            (sign_name, video_id, video_path)
            for sign_name, video_id, video_path in videos
            if not _is_extracted(sign_name, video_id, dataset_dir)
        ]
        n = len(videos_not_in_dataset)
        if n > 0:
            print(f"\nExtracting landmarks from new videos: {n} videos detected\n")
            if workers and workers > 1:
                tasks = [
                    (sign_name, video_id, video_path, dataset_dir)
                    for sign_name, video_id, video_path in videos_not_in_dataset
                ]
                with ProcessPoolExecutor(max_workers=workers) as executor:
                    futures = [executor.submit(_extract_worker, task) for task in tasks]
                    for future in tqdm(as_completed(futures), total=len(futures)):
                        future.result()
            else:
                for sign_name, video_id, video_path in tqdm(videos_not_in_dataset):
                    save_landmarks_from_video(
                        video_path,
                        sign_name=sign_name,
                        video_id=video_id,
                        dataset_dir=dataset_dir,
                    )

    ready_videos = [
        (sign_name, video_id, video_path)
        for sign_name, video_id, video_path in videos
        if _is_extracted(sign_name, video_id, dataset_dir)
    ]
    return ready_videos


def load_reference_signs(videos, dataset_dir: str = DATASET_DIR):
    """Load extracted hand landmarks into a DataFrame of reference SignModel objects."""
    reference_signs = {"name": [], "sign_model": [], "distance": []}
    skipped = 0

    for item in tqdm(videos, desc="Loading reference signs"):
        if isinstance(item, tuple):
            sign_name, video_id = item[0], item[1]
        else:
            # Backward compatibility for "<sign>-<id>" strings
            video_id = item
            sign_name = item.split("-")[0]

        path = os.path.join(dataset_dir, sign_name, video_id)
        lh_path = os.path.join(path, f"lh_{video_id}.pickle")
        rh_path = os.path.join(path, f"rh_{video_id}.pickle")

        if not (os.path.exists(lh_path) and os.path.exists(rh_path)):
            skipped += 1
            continue

        left_hand_list = load_array(lh_path)
        right_hand_list = load_array(rh_path)
        if len(left_hand_list) == 0 and len(right_hand_list) == 0:
            skipped += 1
            continue

        sign_model = SignModel(left_hand_list, right_hand_list)
        if not sign_model.has_left_hand and not sign_model.has_right_hand:
            skipped += 1
            continue

        reference_signs["name"].append(sign_name)
        reference_signs["sign_model"].append(sign_model)
        reference_signs["distance"].append(0.0)

    reference_signs = pd.DataFrame(reference_signs, dtype=object)
    n_signs = len(reference_signs)
    n_classes = reference_signs["name"].nunique() if n_signs > 0 else 0
    print(f"Loaded {n_signs} reference videos across {n_classes} sign classes.")
    if skipped > 0:
        print(f"Skipped {skipped} videos with missing/empty hand landmarks.")
    if 0 < n_classes <= 30:
        print(
            f'Dictionary count:\n{reference_signs[["name", "sign_model"]].groupby(["name"]).count()}'
        )
    return reference_signs
