import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent

# Path to your local dataset directory containing one folder per sign class:
# e.g. C:\Users\majdo\Documents\dataset\SL\<sign_name>\<video_id>.mp4
VIDEOS_DIR = os.environ.get("SL_VIDEOS_DIR", r"C:\Users\majdo\Documents\dataset\SL")

# Directory where extracted MediaPipe landmarks (.pickle) will be stored
DATASET_DIR = os.environ.get(
    "SL_DATASET_DIR", str(PROJECT_DIR / "data" / "dataset")
)

# Optional filtering for large datasets (like WLASL2000 with 2000 classes / 12,505 videos).
# Set SELECTED_CLASSES to a list of class names (e.g. ["hello", "thanks", "yes"])
# or None to load all classes (or up to MAX_CLASSES).
SELECTED_CLASSES = None
MAX_CLASSES = None
MAX_VIDEOS_PER_CLASS = None
MAX_FRAMES_PER_VIDEO = int(os.environ.get("SL_MAX_FRAMES_PER_VIDEO", "20"))
