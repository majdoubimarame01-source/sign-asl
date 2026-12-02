"""Extrait les vidéos nettoyées, valide les références DTW puis construit le modèle.

Le reconnaisseur dynamique de ce projet est un modèle à références DTW, pas un
réseau de neurones à poids entraînables. L'« entraînement » consiste à extraire
les landmarks avec le même MediaPipe que la webcam et à constituer la banque de
séquences utilisée en inférence.
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import random
import shutil
import tempfile
import time
from contextlib import ExitStack
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from asl_pipeline.webcam import make_landmarker
from dynamic_words import DynamicWordRecognizer


ROOT = Path(__file__).resolve().parent
DEFAULT_VIDEO_ROOT = ROOT / "mot"
DEFAULT_OUTPUT = ROOT / "data" / "word_references_clean"
DEFAULT_LANDMARKER = ROOT / "assets" / "mediapipe" / "hand_landmarker.task"
DEFAULT_POSE_LANDMARKER = ROOT / "assets" / "mediapipe" / "pose_landmarker_lite.task"
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}


def _save_landmarks(path: Path, frames: list[np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        pickle.dump([frame.astype(np.float32).reshape(63).tolist() for frame in frames], stream)


def _save_pose(path: Path, frames: list[np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        pickle.dump([frame.astype(np.float32).reshape(132).tolist() for frame in frames], stream)


def _make_pose_landmarker(model_path: Path):
    options = mp.tasks.vision.PoseLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.35,
        min_pose_presence_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    return mp.tasks.vision.PoseLandmarker.create_from_options(options)


def extract_one_video(video: Path, class_name: str, output: Path,
                      landmarker_path: Path, max_frames: int,
                      pose_landmarker_path: Path | None = None) -> dict:
    """Échantillonne une vidéo, détecte les mains et écrit les deux séquences."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        cap.release()
        return {"class": class_name, "video_id": video.stem, "source": str(video),
                "status": "unreadable", "total_frames": 0, "sampled_frames": 0,
                "detected_frames": 0, "pose_detected_frames": 0,
                "pose_detection_rate": 0.0, "detection_rate": 0.0, "fps": 0.0}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if total_frames < 1 or fps <= 0:
        cap.release()
        return {"class": class_name, "video_id": video.stem, "source": str(video),
                "status": "invalid_metadata", "total_frames": total_frames,
                "sampled_frames": 0, "detected_frames": 0, "pose_detected_frames": 0,
                "pose_detection_rate": 0.0, "detection_rate": 0.0,
                "fps": fps, "width": width, "height": height}

    selected = set(np.linspace(0, total_frames - 1,
                               num=min(total_frames, max_frames), dtype=np.int64).tolist())
    left_frames: list[np.ndarray] = []
    right_frames: list[np.ndarray] = []
    pose_frames: list[np.ndarray] = []
    detected_frames = 0
    pose_detected_frames = 0
    frame_index = 0
    last_timestamp_ms = -1
    try:
        with ExitStack() as stack:
            landmarker = stack.enter_context(make_landmarker(landmarker_path, num_hands=2))
            pose_landmarker = (
                stack.enter_context(_make_pose_landmarker(pose_landmarker_path))
                if pose_landmarker_path is not None else None
            )
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if frame_index in selected:
                    rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    timestamp_ms = max(last_timestamp_ms + 1,
                                       int(frame_index * 1000.0 / fps))
                    last_timestamp_ms = timestamp_ms
                    result = landmarker.detect_for_video(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms
                    )
                    pose = np.zeros((33, 4), dtype=np.float32)
                    if pose_landmarker is not None:
                        pose_result = pose_landmarker.detect_for_video(
                            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms
                        )
                        if pose_result.pose_landmarks:
                            pose = np.asarray([
                                [point.x, point.y, point.z,
                                 float(getattr(point, "visibility", 1.0))]
                                for point in pose_result.pose_landmarks[0]
                            ], dtype=np.float32).reshape(33, 4)
                            if min(pose[11, 3], pose[12, 3]) >= 0.35:
                                pose_detected_frames += 1
                    left = np.zeros(63, dtype=np.float32)
                    right = np.zeros(63, dtype=np.float32)
                    for landmarks, handedness_result in zip(result.hand_landmarks,
                                                             result.handedness):
                        points = np.asarray([[point.x, point.y, point.z]
                                             for point in landmarks], dtype=np.float32).reshape(63)
                        side = handedness_result[0].category_name
                        if side == "Left":
                            left = points
                        else:
                            right = points
                    if np.any(np.abs(left) > 1e-8) or np.any(np.abs(right) > 1e-8):
                        detected_frames += 1
                    left_frames.append(left)
                    right_frames.append(right)
                    if pose_landmarker is not None:
                        pose_frames.append(pose.reshape(132))
                frame_index += 1
    except Exception as exc:
        cap.release()
        return {"class": class_name, "video_id": video.stem, "source": str(video),
                "status": f"extraction_error: {type(exc).__name__}: {exc}",
                "total_frames": total_frames, "sampled_frames": len(left_frames),
                "detected_frames": detected_frames,
                "pose_detected_frames": pose_detected_frames,
                "pose_detection_rate": pose_detected_frames / max(1, len(pose_frames)),
                "detection_rate": detected_frames / max(1, len(left_frames)),
                "fps": fps, "width": width, "height": height}
    finally:
        cap.release()

    status = "ok" if detected_frames >= 3 else "too_few_hand_frames"
    if pose_landmarker_path is not None and pose_detected_frames < 3:
        status = "too_few_pose_frames"
    if status == "ok":
        clip_dir = output / class_name / video.stem
        _save_landmarks(clip_dir / f"lh_{video.stem}.pickle", left_frames)
        _save_landmarks(clip_dir / f"rh_{video.stem}.pickle", right_frames)
        if pose_landmarker_path is not None:
            _save_pose(clip_dir / f"pose_{video.stem}.pickle", pose_frames)
    return {
        "class": class_name,
        "video_id": video.stem,
        "source": str(video),
        "status": status,
        "total_frames": total_frames,
        "sampled_frames": len(left_frames),
        "detected_frames": detected_frames,
        "pose_detected_frames": pose_detected_frames,
        "pose_detection_rate": pose_detected_frames / max(1, len(pose_frames)),
        "detection_rate": detected_frames / max(1, len(left_frames)),
        "fps": fps,
        "width": width,
        "height": height,
    }


def _copy_reference(video_root: Path, destination_root: Path,
                    class_name: str, video_id: str) -> None:
    source = video_root / class_name / video_id
    destination = destination_root / class_name / video_id
    destination.mkdir(parents=True, exist_ok=True)
    for side in ("lh", "rh"):
        file_name = f"{side}_{video_id}.pickle"
        shutil.copy2(source / file_name, destination / file_name)
    pose_file = source / f"pose_{video_id}.pickle"
    if pose_file.is_file():
        shutil.copy2(pose_file, destination / pose_file.name)


def _evaluate_holdout(output: Path, valid_records: list[dict], seed: int,
                      max_distance: float, min_margin: float,
                      body_weights: list[float]) -> tuple[list[dict], dict]:
    """Séparation déterministe par clip, stratifiée par classe, sans fuite de vidéo."""
    grouped: dict[str, list[str]] = {}
    for row in valid_records:
        grouped.setdefault(row["class"], []).append(row["video_id"])
    rng = random.Random(seed)
    train_ids: dict[str, set[str]] = {}
    test_ids: list[tuple[str, str]] = []
    for label, ids in sorted(grouped.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        n_test = max(1, round(len(ids) * 0.25)) if len(ids) >= 3 else 0
        if n_test:
            test_ids.extend((label, video_id) for video_id in ids[:n_test])
        train_ids[label] = set(ids[n_test:])

    predictions: list[dict] = []
    if not test_ids:
        return predictions, {"note": "Pas assez de vidéos pour un holdout indépendant."}

    with tempfile.TemporaryDirectory(prefix="asl_clean_dtw_split_") as temp_name:
        training_root = Path(temp_name) / "references"
        for label, ids in train_ids.items():
            for video_id in ids:
                _copy_reference(output, training_root, label, video_id)
        recognizer = DynamicWordRecognizer(training_root)
        loaded: list[tuple[str, str, list, list, list | None]] = []
        for label, video_id in test_ids:
            clip_dir = output / label / video_id
            with (clip_dir / f"lh_{video_id}.pickle").open("rb") as stream:
                left = pickle.load(stream)
            with (clip_dir / f"rh_{video_id}.pickle").open("rb") as stream:
                right = pickle.load(stream)
            pose_path = clip_dir / f"pose_{video_id}.pickle"
            pose = None
            if pose_path.is_file():
                with pose_path.open("rb") as stream:
                    pose = pickle.load(stream)
            loaded.append((label, video_id, left, right, pose))

        evaluation_by_weight: dict[str, dict] = {}
        for body_weight in body_weights:
            weight_rows: list[dict] = []
            for label, video_id, left, right, pose in loaded:
                prediction = recognizer.predict(
                    left, right, max_distance, min_margin,
                    body_frames=pose, body_weight=body_weight,
                )
                row = {
                    "body_weight": body_weight,
                    "true_label": label,
                    "video_id": video_id,
                    "top1_label": prediction.candidate_label or "",
                    "predicted_label": prediction.label or "REJECT",
                    "accepted": prediction.accepted,
                    "distance": prediction.distance,
                    "margin": prediction.margin,
                    "second_label": prediction.second_label or "",
                    "second_distance": prediction.second_distance,
                    "reason": prediction.reason,
                }
                weight_rows.append(row)
                predictions.append(row)

            total = len(weight_rows)
            top1_correct = sum(row["top1_label"] == row["true_label"] for row in weight_rows)
            correct = sum(row["predicted_label"] == row["true_label"] for row in weight_rows)
            accepted = sum(row["accepted"] for row in weight_rows)
            labels = sorted(grouped)
            f1_by_class = {}
            for label in labels:
                tp = sum(row["true_label"] == label and row["predicted_label"] == label for row in weight_rows)
                fp = sum(row["true_label"] != label and row["predicted_label"] == label for row in weight_rows)
                fn = sum(row["true_label"] == label and row["predicted_label"] != label for row in weight_rows)
                f1_by_class[label] = 2 * tp / max(1, 2 * tp + fp + fn)
            evaluation_by_weight[str(body_weight)] = {
                "video_count": total,
                "top1_accuracy_before_rejection": top1_correct / max(1, total),
                "accuracy_including_rejections": correct / max(1, total),
                "coverage": accepted / max(1, total),
                "accuracy_when_accepted": correct / max(1, accepted),
                "macro_f1_rejections_as_errors": float(np.mean(list(f1_by_class.values()))) if f1_by_class else 0.0,
                "f1_by_class": f1_by_class,
            }

    summary = {
        "split": "stratified video holdout (25%, seed fixed)",
        "classes": sorted(grouped),
        "word_max_distance": max_distance,
        "word_min_margin": min_margin,
        "body_weight_evaluations": evaluation_by_weight,
        "interpretation": "Poids 0 = base mains seules sur le même sous-ensemble; les autres poids ajoutent les repères pose-corps. Le balayage est exploratoire, pas une validation sur de nouveaux signataires.",
    }
    return predictions, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos-root", default=str(DEFAULT_VIDEO_ROOT))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--landmarker", default=str(DEFAULT_LANDMARKER))
    parser.add_argument("--include-pose", action="store_true",
                        help="ajouter les épaules, coudes et poignets aux séquences des mains")
    parser.add_argument("--pose-landmarker", default=str(DEFAULT_POSE_LANDMARKER))
    parser.add_argument("--max-frames", type=int, default=20,
                        help="nombre maximal d'images échantillonnées par vidéo")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--word-max-distance", type=float, default=24.0)
    parser.add_argument("--word-min-margin", type=float, default=0.08)
    parser.add_argument("--body-weights", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0],
                        help="poids à comparer pour les repères du corps; 0 = mains seules")
    parser.add_argument("--archive-existing", action="store_true",
                        help="archive l'ancienne banque propre avant de la reconstruire")
    args = parser.parse_args()

    videos_root = Path(args.videos_root).resolve()
    output = Path(args.output).resolve()
    landmarker_path = Path(args.landmarker).resolve()
    pose_landmarker_path = Path(args.pose_landmarker).resolve() if args.include_pose else None
    if not videos_root.is_dir():
        raise FileNotFoundError(f"Dossier de vidéos introuvable : {videos_root}")
    if not landmarker_path.is_file():
        raise FileNotFoundError(f"Modèle MediaPipe introuvable : {landmarker_path}")
    if pose_landmarker_path is not None and not pose_landmarker_path.is_file():
        raise FileNotFoundError(f"Modèle MediaPipe Pose introuvable : {pose_landmarker_path}")
    if args.max_frames < 3:
        raise ValueError("--max-frames doit être au moins 3")
    if any(weight < 0 for weight in args.body_weights):
        raise ValueError("Les poids du corps doivent être positifs ou nuls")
    if output.exists() and any(output.iterdir()):
        if not args.archive_existing:
            raise FileExistsError(
                f"Le dossier de sortie existe déjà et contient des fichiers : {output}. "
                "Pour reconstruire cette banque, relance avec --archive-existing."
            )
        archive_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        archived = output.parent / f"{output.name}_archive_{archive_stamp}"
        if archived.exists():
            raise FileExistsError(f"Dossier d'archive déjà présent : {archived}")
        output.rename(archived)
        print(f"Ancienne banque archivée dans : {archived}", flush=True)
    output.mkdir(parents=True, exist_ok=True)

    classes = sorted(path for path in videos_root.iterdir() if path.is_dir())
    jobs = [(class_dir.name, video)
            for class_dir in classes
            for video in sorted(path for path in class_dir.rglob("*")
                                if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS)]
    if not jobs:
        raise RuntimeError(f"Aucune vidéo reconnue sous {videos_root}")

    print(f"Vidéos à extraire : {len(jobs)} dans {len(classes)} classes", flush=True)
    records: list[dict] = []
    started = time.perf_counter()
    for index, (label, video) in enumerate(jobs, start=1):
        row = extract_one_video(video, label, output, landmarker_path, args.max_frames,
                                pose_landmarker_path)
        records.append(row)
        details = (f"{row.get('detected_frames', 0)}/{row.get('sampled_frames', 0)} images main")
        if args.include_pose:
            details += f" · {row.get('pose_detected_frames', 0)} poses valides"
        print(f"[{index:02d}/{len(jobs)}] {label}/{video.name}: {row['status']} ({details})",
              flush=True)

    valid = [row for row in records if row["status"] == "ok"]
    counts = Counter(row["class"] for row in valid)
    if len(counts) < 2:
        raise RuntimeError("Il faut au moins deux classes utilisables pour comparer des mots.")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_dir = ROOT / "results" / f"clean_motion_training_{stamp}"
    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / "extraction_manifest.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    predictions, evaluation = _evaluate_holdout(
        output, valid, args.seed, args.word_max_distance, args.word_min_margin,
        args.body_weights if args.include_pose else [0.0],
    )
    if predictions:
        with (results_dir / "holdout_predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
            writer.writeheader()
            writer.writerows(predictions)

    report = {
        "video_root": str(videos_root),
        "reference_output": str(output),
        "landmarker": str(landmarker_path),
        "pose_landmarker": str(pose_landmarker_path) if pose_landmarker_path else None,
        "method": (
            "MediaPipe Hands + Pose, 441 angles main + vecteur 14D coudes/poignets "
            "normalisé par les épaules + DTW"
            if args.include_pose else
            "MediaPipe Hands + 441-angle hand features + DTW nearest reference"
        ),
        "neural_network_training": False,
        "input_videos": len(jobs),
        "usable_reference_videos": len(valid),
        "skipped_videos": len(records) - len(valid),
        "classes_in_source": len(classes),
        "classes_with_usable_references": len(counts),
        "references_per_class": dict(sorted(counts.items())),
        "mean_hand_detection_rate_sampled": float(np.mean([row["detection_rate"] for row in valid])) if valid else 0.0,
        "mean_pose_detection_rate_sampled": (
            float(np.mean([row["pose_detection_rate"] for row in valid])) if valid else 0.0
        ),
        "frames_per_reference_max": args.max_frames,
        "holdout_evaluation": evaluation,
        "elapsed_seconds": time.perf_counter() - started,
        "extraction_manifest": str(results_dir / "extraction_manifest.csv"),
        "holdout_predictions": str(results_dir / "holdout_predictions.csv") if predictions else None,
    }
    (results_dir / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nRÉSUMÉ DE LA CONSTRUCTION DTW")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

