#!/usr/bin/env python3
"""Collecter des séquences de landmarks pour apprendre les lettres J et Z.

Chaque lancement collecte une classe (J ou Z) pour une personne. Le script
enregistre les coordonnées de MediaPipe et les horodatages, sans sauvegarder la vidéo.

Exemple :
    python day8_collect_motion.py --person P01 --label J --repetitions 20
"""

from __future__ import annotations

import argparse
import csv
import re
import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from asl_pipeline.data import COORD_COLS
from asl_pipeline.webcam import draw_hand, make_landmarker


def physical_handedness(mediapipe_side: str, mirror: bool) -> str:
    """Convertir le côté MediaPipe en côté physique si l'image est miroir."""
    if not mirror:
        return mediapipe_side
    return "Left" if mediapipe_side == "Right" else "Right"


def find_target_hand(result, target_side: str, mirror: bool):
    """Renvoyer landmarks et côté MediaPipe de la main demandée, si présente."""
    for landmarks, handedness_result in zip(result.hand_landmarks, result.handedness):
        mediapipe_side = handedness_result[0].category_name
        if physical_handedness(mediapipe_side, mirror) != target_side:
            continue
        points = np.array(
            [[point.x, point.y, point.z] for point in landmarks], dtype=np.float32
        )
        return points, mediapipe_side
    return None, ""


def draw_collection_screen(frame, label: str, person: str, repetition: int,
                           total: int, phase: str, remaining: float,
                           hand_found: bool, tracked_frames: int) -> None:
    """Afficher les consignes et l'état de la prise directement sur la vidéo."""
    height, width = frame.shape[:2]
    # Bandeaux assombris gardent le texte lisible sur des fonds variables.
    cv2.rectangle(frame, (0, 0), (width, 94), (22, 28, 40), -1)
    cv2.rectangle(frame, (0, height - 72), (width, height), (22, 28, 40), -1)

    phase_text = {
        "ready": "ESPACE : commencer | Q : quitter",
        "countdown": f"PREPAREZ-VOUS  {remaining:.1f}s",
        "recording": f"ENREGISTREMENT  {remaining:.1f}s",
        "review": "ESPACE : repetition suivante | Q : terminer",
    }[phase]
    color = (100, 235, 180) if hand_found else (95, 175, 255)
    status = "MAIN SUIVIE" if hand_found else "MAIN CIBLE NON DETECTEE"

    cv2.putText(frame, "DAY 8  /  COLLECTE DES LETTRES EN MOUVEMENT",
                (18, 29), cv2.FONT_HERSHEY_DUPLEX, 0.62, (245, 248, 252), 1, cv2.LINE_AA)
    cv2.putText(frame, f"CIBLE {label}    PERSONNE {person}    REPETITION {repetition:02d}/{total:02d}",
                (18, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 1, cv2.LINE_AA)
    cv2.putText(frame, phase_text, (18, height - 39), cv2.FONT_HERSHEY_DUPLEX,
                0.60, (245, 248, 252), 1, cv2.LINE_AA)
    cv2.putText(frame, f"{status}  |  images avec landmarks : {tracked_frames}",
                (18, height - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                color, 1, cv2.LINE_AA)


def make_output_run(output_root: Path, person: str, label: str) -> tuple[Path, str]:
    """Créer un dossier unique pour ne jamais écraser une collecte précédente."""
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    safe_person = re.sub(r"[^A-Za-z0-9_-]+", "_", person).strip("_") or "person"
    run_dir = output_root / "runs" / f"{stamp}_{safe_person}_{label}"
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir, stamp


def collect(args: argparse.Namespace) -> int:
    """Capturer des fenêtres vidéo étiquetées et enregistrer chaque frame détectée."""
    project_root = Path(__file__).resolve().parent
    camera_index = args.camera
    landmarker_path = Path(args.landmarker)
    output_root = Path(args.out)
    if not landmarker_path.is_absolute():
        landmarker_path = project_root / landmarker_path
    if not output_root.is_absolute():
        output_root = project_root / output_root
    if not landmarker_path.is_file():
        raise FileNotFoundError(f"Fichier MediaPipe absent : {landmarker_path}")

    run_dir, session_id = make_output_run(output_root, args.person, args.label)
    csv_path = run_dir / "sequence_landmarks.csv"
    report_path = run_dir / "rapport_collecte.txt"
    columns = [
        "session_id", "sequence_id", "person_id", "label", "repetition",
        "frame_index", "elapsed_ms", "hand_status", "subject_hand",
        "mediapipe_handedness", *COORD_COLS,
    ]

    camera = cv2.VideoCapture(camera_index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError(
            f"Impossible d'ouvrir la camera {camera_index}; verifiez les permissions ou essayez --camera N"
        )

    last_timestamp_ms = 0
    completed_repetitions = 0
    recorded_frames = 0
    tracked_frames = 0
    skipped_frames = 0
    window_name = "Day 8 | Collecte J et Z"
    phase = "ready"
    repetition = 1
    phase_started = 0.0
    capture_started = 0.0
    frame_index = 0
    sequence_id = ""
    current_tracked = 0

    try:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=columns)
            writer.writeheader()
            output_file.flush()

            with make_landmarker(landmarker_path, num_hands=2) as landmarker:
                while repetition <= args.repetitions:
                    ok, captured = camera.read()
                    if not ok:
                        raise RuntimeError("Impossible de lire une image de la webcam")

                    frame = cv2.flip(captured, 1) if args.mirror else captured.copy()
                    rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    timestamp_ms = max(last_timestamp_ms + 1, int(time.monotonic() * 1000))
                    last_timestamp_ms = timestamp_ms
                    result = landmarker.detect_for_video(
                        mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms
                    )
                    now = time.monotonic()
                    points, mediapipe_side = find_target_hand(
                        result, args.writing_hand, args.mirror
                    )
                    hand_found = points is not None
                    if hand_found:
                        draw_hand(frame, points, (112, 232, 184))

                    remaining = 0.0
                    if phase == "countdown":
                        remaining = max(0.0, args.countdown - (now - phase_started))
                        if remaining <= 0.0:
                            phase = "recording"
                            capture_started = now
                            frame_index = 0
                            current_tracked = 0
                            sequence_id = f"{session_id}_{repetition:03d}"
                    elif phase == "recording":
                        elapsed = now - capture_started
                        remaining = max(0.0, args.duration - elapsed)
                        if elapsed >= args.duration:
                            phase = "review"
                            completed_repetitions += 1
                        else:
                            row = {
                                "session_id": session_id,
                                "sequence_id": sequence_id,
                                "person_id": args.person,
                                "label": args.label,
                                "repetition": repetition,
                                "frame_index": frame_index,
                                "elapsed_ms": round(elapsed * 1000),
                                "hand_status": "detected" if hand_found else "missing",
                                "subject_hand": args.writing_hand,
                                "mediapipe_handedness": mediapipe_side,
                            }
                            if hand_found:
                                row.update(dict(zip(COORD_COLS, points.reshape(-1).tolist())))
                                current_tracked += 1
                                tracked_frames += 1
                            else:
                                row.update({column: "" for column in COORD_COLS})
                            writer.writerow(row)
                            recorded_frames += 1
                            frame_index += 1
                            if frame_index % 20 == 0:
                                output_file.flush()

                    draw_collection_screen(
                        frame, args.label, args.person, repetition, args.repetitions,
                        phase, remaining, hand_found, current_tracked,
                    )
                    cv2.imshow(window_name, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key in (27, ord("q"), ord("Q")):
                        break
                    if phase == "ready" and key == ord(" "):
                        phase = "countdown"
                        phase_started = now
                        current_tracked = 0
                    elif phase == "review" and key == ord(" "):
                        if current_tracked == 0:
                            skipped_frames += 1
                        repetition += 1
                        phase = "ready"

                output_file.flush()
    finally:
        camera.release()
        cv2.destroyAllWindows()

    report = [
        f"DAY 8 — COLLECTE DE SEQUENCES {args.label}",
        f"Personne : {args.person}",
        f"Cote physique suivi : {args.writing_hand}",
        f"Repetitions terminees : {completed_repetitions}/{args.repetitions}",
        f"Duree par sequence : {args.duration:.2f} s",
        f"Lignes de frames enregistrees : {recorded_frames}",
        f"Frames avec landmarks : {tracked_frames}",
        f"Repetitions sans landmark : {skipped_frames}",
        "Les images webcam ne sont pas sauvegardees ; seules les coordonnees et leurs etiquettes sont conservees.",
        "Ces donnees sont des exemples de collecte, pas encore une mesure de precision.",
        f"CSV : {csv_path}",
    ]
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    return 0 if completed_repetitions == args.repetitions else 1


def build_parser() -> argparse.ArgumentParser:
    """Déclarer les options de la collecte et les valeurs par défaut du projet."""
    project_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--person", required=True, help="identifiant anonyme, par exemple P01")
    parser.add_argument("--label", required=True, choices=("J", "Z"),
                        help="lettre dynamique à enregistrer")
    parser.add_argument("--repetitions", type=int, default=20)
    parser.add_argument("--duration", type=float, default=1.5,
                        help="durée capturée par répétition en secondes")
    parser.add_argument("--countdown", type=float, default=2.0,
                        help="pause avant chaque capture pour préparer le mouvement")
    parser.add_argument("--writing-hand", choices=("Right", "Left"), default="Right")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--landmarker", default=str(project_root / "assets" / "mediapipe" /
                                                      "hand_landmarker.task"))
    parser.add_argument("--out", default="results/experiments/motion_letters")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Valider les paramètres et démarrer la collecte interactive."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.repetitions < 1 or args.duration <= 0 or args.countdown < 0:
        parser.error("repetitions doit être positif, duration > 0 et countdown >= 0")
    try:
        return collect(args)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        parser.exit(2, f"error: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
