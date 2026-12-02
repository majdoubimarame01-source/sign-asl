#!/usr/bin/env python3
"""Évaluer la transformation retenue sur les images échouées uniquement.

Day 4 vérifie la détection de toutes les images ``aucune_main`` avec la meilleure
variante issue du diagnostic précédent : agrandissement ×2, marge noire de 25 % et
seuil MediaPipe de 0,20. Il n'applique pas les transformations aux images déjà
réussies et n'ajoute pas de landmarks au CSV ; cette récupération réelle est faite
par ``day5_recuperation.py``.

Pour un essai d'échantillon, indiquer ``--n 100``. Par défaut, tous les échecs de
toutes les classes sont traités.
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from asl_pipeline.vision import read_image

MODEL = Path(__file__).resolve().parent / "assets" / "mediapipe" / "hand_landmarker.task"
SCALE = 2
MARGIN = 0.25
CONFIDENCE = 0.20

# Chaque worker crée son détecteur une seule fois, puis le réutilise pour ses images.
_landmarker = None


def _init_worker(model_path):
    """Initialiser le détecteur MediaPipe propre à ce processus."""
    global _landmarker
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=CONFIDENCE,
    )
    _landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)


def build_candidate(image):
    """Agrandir ×2 et ajouter une marge noire de 25 % autour de l'image."""
    enlarged = cv2.resize(image, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    height, width = enlarged.shape[:2]
    pad_y, pad_x = int(height * MARGIN), int(width * MARGIN)
    return cv2.copyMakeBorder(
        enlarged, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )


def detect_failed_image(task):
    """Appliquer l'unique variante retenue à une image échouée et noter le résultat."""
    path, class_name, image_name = task
    try:
        image = read_image(path)
        if image is None:
            return {
                "image": image_name, "classe": class_name, "detecte": False,
                "erreur": "lecture_impossible",
            }

        # OpenCV lit les images en BGR ; MediaPipe reçoit les mêmes pixels en RGB.
        candidate = build_candidate(image)
        rgb = np.ascontiguousarray(cv2.cvtColor(candidate, cv2.COLOR_BGR2RGB))
        result = _landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        return {
            "image": image_name,
            "classe": class_name,
            "detecte": bool(result.hand_landmarks),
            "erreur": "",
        }
    except Exception as error:  # enregistrer l'image problématique sans perdre le lot
        return {
            "image": image_name,
            "classe": class_name,
            "detecte": False,
            "erreur": f"{type(error).__name__}: {error}",
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--img_dir", required=True, help="racine du dataset d'images originales")
    parser.add_argument("--run", required=True, help="run Day 2 dont le CSV removed_rows est utilisé")
    parser.add_argument("--out", default="results/experiments/day4_detection", help="dossier de sortie")
    parser.add_argument("--letters", default=None, help="liste facultative de classes séparées par des virgules")
    parser.add_argument("--n", type=int, default=0, help="images échouées par classe ; 0 = toutes")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--model", default=str(MODEL))
    args = parser.parse_args()
    if args.n < 0 or args.workers < 1:
        parser.error("--n doit être positif ou nul et --workers doit être positif")

    image_root = Path(args.img_dir)
    day2_run = Path(args.run)
    if not image_root.is_dir() or not day2_run.is_dir():
        parser.error("--img_dir ou --run ne désigne pas un dossier existant")

    # Chaque lancement possède son dossier horodaté : les mesures antérieures restent intactes.
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output = Path(args.out) / "runs" / stamp
    output.mkdir(parents=True, exist_ok=True)

    removed = pd.read_csv(day2_run / "removed_rows.csv", low_memory=False)
    failures = removed[removed["raison"].eq("aucune_main")]
    if args.letters:
        classes = [value.strip() for value in args.letters.split(",") if value.strip()]
        failures = failures[failures["classe"].astype(str).isin(classes)]
    else:
        classes = sorted(failures["classe"].astype(str).unique())

    tasks = []
    for class_name in classes:
        class_failures = failures[failures["classe"].astype(str).eq(class_name)]
        if args.n and len(class_failures) > args.n:
            # Échantillon déterministe seulement si l'utilisateur limite explicitement le lot.
            class_failures = class_failures.sample(n=args.n, random_state=0)
        for _, row in class_failures.iterrows():
            tasks.append((
                str(image_root / class_name / str(row["image"])),
                class_name,
                str(row["image"]),
            ))

    cpu_count = os.cpu_count() or 2
    worker_count = max(1, min(args.workers, max(1, cpu_count - 1)))
    print(f"Échecs à transformer : {len(tasks)} | classes : {len(classes)} | workers : {worker_count}")
    print(f"Transformation : agrandissement ×{SCALE}, marge {MARGIN:.0%}, seuil {CONFIDENCE:.2f}")

    detail_path = output / "day4_failed_image_detection.csv"
    columns = ["image", "classe", "detecte", "erreur"]
    with detail_path.open("w", newline="", encoding="utf-8-sig") as detail_file:
        writer = csv.DictWriter(detail_file, fieldnames=columns)
        writer.writeheader()
        with ProcessPoolExecutor(
            max_workers=worker_count,
            initializer=_init_worker,
            initargs=(args.model,),
        ) as executor:
            for done, result in enumerate(executor.map(detect_failed_image, tasks, chunksize=16), 1):
                writer.writerow(result)
                if done % 2000 == 0 or done == len(tasks):
                    detail_file.flush()
                    print(f"  traitées : {done} / {len(tasks)}", flush=True)

    details = pd.read_csv(detail_path)
    details["detecte"] = details["detecte"].astype(bool)
    # pandas relit les cellules CSV vides en NaN ; les normaliser avant de compter
    # les erreurs évite de prendre chaque détection normale pour une erreur.
    details["erreur"] = details["erreur"].astype("string").fillna("").astype(str)
    summary = details.groupby("classe").agg(
        images_testees=("image", "size"),
        mains_detectees=("detecte", "sum"),
        erreurs=("erreur", lambda values: int(values.ne("").sum())),
    )
    summary["taux_detection"] = (summary["mains_detectees"] / summary["images_testees"]).round(4)
    summary.to_csv(output / "day4_detection_par_classe.csv", encoding="utf-8-sig")

    detected_count = int(details["detecte"].sum())
    error_count = int(details["erreur"].ne("").sum())
    rate = detected_count / len(details) if len(details) else 0.0
    missed_count = int((~details["detecte"] & details["erreur"].eq("")).sum())
    report = [
        f"DAY 4 — TRANSFORMATION RETENUE SUR LES ÉCHECS — {stamp}",
        f"Run Day 2 source : {day2_run}",
        f"Images échouées testées : {len(details)}",
        f"Détections obtenues après transformation : {detected_count} ({rate:.2%})",
        f"Images toujours sans détection : {missed_count}",
        f"Erreurs de lecture/traitement : {error_count}",
        f"Transformation : agrandissement ×{SCALE}, marge noire {MARGIN:.0%}, seuil {CONFIDENCE:.2f}",
        "Seules les lignes `aucune_main` ont été traitées ; aucune image déjà réussie n'a été transformée.",
        "Ce contrôle mesure la détection d'une main. Day 5 extrait les landmarks et les ajoute au CSV.",
        "",
        "Détection par classe :",
        summary.to_string(),
        "",
        f"Fichiers de ce run : {output}",
    ]
    (output / "day4_report.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))


if __name__ == "__main__":
    main()
