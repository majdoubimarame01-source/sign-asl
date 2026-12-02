#!/usr/bin/env python3
"""
Extraction MediaPipe : toutes les images reçoivent une ligne dans le CSV, succès ou échec.

Sorties dans --out (par défaut results/experiments/01_extraction) :
  asl_landmarks_features.csv    une ligne par image, landmarks si statut=ok, raison si statut=fail
  rst_step1.txt                 bilan global et détail par classe
  preview/                      images annotées facultatives (--preview)
  preview/color_conversion/     comparaison BGR/OpenCV et RGB/MediaPipe

Pendant l'extraction, parts/ sert de checkpoint par classe. Il est supprimé après une
fusion réussie; si l'extraction est interrompue, il reste pour reprendre au même endroit.
Utiliser --keep-parts pour conserver les checkpoints après une exécution terminée.

Usage :
    python day1_check.py --data "C:\\chemin\\vers\\asl_alphabet_train"
"""
import argparse
import os
import platform
import shutil
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from asl_pipeline.data import COORD_COLS, IMG_EXT, sort_rows
from asl_pipeline.vision import read_image, write_jpeg

# URL de secours si le modèle MediaPipe n'est pas déjà présent dans le projet.
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")

# Paires d'indices qui relient les 21 points de la main dans l'aperçu annoté.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
    (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

# Chaque processus conserve son propre détecteur, initialisé une seule fois.
_landmarker = None


def _init_worker(model_path, min_hand_detection_confidence):
    """Créer le détecteur MediaPipe une fois au démarrage de chaque worker."""
    global _landmarker

    # Le mode IMAGE traite chaque fichier indépendamment, sans suivi entre les images.
    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=min_hand_detection_confidence,
    )
    _landmarker = mp.tasks.vision.HandLandmarker.create_from_options(opts)


def list_images(folder):
    """Lister récursivement les images prises en charge et les trier pour un ordre stable."""
    return sorted(path for path in folder.rglob("*") if path.suffix.lower() in IMG_EXT)


def regular_sample(files, k):
    """Choisir au plus k fichiers répartis régulièrement dans la liste triée."""
    if len(files) <= k:
        return list(files)

    # Des indices répartis sur toute la liste donnent un aperçu de plusieurs positions.
    idx = np.linspace(0, len(files) - 1, k).round().astype(int)
    return [files[i] for i in sorted(set(idx))]


def save_color_conversion_preview(out_dir, class_name, img_path, bgr, rgb):
    """Enregistrer côte à côte l'image BGR et les mêmes pixels dans l'ordre RGB."""
    # L'encodeur JPEG d'OpenCV attend du BGR : on reconvertit seulement pour l'affichage.
    rgb_for_display = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    header_height = 32
    height, width = bgr.shape[:2]

    # La bande noire sert à séparer et à nommer les deux vues sans masquer l'image.
    comparison = np.zeros((height + header_height, width * 2, 3), dtype=np.uint8)
    comparison[header_height:, :width] = bgr
    comparison[header_height:, width:] = rgb_for_display
    cv2.putText(comparison, "BGR - OpenCV", (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(comparison, "RGB - MediaPipe", (width + 8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA)

    # Les comparaisons sont rangées par classe et portent le nom de l'image source.
    destination = Path(out_dir) / "preview" / "color_conversion" / class_name
    destination.mkdir(parents=True, exist_ok=True)
    write_jpeg(destination / f"{img_path.stem}_bgr_rgb.jpg", comparison)


def process_image(args):
    """Lire une image, détecter ses landmarks et renvoyer sa ligne CSV avec son statut."""
    img_path_str, class_name, out_dir_str, want_preview = args

    img_path = Path(img_path_str)
    base = {"image": img_path.name, "classe": class_name}

    # Une image illisible reste dans le CSV afin de garder une ligne par fichier source.
    img = read_image(img_path)
    if img is None:
        return {**base, "statut": "fail", "raison_echec": "image_illisible", "label_main": ""}, False

    # OpenCV lit en BGR; MediaPipe avec SRGB attend l'ordre RGB et un tableau contigu.
    rgb = np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    res = _landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    # En cas d'échec, conserver la cause et laisser les colonnes de coordonnées vides.
    if not res.hand_landmarks:
        row, ok, hands = {**base, "statut": "fail", "raison_echec": "aucune_main", "label_main": ""}, False, []
    else:
        # MediaPipe renvoie 21 points (x, y, z); chaque coordonnée devient une colonne.
        pts = np.array([[l.x, l.y, l.z] for l in res.hand_landmarks[0]], np.float32)
        row = {**base, "statut": "ok", "raison_echec": "", "label_main": res.handedness[0][0].category_name}
        for i, (x, y, z) in enumerate(pts):
            row[f"x{i}"], row[f"y{i}"], row[f"z{i}"] = float(x), float(y), float(z)
        ok, hands = True, [pts]

    if want_preview:
        # Sauvegarder une comparaison couleur et une image avec les points dessinés.
        save_color_conversion_preview(out_dir_str, class_name, img_path, img, rgb)
        vis = img.copy()
        h, w = vis.shape[:2]
        for pts in hands:
            # Les coordonnées MediaPipe sont normalisées entre 0 et 1 : convertir en pixels.
            xy = [(int(x * w), int(y * h)) for x, y, _ in pts]
            for a, b in HAND_CONNECTIONS:
                cv2.line(vis, xy[a], xy[b], (0, 255, 0), 2)
            for p in xy:
                cv2.circle(vis, p, 4, (0, 0, 255), -1)
        sub = Path(out_dir_str) / "preview" / ("ok" if ok else "fail") / class_name
        sub.mkdir(parents=True, exist_ok=True)
        write_jpeg(sub / img_path.name.replace(img_path.suffix, ".jpg"), vis)
    return row, ok


def ensure_model(path):
    """Retourner le modèle MediaPipe local ou le télécharger s'il manque."""
    path = Path(path)
    if path.exists():
        return path

    # Créer le dossier parent avant le téléchargement éventuel.
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Modele absent : telechargement de {path.name} ...")
    try:
        urllib.request.urlretrieve(MODEL_URL, str(path))
        print("  OK")
        return path
    except Exception as e:  # noqa: BLE001
        print(f"  Echec du telechargement ({e}).")
        print(f'  curl -L -o "{path}" "{MODEL_URL}"')
        raise SystemExit(1)


def write_outputs(out, summary_df, total, root, all_parts, timestamp, preview_enabled,
                  keep_parts, min_hand_detection_confidence):
    """Fusionner les classes dans un CSV et écrire le rapport textuel de l'extraction."""
    if all_parts:
        pd.concat(all_parts, ignore_index=True).to_csv(out / "asl_landmarks_features.csv", index=False)

    # Le tableau de rapport contient les volumes et taux de détection par classe.
    global_ok = int(summary_df["n_ok"].sum())
    details = summary_df[["classe", "n_images", "n_ok", "n_fail", "pct_ok"]]
    lines = [
        f"RESULTATS ETAPE 1 - run {timestamp}",
        f"Dataset : {root.resolve()}",
        f"Seuil min_hand_detection_confidence : {min_hand_detection_confidence:.2f}",
        f"Images traitees : {total}",
        f"Detection globale : {global_ok / max(1, total):.2%} ({global_ok} ok, {total - global_ok} echec)",
        "",
        "Detection par classe :",
        details.to_string(index=False),
        "",
        f"Donnees completes : {out / 'asl_landmarks_features.csv'}",
        f"Apercus visuels : {'generes' if preview_enabled else 'non generes (--preview pour les activer)'}",
        f"Comparaisons BGR/RGB : {'dans preview/color_conversion/' if preview_enabled else 'non generees (--preview pour les activer)'}",
        f"Checkpoints parts apres succes : {'conserves (--keep-parts)' if keep_parts else 'supprimes'}",
    ]
    (out / "rst_step1.txt").write_text("\n".join(lines), encoding="utf-8")


def main():
    """Valider les options, traiter les classes, puis fusionner et résumer les résultats."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    # Les options décrivent le dataset, la sortie, le parallélisme et les aperçus facultatifs.
    ap.add_argument("--data", required=True, help="dossier contenant un sous-dossier par classe")
    ap.add_argument("--out", default="results/experiments/01_extraction", help="dossier de sortie")
    ap.add_argument("--model", default=str(Path(__file__).resolve().parent / "assets" / "mediapipe" / "hand_landmarker.task"))
    ap.add_argument(
        "--min-hand-detection-confidence", type=float, default=0.5,
        help="seuil MediaPipe de détection de main, entre 0 et 1 (défaut : 0.5)",
    )
    ap.add_argument("--preview", action="store_true",
                    help="générer des images annotées et des comparaisons BGR/RGB")
    ap.add_argument("--samples", type=int, default=30,
                    help="nombre d'images d'aperçu par classe si --preview est activé")
    ap.add_argument("--workers", type=int, default=4, help="nombre de processus parallèles")
    ap.add_argument("--force", action="store_true", help="retraiter les classes déjà présentes dans parts/")
    ap.add_argument("--keep-parts", action="store_true",
                    help="conserver les CSV de checkpoint après la fusion")
    a = ap.parse_args()

    # MediaPipe attend un seuil compris entre 0 et 1.
    if not 0.0 <= a.min_hand_detection_confidence <= 1.0:
        ap.error("--min-hand-detection-confidence doit être compris entre 0 et 1")
    # Vérifier que le dossier source existe et contient bien des dossiers de classes.
    print(f"Python {platform.python_version()}")
    root = Path(a.data)
    if not root.is_dir():
        print(f"Dossier introuvable : {root}")
        return
    classes = sorted(d for d in root.iterdir() if d.is_dir())
    if not classes:
        print(f"Aucun sous-dossier dans {root}")
        return

    # Charger ou télécharger le modèle, puis préparer le dossier des checkpoints.
    model = ensure_model(a.model)
    out = Path(a.out)
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)

    # Garder au moins un worker, même si l'ordinateur ne dispose que d'un cœur.
    workers = max(1, min(a.workers, (os.cpu_count() or 2) - 1))
    print(f"{len(classes)} classes | {workers} processus | modele charge une fois par processus")

    # Les lignes restent en mémoire jusqu'à la création du CSV complet.
    summary, all_parts, total = [], [], 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(str(model), a.min_hand_detection_confidence)) as ex:
        for d in classes:
            # Les checkpoints sont propres à une classe et permettent de reprendre après interruption.
            files = list_images(d)
            part = parts / f"{d.name}.csv"
            if part.exists() and not a.force:
                print(f"{d.name} : deja traite, reprise depuis {part.name}")
                df = sort_rows(pd.read_csv(part, low_memory=False))

                # Si on demande les aperçus pendant une reprise, retraiter seulement l'échantillon.
                if a.preview:
                    preview_tasks = [
                        (str(p), d.name, str(out), True)
                        for p in regular_sample(files, a.samples)
                    ]
                    preview_futures = [ex.submit(process_image, task) for task in preview_tasks]
                    for fut in as_completed(preview_futures):
                        try:
                            fut.result()
                        except Exception as e:  # noqa: BLE001
                            print(f"  Apercu non genere pour {d.name}: {type(e).__name__}")
            else:
                # Pour une classe nouvelle (ou --force), traiter chaque image une seule fois.
                preview = set(regular_sample(files, a.samples)) if a.preview else set()
                tasks = [
                    (str(p), d.name, str(out), p in preview)
                    for p in files
                ]
                rows, n_ok, done = [], 0, 0
                futures = {ex.submit(process_image, t): t for t in tasks}

                # Collecter les résultats au fur et à mesure et signaler l'avancement.
                for fut in as_completed(futures):
                    try:
                        row, ok = fut.result()
                    except Exception as e:  # noqa: BLE001
                        # Une exception sur une image ne doit pas empêcher l'extraction des autres.
                        task = futures[fut]
                        row, ok = {"image": Path(task[0]).name, "classe": d.name, "statut": "fail",
                                   "raison_echec": f"erreur:{type(e).__name__}", "label_main": ""}, False
                    rows.append(row)
                    n_ok += ok
                    done += 1
                    if done % 1000 == 0 or done == len(files):
                        print(f"  {d.name} : {done} / {len(files)}")

                # Trier et écrire le checkpoint uniquement quand toute la classe est terminée.
                df = sort_rows(pd.DataFrame(rows))
                cols = ["image", "classe", "statut", "raison_echec", "label_main"] + COORD_COLS
                df = df.reindex(columns=cols)
                df.to_csv(part, index=False)
                print(f"{d.name} : {n_ok} ok / {len(files)}")

            # Calculer le bilan de classe, qu'elle vienne d'être traitée ou reprise du checkpoint.
            n = len(df)
            n_ok = int((df["statut"] == "ok").sum())
            summary.append({"classe": d.name, "n_images": n, "n_ok": n_ok, "n_fail": n - n_ok,
                            "pct_ok": round(100 * n_ok / n, 2) if n else 0.0})
            all_parts.append(df)
            total += n

    # Fusionner les données, écrire le rapport et supprimer les checkpoints si demandé.
    summary_df = pd.DataFrame(summary)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    write_outputs(
        out, summary_df, total, root, all_parts, timestamp,
        a.preview, a.keep_parts, a.min_hand_detection_confidence,
    )
    if not a.keep_parts:
        shutil.rmtree(parts)

    # Afficher les mêmes informations principales dans le terminal pour un suivi immédiat.
    print("\n--- Bilan ---")
    print(summary_df.to_string(index=False))
    print(f"\nDetection globale : {summary_df['n_ok'].sum() / max(1, total):.2%}  ({total} images)")
    print(f"Donnees : {out / 'asl_landmarks_features.csv'}   (statut = ok ou fail, fail a coordonnees vides)")
    print(f"Rapport : {out / 'rst_step1.txt'}")
    if a.preview:
        print(f"Apercus visuels : {out / 'preview'}")


if __name__ == "__main__":
    main()
