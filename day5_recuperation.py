#!/usr/bin/env python3
"""
Jour 5 : seconde passe MediaPipe pour récupérer des landmarks sur les images échouées.

Seules les lignes avec le statut ``fail`` et la raison ``aucune_main`` sont retentées.
L'image est agrandie ×2, encadrée d'une marge noire de 25 %, puis passée dans MediaPipe
avec un seuil de 0,20. Les landmarks détectés sont remappés dans les coordonnées de
l'image d'origine. Les images sources ne sont jamais modifiées.

Entree  : results/experiments/01_extraction/asl_landmarks_features.csv (NON modifiee)
          --img_dir : dataset (lecture seule)
Sortie  : results/experiments/05_recovery/runs/<date_heure>/
            asl_landmarks_avec_recuperation.csv   CSV complet, colonne 'methode'
                                                  (original / recuperee_up2_pad25 / echec)
            recuperees_par_classe.csv              nombre avant / apres par lettre
            controle_mapping.csv                   verification du retour aux coordonnees d'origine
            rst_recuperation.txt                   resume lisible
    results/experiments/05_recovery/run_history.csv   une ligne par run

Ensuite : lancer day2_prepare.py sur le nouveau CSV (il accepte la colonne 'methode').

Usage :
    python day5_recuperation.py --img_dir "data/raw/ASL_Alphabet_Dataset/asl_alphabet_train" --workers 8
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import pandas as pd

from asl_pipeline.data import COORD_COLS, sort_rows
from asl_pipeline.vision import read_image

MODEL = Path(__file__).resolve().parent / "assets" / "mediapipe" / "hand_landmarker.task"
SCALE, MARGIN, CONF = 2, 0.25, 0.2
_lm = None


def _make_landmarker(model_path=MODEL):
    """Construire le détecteur MediaPipe utilisé pour chaque seconde passe."""
    opts = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=CONF)
    return mp.tasks.vision.HandLandmarker.create_from_options(opts)


def _init_worker(model_path=MODEL):
    """Créer un détecteur par processus afin de partager le travail sans le recréer."""
    global _lm
    _lm = _make_landmarker(model_path)


def build_input(img):
    """Agrandir l'image et renvoyer aussi la taille des marges ajoutées.

    ``px`` et ``py`` sont nécessaires pour retirer précisément la marge après la
    détection et ramener les points au repère original.
    """
    up = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    h, w = up.shape[:2]
    py, px = int(h * MARGIN), int(w * MARGIN)
    out = cv2.copyMakeBorder(up, py, py, px, px, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return out, px, py


def map_back(pts, W, H, px, py):
    """Remapper les coordonnées normalisées de l'image transformée vers l'originale."""
    Wp = SCALE * W + 2 * px
    Hp = SCALE * H + 2 * py
    out = np.empty_like(pts)
    # Dé-normaliser dans la toile agrandie+margée, enlever la bordure, puis
    # renormaliser par la largeur/hauteur d'origine. La profondeur z suit l'échelle x.
    out[:, 0] = (pts[:, 0] * Wp - px) / (SCALE * W)
    out[:, 1] = (pts[:, 1] * Hp - py) / (SCALE * H)
    out[:, 2] = pts[:, 2] * Wp / (SCALE * W)      # z suit l'echelle de x
    return out


def recover_one(args):
    """Traiter un échec et créer une ligne de landmarks, ou None si la passe échoue."""
    path, cls, name = args
    img = read_image(path)
    if img is None:
        return None
    H, W = img.shape[:2]
    inp, px, py = build_input(img)
    rgb = np.ascontiguousarray(cv2.cvtColor(inp, cv2.COLOR_BGR2RGB))
    res = _lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.hand_landmarks:
        return None
    # MediaPipe renvoie 21 points x/y/z dans la toile transformée ; il faut revenir
    # au repère d'origine avant de mélanger ces données aux lignes de Day 1.
    pts = np.array([[l.x, l.y, l.z] for l in res.hand_landmarks[0]], np.float32)
    back = map_back(pts, W, H, px, py)
    row = {"image": name, "classe": cls, "statut": "ok", "raison_echec": "",
           "label_main": res.handedness[0][0].category_name, "methode": "recuperee_up2_pad25"}
    for i, (x, y, z) in enumerate(back):
        row[f"x{i}"], row[f"y{i}"], row[f"z{i}"] = float(x), float(y), float(z)
    return row


def control_mapping(df_ok, img_dir, n=100, model_path=MODEL):
    """Contrôler le remappage sur un échantillon déjà détecté, sans remplacer ses lignes.

    Comparer uniquement x/y permet d'estimer l'écart géométrique dû au prétraitement.
    Passer ``n=0`` désactive ce contrôle pour limiter le traitement aux échecs.
    """
    # n=0 permet de désactiver ce contrôle lorsqu'on veut traiter uniquement les échecs.
    if n == 0:
        return pd.DataFrame([{
            "images_testees": 0, "retrouvees_passe2": 0,
            "ecart_moyen_xy": np.nan, "ecart_max_xy": np.nan, "ecart_median_xy": np.nan,
        }])
    global _lm
    if _lm is None:
        _lm = _make_landmarker(model_path)
    sample = df_ok.sample(n=min(n, len(df_ok)), random_state=0)
    diffs, found = [], 0
    for _, r in sample.iterrows():
        img = read_image(Path(img_dir) / r["classe"] / r["image"])
        if img is None:
            continue
        H, W = img.shape[:2]
        inp, px, py = build_input(img)
        rgb = np.ascontiguousarray(cv2.cvtColor(inp, cv2.COLOR_BGR2RGB))
        res = _lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not res.hand_landmarks:
            continue
        found += 1
        back = map_back(np.array([[l.x, l.y, l.z] for l in res.hand_landmarks[0]], np.float32), W, H, px, py)
        orig = r[COORD_COLS].to_numpy(np.float32).reshape(21, 3)
        diffs.append(np.abs(back[:, :2] - orig[:, :2]).max())
    d = np.array(diffs) if diffs else np.array([np.nan])
    return pd.DataFrame([{
        "images_testees": len(sample), "retrouvees_passe2": found,
        "ecart_moyen_xy": round(float(np.nanmean(d)), 4),
        "ecart_max_xy": round(float(np.nanmax(d)), 4),
        "ecart_median_xy": round(float(np.nanmedian(d)), 4)}])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="results/experiments/01_extraction/asl_landmarks_features.csv")
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--out", default="results/experiments/05_recovery")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--control_n", type=int, default=100,
                    help="images déjà réussies pour vérifier le mapping ; 0 désactive ce contrôle")
    ap.add_argument("--model", default=str(MODEL))
    a = ap.parse_args()
    if a.control_n < 0:
        ap.error("--control_n doit être positif ou nul")

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = Path(a.out)
    run = out / "runs" / stamp
    run.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(a.csv, low_memory=False)
    raw["methode"] = np.where(raw["statut"].eq("ok"), "original", "echec")
    ok_rows = raw[raw["statut"].eq("ok")].copy()
    todo = raw[raw["statut"].eq("fail") & raw["raison_echec"].eq("aucune_main")]
    print(f"Images a retenter : {len(todo)}")

    # 1) Contrôle optionnel du remappage sur des lignes déjà réussies. Dans le run
    # complet demandé, --control_n 0 saute cette étape et ne traite que les échecs.
    ctrl = control_mapping(ok_rows, a.img_dir, a.control_n, a.model)
    ctrl.to_csv(run / "controle_mapping.csv", index=False)
    print("Controle du mapping :\n" + ctrl.to_string(index=False))

    # 2) Retenter uniquement les erreurs "aucune_main". Les autres échecs (par
    # exemple image illisible) ne peuvent pas être réparés par agrandissement.
    tasks = [(str(Path(a.img_dir) / r["classe"] / r["image"]), r["classe"], r["image"])
             for _, r in todo.iterrows()]
    recovered = []
    worker_errors = []
    workers = max(1, min(a.workers, (os.cpu_count() or 2) - 1))
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(a.model,)) as ex:
        futs = {ex.submit(recover_one, task): task for task in tasks}
        for k, f in enumerate(as_completed(futs), 1):
            try:
                row = f.result()
            except Exception as exc:  # noqa: BLE001
                task = futs[f]
                worker_errors.append((task[1], task[2], type(exc).__name__))
                row = None
            if row is not None:
                recovered.append(row)
            if k % 2000 == 0 or k == len(tasks):
                print(f"  passe 2 : {k} / {len(tasks)}  (recuperees : {len(recovered)})")

    rec = pd.DataFrame(recovered)
    worker_errors.sort()
    rec_keys = set(zip(rec["classe"], rec["image"])) if len(rec) else set()

    # 3) Reconstituer une ligne pour chaque image source : réussies originales,
    # nouvelles récupérations, puis échecs encore présents.
    left = raw[raw["statut"].eq("fail")].copy()
    left = left[[(c, i) not in rec_keys for c, i in zip(left["classe"], left["image"])]]
    left["methode"] = "echec"
    cols = ["image", "classe", "statut", "raison_echec", "label_main", "methode"] + COORD_COLS
    full = sort_rows(pd.concat([ok_rows[cols], rec.reindex(columns=cols), left[cols]], ignore_index=True))
    full.to_csv(run / "asl_landmarks_avec_recuperation.csv", index=False)

    # 4) Mesurer le gain du nettoyage de détection par classe, sans le confondre
    # avec une amélioration de précision du classifieur.
    lues = raw.groupby("classe").size()
    ok_avant = raw[raw["statut"].eq("ok")].groupby("classe").size()
    ok_apres = full[full["statut"].eq("ok")].groupby("classe").size()
    recup = rec.groupby("classe").size() if len(rec) else pd.Series(dtype=int)
    per = pd.DataFrame({"lues": lues, "ok_avant": ok_avant, "ok_apres": ok_apres,
                        "recuperees": recup}).fillna(0).astype(int)
    per["gain_%"] = (100 * per["recuperees"] / per["lues"]).round(2)
    per.index.name = "classe"
    per.to_csv(run / "recuperees_par_classe.csv")

    lines = [
        f"RESULTATS JOUR 5 (recuperation) - run {stamp}",
        f"Source : {a.csv}   (non modifiee)",
        f"Passe 2 : agrandissement x{SCALE}, marge {int(MARGIN * 100)} %, seuil {CONF}",
        "",
        "1. Controle du retour aux coordonnees d'origine (images deja reussies ; 0 = desactive)",
        ctrl.to_string(index=False),
        "",
        "2. Resultat",
        f"   images ratees retentees   : {len(todo)}",
        f"   recuperees                : {len(rec)}  ({100 * len(rec) / max(1, len(todo)):.1f} %)",
        f"   restent en echec          : {len(left)}",
        f"   erreurs worker explicites : {len(worker_errors)}",
        *(f"      {cls}/{name} : {error}" for cls, name, error in worker_errors[:5]),
        f"   total images avec main    : {int(full['statut'].eq('ok').sum())}",
        "",
        "3. Par lettre",
        per.to_string(),
        "",
        "Etape suivante : day2_prepare.py sur asl_landmarks_avec_recuperation.csv",
        f"Fichiers : {run}",
    ]
    (run / "rst_recuperation.txt").write_text("\n".join(lines), encoding="utf-8")
    hist = pd.DataFrame([{"run": stamp, "retentees": len(todo), "recuperees": len(rec),
                          "restent_echec": len(left), "erreurs_worker": len(worker_errors),
                          "ecart_moyen_xy": ctrl.loc[0, "ecart_moyen_xy"]}])
    hp = out / "run_history.csv"
    hist.to_csv(hp, mode="a", header=not hp.exists(), index=False)

    print("\n".join(lines))
    print(f"\nNouveau CSV : {run / 'asl_landmarks_avec_recuperation.csv'}")


if __name__ == "__main__":
    main()
