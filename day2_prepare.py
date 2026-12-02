#!/usr/bin/env python3
"""
Étape 2 : nettoyer les landmarks, répartir les blocs entre train / validation / test
et conserver une trace explicite de chaque suppression.

Entree : results/experiments/01_extraction/asl_landmarks_features.csv (sortie de day1_check.py)
Images (optionnel) : --img_dir = dossier asl_alphabet_train (LECTURE SEULE, jamais modifie)

Etapes :
  1. retirer les échecs MediaPipe et les coordonnées non finies ;
  2. retirer les lignes répétées pour une même image et une même classe ;
  3. retirer les quasi-doublons de landmarks, comparés dans chaque classe ;
  4. attribuer les images à des blocs de noms de fichiers, puis répartir les blocs
     entre train/validation/test (65/15/20 % par défaut), sans couper un bloc.

Le contrôle des quasi-doublons compare les coordonnées MediaPipe, pas les pixels des
images. Les blocs de noms de fichiers sont une approximation des groupes source ; ils
ne garantissent pas une séparation par personne.

Sorties dans --out (defaut results/experiments/02_preparation_original) :
  run_history.csv                     une ligne par run
  runs\\<date_heure>\\
      rst_step2.txt                  resume lisible
      removed_rows.csv               chaque ligne retiree : image, lettre, raison, reference
      landmarks_clean.csv            donnees propres de ce run
      images/                              copies facultatives avec --copy-images

Usage :
    python day2_prepare.py --img_dir "data/raw/ASL_Alphabet_Dataset/asl_alphabet_train"
"""
import argparse
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from asl_pipeline.data import COORD_COLS, make_groups, natural_key, sort_rows, split_by_group


def remove_failures(df, removed):
    """Écarter les lignes échouées ou dont une coordonnée est NaN/infini.

    Chaque ligne supprimée est ajoutée à ``removed`` afin que le nettoyage reste
    auditable dans le fichier ``removed_rows.csv``.
    """
    coordinates = df[COORD_COLS].to_numpy(dtype=np.float64)
    bad = ~np.isfinite(coordinates).all(axis=1)
    if "statut" in df.columns:
        bad |= df["statut"].eq("fail")
    for _, r in df[bad].iterrows():
        reason = r["raison_echec"] if isinstance(r.get("raison_echec"), str) else "echec_detection"
        if not reason.strip():
            reason = "coordonnees_non_finies"
        removed.append((r["image"], r["classe"], reason, ""))
    return df[~bad].reset_index(drop=True)


def remove_exact_duplicates(df, removed):
    """Garder une seule ligne par couple (nom d'image, classe)."""
    dup = df.duplicated(subset=["image", "classe"], keep="first")
    for _, r in df[dup].iterrows():
        removed.append((r["image"], r["classe"], "doublon_exact", ""))
    return df[~dup].reset_index(drop=True)


def remove_near_duplicates(df, eps, removed):
    """Filtrer les landmarks proches d'un voisin gardé dans la même classe.

    La comparaison utilise le maximum des écarts absolus entre les 63 valeurs et
    l'image gardée la plus récente dans l'ordre naturel des noms. C'est un filtre
    déterministe de redondance des coordonnées, pas une mesure de similarité visuelle.
    """
    X = df[COORD_COLS].to_numpy(np.float32)
    keep = np.ones(len(df), dtype=bool)
    for cls, sub in df.groupby("classe", sort=False):
        order = sorted(sub.index, key=lambda i: natural_key(str(df.at[i, "image"])))
        last = None
        for i in order:
            if last is not None and np.max(np.abs(X[i] - X[last])) < eps:
                keep[i] = False
                removed.append((df.at[i, "image"], cls, f"quasi_identique(eps={eps})",
                                df.at[last, "image"]))
            else:
                last = i
    return df[keep].reset_index(drop=True)


def assign_source_blocks(clean_rows, all_rows, source_dir=None, n_blocks=20):
    """Attribuer les identifiants de bloc d'après toutes les images sources.

    Les échecs participent à la construction des blocs pour ne pas décaler les
    identifiants des images valides. Seules les lignes propres recevront ensuite
    une étiquette train/val/test.
    """
    source_rows = all_rows[["classe", "image"]].drop_duplicates().reset_index(drop=True)
    source_groups = make_groups(source_rows, n_blocks=n_blocks, source_dir=source_dir)
    group_by_key = dict(zip(zip(source_rows["classe"], source_rows["image"]), source_groups))
    keys = zip(clean_rows["classe"], clean_rows["image"])
    try:
        return np.array([group_by_key[key] for key in keys], dtype=object)
    except KeyError as exc:
        raise ValueError(f"A cleaned image is missing from the source rows: {exc.args[0]}") from exc


def copy_images(rows, img_dir, dest_root, sub_of):
    """Copier facultativement des originaux sans modifier le dossier source."""
    copied = missing = 0
    for _, r in rows.iterrows():
        src = Path(img_dir) / str(r["classe"]) / str(r["image"])
        if not src.exists():
            missing += 1
            continue
        dst_dir = dest_root / str(r["classe"]) / sub_of(r)
        dst_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy(src, dst_dir / str(r["image"]))
        copied += 1
    return copied, missing


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="results/experiments/01_extraction/asl_landmarks_features.csv")
    ap.add_argument("--out", default="results/experiments/02_preparation_original")
    ap.add_argument("--eps", type=float, default=0.01, help="seuil de quasi-doublon")
    ap.add_argument("--img_dir", default=None, help="dossier des images originales (lecture seule)")
    ap.add_argument("--copy-images", action="store_true",
                    help="copier les images gardees/retirees dans le run (volumineux; desactive par defaut)")
    a = ap.parse_args()

    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    out = Path(a.out)
    run = out / "runs" / stamp
    run.mkdir(parents=True, exist_ok=True)

    # Conserver le CSV original intact : les opérations suivantes produisent de
    # nouveaux tableaux et un journal des lignes rejetées.
    raw = pd.read_csv(a.csv, low_memory=False)
    removed = []

    # Nettoyage séquentiel : l'ordre est important pour attribuer une raison unique
    # à chaque ligne rejetée et compter précisément l'effet de chaque filtre.
    df1 = remove_failures(raw, removed)
    df2 = remove_exact_duplicates(df1, removed)
    df3 = remove_near_duplicates(df2, a.eps, removed)
    df3 = sort_rows(df3)
    if df3.empty:
        raise ValueError("No valid landmark rows remain after cleaning; check the input CSV and detection results.")

    # Les blocs sont construits à partir de toutes les sources, puis appliqués aux
    # lignes valides : une image en échec ne peut donc jamais entrer dans le modèle.
    df = df3.copy()
    source_root = None
    if a.img_dir:
        source_root = Path(a.img_dir)
        if not source_root.is_dir():
            raise FileNotFoundError(f"Image source directory not found: {source_root}")
    df["_g"] = assign_source_blocks(df, raw, source_dir=source_root)
    df["split"] = split_by_group(df)
    leak = int((df.groupby("_g")["split"].nunique() > 1).sum())
    all_classes = sorted(raw["classe"].dropna().astype(str).unique())
    absent_by_split = {
        split_name: [c for c in all_classes if not ((df.classe.astype(str) == c) & (df.split == split_name)).any()]
        for split_name in ("train", "val", "test")
    }
    decoupage_ok = leak == 0 and not any(absent_by_split.values())

    # Comparer les effectifs à chaque étape, classe par classe, pour repérer
    # d'éventuels déséquilibres introduits par le nettoyage.
    per = pd.DataFrame({
        "lues": raw.classe.value_counts(),
        "apres_echecs": df1.classe.value_counts(),
        "apres_doublons_exacts": df2.classe.value_counts(),
        "apres_quasi_doublons": df3.classe.value_counts(),
    }).fillna(0).astype(int).sort_index()
    per["retirees_echecs"] = per.lues - per.apres_echecs
    per["retirees_doublons"] = per.apres_echecs - per.apres_doublons_exacts
    per["retirees_quasi"] = per.apres_doublons_exacts - per.apres_quasi_doublons
    split_counts = df.groupby(["split", "classe"]).size().unstack(fill_value=0)
    per = per.join(split_counts.T.add_prefix("n_"), how="left").fillna(0).astype(int)
    per.index.name = "classe"

    # Sauvegarder les données retenues et le registre des suppressions du run.
    clean = df.rename(columns={"_g": "block_id"})
    clean.to_csv(run / "landmarks_clean.csv", index=False)
    rem = pd.DataFrame(removed, columns=["image", "classe", "raison", "reference"])
    rem["type"] = rem["raison"].str.split("(").str[0]
    rem.to_csv(run / "removed_rows.csv", index=False)

    # Les originaux ne sont copiés que si l'utilisateur demande explicitement
    # des exemples pour contrôler visuellement le nettoyage.
    block_basis = "toutes les images sources" if source_root else "toutes les lignes du CSV, echecs inclus"
    img_line = "Images : non copiees (utiliser --copy-images pour creer des copies de controle)"
    if a.copy_images:
        if source_root is None:
            raise ValueError("--copy-images requires a valid --img_dir")
        c_k, m_k = copy_images(clean, source_root, run / "images" / "gardees", lambda r: "")
        c_r, m_r = copy_images(rem, source_root, run / "images" / "retirees", lambda r: r["type"])
        img_line = (f"Images gardees copiees : {c_k}  (introuvables : {m_k})\n"
                    f"Images retirees copiees : {c_r}  (introuvables : {m_r})")

    # Le rapport texte donne un résumé lisible ; les CSV ci-dessus gardent le détail.
    lines = [
        f"RESULTATS ETAPE 2 - run {stamp}",
        f"Source CSV : {a.csv}",
        "",
        "1. Nettoyage, dans l'ordre",
        f"   lignes lues                   : {len(raw)}",
        f"   retirees : echecs MediaPipe    : {len(raw) - len(df1)}",
        f"   retirees : doublons exacts     : {len(df1) - len(df2)}",
        f"   retirees : quasi-doublons      : {len(df2) - len(df3)}  (eps = {a.eps})",
        f"   lignes gardees                : {len(df3)}",
        "",
        "2. Decoupage par blocs (~20 blocs par lettre, tirage aleatoire a graine fixe)",
        f"   base des blocs                     : {block_basis}",
        "   note                               : les blocs de noms de fichiers restent une approximation des sessions",
        f"   blocs dans 2 parties (doit etre 0) : {leak}",
        f"   classes absentes du train           : {absent_by_split['train'] or 'aucune'}",
        f"   classes absentes de la validation   : {absent_by_split['val'] or 'aucune'}",
        f"   classes absentes du test            : {absent_by_split['test'] or 'aucune'}",
        f"   VERIFICATION : {'OK' if decoupage_ok else 'A CORRIGER'}",
        "",
        "3. Avant / apres, par lettre",
        per.to_string(),
        "",
        f"4. {img_line}",
        "",
        f"Fichiers : {run}",
    ]
    (run / "rst_step2.txt").write_text("\n".join(lines), encoding="utf-8")

    hist = pd.DataFrame([{
        "run": stamp, "lignes_lues": len(raw), "retirees_echecs": len(raw) - len(df1),
        "retirees_doublons_exacts": len(df1) - len(df2),
        "retirees_quasi_doublons": len(df2) - len(df3), "lignes_gardees": len(df3),
        "decoupage_ok": decoupage_ok}])
    hist_path = out / "run_history.csv"
    hist.to_csv(hist_path, mode="a", header=not hist_path.exists(), index=False)

    print("\n".join(lines))
    print(f"\nDonnees pour l'entrainement : {run / 'landmarks_clean.csv'}")
    print(f"Dossier de ce run           : {run}")


if __name__ == "__main__":
    main()
