#!/usr/bin/env python3
"""
Comparer deux MLP sur les mêmes ensembles de validation et de test.

A entraîne le modèle sur les détections originales des blocs d'entraînement. B utilise
les mêmes données originales et ajoute les landmarks récupérés dans les blocs permis.
Les blocs de validation et de test sont exclus des deux entraînements. La différence
entre les métriques estime l'effet de l'ajout des données récupérées pour ce split.

Entrees :
  --ref  results/baseline/02_preparation_original/runs/2026-11-16_12-29-35/landmarks_clean.csv
  --new  results/baseline/05_recovery/runs/2026-11-14_02-08-01/asl_landmarks_avec_recuperation.csv

Sorties dans results/experiments/06_recovery_comparison/runs/<date_heure>/ :
  rst_comparaison.txt       resume lisible
  recall_par_lettre.csv     rappel par lettre, experience A et B, avec l'ecart
  confusions_cles.csv       erreurs entre paires suspectes (J->I, C->O, N->M...)
  run_history.csv           une ligne par run (historique)

Les images des blocs de test et de validation sont entierement exclues des deux
entrainements, y compris les images recuperees qui avaient echoue a la premiere passe.
Les blocs sont bases sur l'ordre naturel des noms de fichiers et restent une approximation
des sessions tant que le dataset ne fournit pas d'identifiant de session/personne.

Usage :
    python day6_comparaison.py --ref results/baseline/02_preparation_original/runs/2026-11-16_12-29-35/landmarks_clean.csv --new results/baseline/05_recovery/runs/2026-11-14_02-08-01/asl_landmarks_avec_recuperation.csv
"""
import argparse
import copy
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.preprocessing import LabelEncoder

from asl_pipeline.data import COORD_COLS, make_groups, sort_rows
from asl_pipeline.modeling import build_mlp, normalize_hands
PAIRS = [("J", "I"), ("C", "O"), ("N", "M"), ("R", "U"), ("N", "Q"), ("P", "Q"), ("V", "K"), ("D", "Z")]


def train_mlp(Xtr, ytr, Xva, yva, Xte, n_cls, device, epochs=40, patience=6, batch=512, seed=0):
    """Réentraîner le MLP avec les paramètres de Day 3 et prédire le test commun.

    La meilleure époque est choisie selon la validation ; le test ne sert qu'à
    l'évaluation finale, dans les deux branches A et B.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    if device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    model = build_mlp(n_cls).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    best_acc, best_ep, best_state = -1.0, 0, None
    n = len(Xtr)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        for s in range(0, n, batch):
            b = perm[s:s + batch]
            if len(b) < 2:
                continue
            opt.zero_grad(set_to_none=True)
            loss_fn(model(Xtr[b]), ytr[b]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            acc = (model(Xva).argmax(1) == yva).float().mean().item()
        if acc > best_acc:
            best_acc, best_ep = acc, ep
            best_state = copy.deepcopy(model.state_dict())
        if ep - best_ep >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(Xte).argmax(1).cpu().numpy()
    return pred, best_acc, best_ep


def build_comparison_masks(ref, source, n_blocks=20):
    """Construire les masques A/B et réserver les blocs de validation et de test.

    ``source`` doit contenir toutes les lignes source, y compris les échecs. Ainsi,
    chaque récupération hérite du bloc de son fichier original ; une image d'un bloc
    réservé ne peut pas se glisser dans l'entraînement.
    """
    required = {"image", "classe", "statut", "methode"}
    missing_columns = required.difference(source.columns)
    if missing_columns:
        raise ValueError(f"The recovery CSV is missing columns: {sorted(missing_columns)}")
    if source.duplicated(["classe", "image"]).any():
        raise ValueError("The recovery CSV contains duplicate (classe, image) keys")

    # Reconstruire les mêmes blocs à partir de toutes les images avant de filtrer
    # les statuts : les fichiers maintenant récupérés gardent leur groupe d'origine.
    source = sort_rows(source.copy())
    source["block_id"] = make_groups(source, n_blocks=n_blocks)
    block_by_key = dict(zip(zip(source["classe"], source["image"]), source["block_id"]))

    test_ref = ref.loc[ref["split"].eq("test")]
    val_ref = ref.loc[ref["split"].eq("val")]
    test_keys = set(zip(test_ref["classe"], test_ref["image"]))
    val_keys = set(zip(val_ref["classe"], val_ref["image"]))
    source_keys = set(block_by_key)
    missing_ref_keys = (test_keys | val_keys) - source_keys
    if missing_ref_keys:
        sample = sorted(missing_ref_keys)[:5]
        raise ValueError(f"Reference test/validation images are missing from recovery CSV: {sample}")

    if "block_id" in ref.columns and ref["block_id"].notna().all():
        test_blocks = set(test_ref["block_id"].astype(str))
        val_blocks = set(val_ref["block_id"].astype(str))
        for _, row in pd.concat([test_ref, val_ref]).iterrows():
            key = (row["classe"], row["image"])
            if str(row["block_id"]) != str(block_by_key[key]):
                raise ValueError(
                    "Reference block_id values do not match blocks reconstructed from the full recovery CSV. "
                    "Regenerate the reference split with the current day2_prepare.py."
                )
        block_basis = "block_id persiste dans le CSV de reference"
    else:
        test_blocks = {block_by_key[key] for key in test_keys}
        val_blocks = {block_by_key[key] for key in val_keys}
        block_basis = "blocs reconstruits depuis toutes les lignes du CSV source"

    # Les lignes échouées participent au calcul des groupes mais jamais au modèle.
    available = source.loc[source["statut"].eq("ok")].copy()
    available = sort_rows(available)
    keys = list(zip(available["classe"], available["image"]))
    available_keys = set(keys)
    missing_ok = (test_keys | val_keys) - available_keys
    if missing_ok:
        sample = sorted(missing_ok)[:5]
        raise ValueError(f"Reference test/validation images are no longer marked as detected: {sample}")
    test_mask = np.array([key in test_keys for key in keys], dtype=bool)
    val_mask = np.array([key in val_keys for key in keys], dtype=bool)
    original = available["methode"].eq("original").to_numpy()
    block_ids = available["block_id"].astype(str).to_numpy()

    test_blocks = {str(block) for block in test_blocks}
    val_blocks = {str(block) for block in val_blocks}
    test_block_mask = np.isin(block_ids, list(test_blocks))
    reserved_mask = np.isin(block_ids, list(test_blocks | val_blocks))
    # Les blocs test/validation sont retirés des deux entraînements. A conserve
    # les originales seulement ; B ajoute les lignes récupérées hors blocs réservés.
    validation_mask = val_mask & original & ~test_block_mask
    train_original = original & ~reserved_mask
    train_with_recovered = ~reserved_mask

    if not test_mask.any() or not validation_mask.any():
        raise ValueError("The comparison needs non-empty test and validation sets")
    labels = set(available["classe"].astype(str))
    for label in labels:
        label_mask = available["classe"].astype(str).eq(label).to_numpy()
        if not (test_mask & label_mask).any():
            raise ValueError(f"The reference test set has no available images for class {label!r}")
        if not (validation_mask & label_mask).any():
            raise ValueError(f"The validation set has no usable images for class {label!r}")
        if not (train_original & label_mask).any():
            raise ValueError(f"The original-only training split is empty for class {label!r}")

    recovered_excluded = int((~original & reserved_mask).sum())
    return available, test_mask, validation_mask, train_original, train_with_recovered, {
        "test_blocks": len(test_blocks),
        "validation_blocks": len(val_blocks - test_blocks),
        "recovered_excluded_from_reserved_blocks": recovered_excluded,
        "block_basis": block_basis,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--out", default="results/experiments/06_recovery_comparison")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run = Path(a.out) / "runs" / stamp
    run.mkdir(parents=True, exist_ok=True)

    # 1) Charger le split de référence et le CSV complet, nécessaire pour attribuer
    # un bloc même aux images qui n'avaient pas été détectées dans Day 1.
    ref = pd.read_csv(a.ref, low_memory=False)
    required_ref = {"image", "classe", "split"}
    if not required_ref.issubset(ref.columns):
        raise ValueError(f"Reference CSV must contain columns: {sorted(required_ref)}")
    source = pd.read_csv(a.new, low_memory=False)
    new, te, va, tr_A, tr_B, split_info = build_comparison_masks(ref, source)

    # Préparer une représentation commune : classes, landmarks normalisés et masques
    # identiques pour l'évaluation des expériences A et B.
    le = LabelEncoder().fit(new["classe"])
    y = le.transform(new["classe"])
    labels = list(le.classes_)
    n_cls = len(labels)
    pts = new[COORD_COLS].to_numpy(np.float32).reshape(-1, 21, 3)
    X = normalize_hands(pts, (new["label_main"] == "Left").to_numpy())

    # Réentraîner séparément A et B avec la même graine et le même test réservé.
    results, lines = {}, []
    for name, tr in [("A_originales", tr_A), ("B_originales_plus_recuperees", tr_B)]:
        mean, std = X[tr].mean(0), X[tr].std(0) + 1e-6
        Xs = torch.tensor((X - mean) / std, dtype=torch.float32, device=device)
        yt = torch.tensor(y, dtype=torch.long, device=device)

        def sub(m):
            return torch.tensor(m, device=device)

        t0 = time.time()
        pred, val_acc, ep = train_mlp(Xs[sub(tr)], yt[sub(tr)], Xs[sub(va)], yt[sub(va)],
                                      Xs[sub(te)], n_cls, device, seed=a.seed)
        yte = y[te]
        acc = accuracy_score(yte, pred)
        f1 = f1_score(yte, pred, average="macro")
        rep = classification_report(yte, pred, target_names=labels, output_dict=True, zero_division=0)
        cm = confusion_matrix(yte, pred, labels=range(n_cls))
        results[name] = {"n_train": int(tr.sum()), "acc": acc, "f1": f1, "ep": ep,
                         "rep": rep, "cm": cm}
        lines.append(f"{name:30s} train {tr.sum():7d} | test accuracy {acc:.4f} | macro-F1 {f1:.4f} "
                     f"| meilleure epoque {ep} ({time.time() - t0:.0f}s)")

    # 3) Compléter les métriques globales par le rappel de chaque classe et les
    # confusions qui intéressent particulièrement l'alphabet des mains.
    A, B = results["A_originales"], results["B_originales_plus_recuperees"]
    rec = pd.DataFrame({
        "classe": labels,
        "rappel_A": [A["rep"][c]["recall"] for c in labels],
        "rappel_B": [B["rep"][c]["recall"] for c in labels],
        "support_test": [int(A["rep"][c]["support"]) for c in labels]})
    rec["ecart_B_moins_A"] = rec["rappel_B"] - rec["rappel_A"]
    rec = rec.round(4)
    rec.to_csv(run / "recall_par_lettre.csv", index=False)

    ci = {c: i for i, c in enumerate(labels)}
    cl = []
    for v, p in PAIRS:
        if v in ci and p in ci:
            cl.append({"vraie": v, "predite": p,
                       "erreurs_A": int(A["cm"][ci[v], ci[p]]), "erreurs_B": int(B["cm"][ci[v], ci[p]])})
    cl_df = pd.DataFrame(cl)
    cl_df.to_csv(run / "confusions_cles.csv", index=False)

    txt = [
        f"COMPARAISON A/B - run {stamp}",
        f"Reference (test et validation identiques) : {a.ref}",
        f"Donnees : {a.new}",
        f"Test : {int(te.sum())} images (identiques dans A et B)  |  validation : {int(va.sum())} originales",
        f"Blocs exclus de l'entrainement : test {split_info['test_blocks']} | validation {split_info['validation_blocks']}",
        f"Images recuperees retirees des blocs reserves : {split_info['recovered_excluded_from_reserved_blocks']}",
        f"Base de reconstruction des blocs : {split_info['block_basis']}",
        f"Appareil : {device}",
        "",
        *lines,
        "",
        f"Ecart d'accuracy B - A : {B['acc'] - A['acc']:+.4f}",
        "",
        "Rappel par lettre (test identique) :",
        rec.to_string(index=False),
        "",
        "Erreurs sur les paires suspectes :",
        cl_df.to_string(index=False),
        "",
        "Lecture : l'ecart A/B mesure l'effet des images recuperees sur ce test commun et cette graine.",
        "Examiner aussi le macro-F1 et les rappels par lettre; confirmer sur plusieurs graines et participants avant generalisation.",
        f"Fichiers : {run}",
    ]
    (run / "rst_comparaison.txt").write_text("\n".join(txt), encoding="utf-8")
    hist = pd.DataFrame([{"run": stamp, "acc_A": round(A["acc"], 4), "acc_B": round(B["acc"], 4),
                          "f1_A": round(A["f1"], 4), "f1_B": round(B["f1"], 4),
                          "n_train_A": A["n_train"], "n_train_B": B["n_train"], "n_test": int(te.sum())}])
    hp = Path(a.out) / "run_history.csv"
    hist.to_csv(hp, mode="a", header=not hp.exists(), index=False)
    print("\n".join(txt))


if __name__ == "__main__":
    main()
