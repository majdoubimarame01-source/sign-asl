"""Comparer la banque DTW mains seules et la variante avec repères du corps."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from train_clean_dynamic_model import _evaluate_holdout


ROOT = Path(__file__).resolve().parent
DEFAULT_REFERENCES = ROOT / "data" / "word_references_body"


def _latest_manifest() -> Path:
    candidates = sorted((ROOT / "results").glob("clean_motion_training_*/extraction_manifest.csv"))
    if not candidates:
        raise FileNotFoundError("Aucun extraction_manifest.csv trouvé dans results/")
    return candidates[-1]


def _score(rows: list[dict], distance_threshold: float, min_margin: float) -> tuple[dict, list[dict]]:
    accepted_rows: list[dict] = []
    scored_rows: list[dict] = []
    for row in rows:
        accepted = float(row["distance"]) <= distance_threshold and float(row["margin"]) >= min_margin
        predicted = row["top1_label"] if accepted else "REJECT"
        scored = {
            **row,
            "distance_threshold": distance_threshold,
            "accepted": accepted,
            "predicted_label": predicted,
        }
        scored_rows.append(scored)
        if accepted:
            accepted_rows.append(scored)

    total = len(scored_rows)
    correct = sum(row["predicted_label"] == row["true_label"] for row in scored_rows)
    selective_correct = sum(row["predicted_label"] == row["true_label"] for row in accepted_rows)
    labels = sorted({row["true_label"] for row in scored_rows})
    f1_by_class: dict[str, float] = {}
    for label in labels:
        tp = sum(row["true_label"] == label and row["predicted_label"] == label for row in scored_rows)
        fp = sum(row["true_label"] != label and row["predicted_label"] == label for row in scored_rows)
        fn = sum(row["true_label"] == label and row["predicted_label"] != label for row in scored_rows)
        f1_by_class[label] = 2 * tp / max(1, 2 * tp + fp + fn)
    metrics = {
        "video_count": total,
        "top1_accuracy_before_rejection": sum(
            row["top1_label"] == row["true_label"] for row in scored_rows
        ) / max(1, total),
        "accuracy_including_rejections": correct / max(1, total),
        "coverage": len(accepted_rows) / max(1, total),
        "accuracy_when_accepted": selective_correct / max(1, len(accepted_rows)),
        "macro_f1_rejections_as_errors": sum(f1_by_class.values()) / max(1, len(f1_by_class)),
        "f1_by_class": f1_by_class,
    }
    return metrics, scored_rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", default=str(DEFAULT_REFERENCES))
    parser.add_argument("--manifest", help="manifest d'extraction; par défaut, le plus récent")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--body-weights", type=float, nargs="+", default=[0.0, 0.5, 1.0, 2.0])
    parser.add_argument("--distance-thresholds", type=float, nargs="+", default=[24.0, 28.0, 32.0, 36.0])
    parser.add_argument("--word-min-margin", type=float, default=0.08)
    args = parser.parse_args()

    references = Path(args.references).resolve()
    manifest = Path(args.manifest).resolve() if args.manifest else _latest_manifest()
    if not references.is_dir():
        raise FileNotFoundError(f"Banque DTW introuvable : {references}")
    if not manifest.is_file():
        raise FileNotFoundError(f"Manifest introuvable : {manifest}")
    if any(weight < 0 for weight in args.body_weights):
        raise ValueError("Les poids du corps doivent être positifs ou nuls")
    if any(value <= 0 for value in args.distance_thresholds):
        raise ValueError("Les seuils de distance doivent être positifs")

    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        valid = [
            {"class": row["class"], "video_id": row["video_id"]}
            for row in csv.DictReader(stream) if row["status"] == "ok"
        ]
    raw_rows, _ = _evaluate_holdout(
        references, valid, args.seed, max(args.distance_thresholds) + 1.0,
        args.word_min_margin, args.body_weights,
    )

    comparisons: dict[str, dict] = {}
    export_rows: list[dict] = []
    for weight in args.body_weights:
        weight_rows = [row for row in raw_rows if float(row["body_weight"]) == weight]
        comparisons[str(weight)] = {}
        for threshold in args.distance_thresholds:
            metrics, scored = _score(weight_rows, threshold, args.word_min_margin)
            comparisons[str(weight)][str(threshold)] = metrics
            export_rows.extend(scored)

    output = ROOT / "results" / f"body_feature_comparison_{datetime.now():%Y%m%d_%H%M%S}"
    output.mkdir(parents=True, exist_ok=False)
    csv_path = output / "comparison_predictions.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(export_rows[0]))
        writer.writeheader()
        writer.writerows(export_rows)
    report = {
        "references": str(references),
        "manifest": str(manifest),
        "split": f"stratified video holdout, seed={args.seed}, 25% test",
        "videos": len(valid),
        "classes": len({row["class"] for row in valid}),
        "body_weights": args.body_weights,
        "distance_thresholds": args.distance_thresholds,
        "min_margin": args.word_min_margin,
        "comparisons": comparisons,
        "caution": "Les poids et seuils doivent être choisis sur validation, puis confirmés sur des signataires/vidéos jamais vus. Ce balayage sur le holdout sert à comparer les variantes, pas à annoncer un score final non biaisé.",
        "predictions_csv": str(csv_path),
    }
    summary_path = output / "summary.json"
    summary_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Rapport : {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
