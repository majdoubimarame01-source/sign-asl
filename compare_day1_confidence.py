#!/usr/bin/env python3
r"""Compare day1 extraction coverage for three MediaPipe confidence thresholds.

The script compares image detection status only. It does not measure the correctness
of the detected landmarks or the accuracy of a trained letter classifier.

Example:
    python compare_day1_confidence.py --csv-050 path\to\csv050.csv \
        --csv-045 path\to\csv045.csv --csv-040 path\to\csv040.csv \
        --out results\experiments\confidence_comparison
"""
import argparse
from pathlib import Path

import pandas as pd


def read_statuses(csv_path, threshold_label):
    """Read only image keys and statuses to keep memory use low."""
    data = pd.read_csv(
        csv_path,
        usecols=["image", "classe", "statut"],
        dtype={"image": str, "classe": str, "statut": str},
    )
    if data.duplicated(["classe", "image"]).any():
        raise ValueError(f"Duplicate class/image rows in {csv_path}")

    return data.set_index(["classe", "image"])["statut"].sort_index().rename(threshold_label)


def main():
    """Validate matching inputs, calculate coverage, and write comparison reports."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv-050", required=True, help="extraction CSV at threshold 0.50")
    parser.add_argument("--csv-045", required=True, help="extraction CSV at threshold 0.45")
    parser.add_argument("--csv-040", required=True, help="extraction CSV at threshold 0.40")
    parser.add_argument("--out", required=True, help="directory for the comparison outputs")
    args = parser.parse_args()

    # Load the same three fields from each extraction; coordinates are not needed here.
    statuses = {
        "0.50": read_statuses(args.csv_050, "0.50"),
        "0.45": read_statuses(args.csv_045, "0.45"),
        "0.40": read_statuses(args.csv_040, "0.40"),
    }
    reference_index = statuses["0.50"].index
    for threshold, series in statuses.items():
        if not series.index.equals(reference_index):
            raise ValueError(
                f"The image keys for threshold {threshold} do not match threshold 0.50. "
                "Use the same source dataset for all three extractions."
            )

    # Summarize the number and share of images for which MediaPipe found a hand.
    total = len(reference_index)
    summary_rows = []
    for threshold, series in statuses.items():
        detected = int(series.eq("ok").sum())
        summary_rows.append({
            "threshold": float(threshold),
            "images_total": total,
            "images_detected": detected,
            "images_failed": total - detected,
            "detection_rate_pct": round(100 * detected / max(total, 1), 3),
        })
    summary = pd.DataFrame(summary_rows)

    # Add per-class rates and paired changes relative to the 0.50 baseline.
    classes = reference_index.get_level_values("classe").unique()
    by_class = pd.DataFrame(index=classes)
    by_class.index.name = "classe"
    reference = statuses["0.50"]
    for threshold, series in statuses.items():
        total_by_class = series.groupby(level="classe").size()
        detected_by_class = series.eq("ok").groupby(level="classe").sum()
        by_class[f"images_total_{threshold}"] = total_by_class
        by_class[f"images_detected_{threshold}"] = detected_by_class
        by_class[f"detection_rate_pct_{threshold}"] = (100 * detected_by_class / total_by_class).round(3)

        if threshold != "0.50":
            rescued = (~reference.eq("ok") & series.eq("ok")).groupby(level="classe").sum()
            lost = (reference.eq("ok") & ~series.eq("ok")).groupby(level="classe").sum()
            base_rate = 100 * reference.eq("ok").groupby(level="classe").sum() / total_by_class
            current_rate = 100 * detected_by_class / total_by_class
            by_class[f"new_detections_vs_050_{threshold}"] = rescued
            by_class[f"lost_detections_vs_050_{threshold}"] = lost
            by_class[f"rate_change_pp_vs_050_{threshold}"] = (current_rate - base_rate).round(3)

    output = Path(args.out)
    output.mkdir(parents=True, exist_ok=True)
    by_class.reset_index().to_csv(output / "confidence_by_class.csv", index=False)
    summary.to_csv(output / "confidence_summary.csv", index=False)

    # These paired counts show which images changed from fail to ok, or from ok to fail.
    lines = [
        "COMPARAISON DES SEUILS DE DÉTECTION MEDIAIPE",
        f"Images comparées : {total}",
        "",
        summary.to_string(index=False),
        "",
        "Changements par rapport au seuil 0.50 :",
    ]
    base_rate = float(summary.loc[summary["threshold"] == 0.50, "detection_rate_pct"].iloc[0])
    for threshold in ("0.45", "0.40"):
        candidate = statuses[threshold]
        detected_more = int((~reference.eq("ok") & candidate.eq("ok")).sum())
        detected_lost = int((reference.eq("ok") & ~candidate.eq("ok")).sum())
        candidate_rate = float(summary.loc[summary["threshold"] == float(threshold), "detection_rate_pct"].iloc[0])
        lines.append(
            f"  {threshold} : {detected_more} nouveaux succès, {detected_lost} succès perdus, "
            f"variation du taux = {candidate_rate - base_rate:+.3f} points"
        )
    lines.extend([
        "",
        "Interprétation : ces chiffres mesurent la couverture de détection MediaPipe.",
        "Ils ne vérifient pas la précision des landmarks ni la qualité des lettres reconnues.",
        f"Détail par classe : {Path(args.out) / 'confidence_by_class.csv'}",
    ])
    report_path = output / "rst_confidence_comparison.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nRapport : {report_path}")


if __name__ == "__main__":
    main()
