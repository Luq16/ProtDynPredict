#!/usr/bin/env python3
"""Regenerate the calibration figures with the corrected Platt procedure.

Reruns only the calibration experiment of 13_improved_model.py -- now fitting
the sigmoid on inner out-of-fold predictions rather than on the base model's
own training rows -- and rewrites the two calibration figures and the
calibration section of the two model-improvement reports.

The Optuna search and the saved model bundles are deliberately left alone, so
the published Stage 1 AUC of 0.7088 and Stage 2 AUC of 0.7533 cannot move.
The calibration experiment uses the default hyperparameters, exactly as the
published experiment did, so the before/after pair stays comparable with it;
25_calibration_recheck.py covers the tuned models as well.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss

sys.path.insert(0, str(Path(__file__).resolve().parent))
_m = __import__("13_improved_model")

BASE = Path(__file__).resolve().parent.parent
STAGES = {
    1: {"fig": "calibration_improved.png",
        "comparison_fig": "model_comparison.png",
        "report": "model_improvement_report.md"},
    2: {"fig": "calibration_improved_stage2.png",
        "comparison_fig": "model_comparison_stage2.png",
        "report": "model_improvement_stage2_report.md"},
}

ROW = re.compile(r"^\| (?P<name>[^|]+?) \| (?P<auc>[0-9.]+) \| "
                 r"(?P<mean>[0-9.]+)\+/-(?P<std>[0-9.]+) \| "
                 r"(?P<f1>[0-9.]+) \| (?P<mcc>[0-9.]+) \| "
                 r"(?P<brier>[0-9.]+) \|", re.M)


def _rebuild_comparison_figure(report_path: Path, out_path: Path) -> None:
    """Redraw the model-comparison chart from the report's own table.

    Reading the table rather than rerunning every variant keeps the Optuna
    search, and therefore the published tuned AUCs, untouched; only the
    calibrated bar has changed and the report is already the record of the
    rest.
    """
    section = report_path.read_text().split("## 2. Model Comparison")[1]
    section = section.split("## 3.")[0]
    results = [{"name": m.group("name").strip(),
                "overall_auc": float(m.group("auc")),
                "mean_auc": float(m.group("mean")),
                "std_auc": float(m.group("std")),
                "brier": float(m.group("brier"))}
               for m in ROW.finditer(section)]
    if not results:
        print(f"  WARNING: no table rows parsed from {report_path}; "
              f"{out_path.name} left as it was")
        return
    _m.plot_model_comparison(results, out_path)
    print(f"  wrote {out_path} ({len(results)} variants from the report table)")


def regenerate(stage: int, dataset: str = "ucec") -> dict:
    cfg = STAGES[stage]
    print(f"\n{'=' * 70}\n  Stage {stage} calibration\n{'=' * 70}")

    X_all, X_seq, X_nonseq, y, all_features, seq_cols, nonseq_cols, _ = _m.load_data(
        BASE / "data" / dataset / "processed" / "feature_matrix_train.csv",
        stage=stage)
    groups = _m._build_groups(X_all, all_features)
    splits = _m._get_cv_splits(groups, y, _m.N_FOLDS, _m.RANDOM_STATE)

    scale_pos = float(np.sum(y == 0) / max(np.sum(y == 1), 1))
    params = dict(max_depth=5, learning_rate=0.1, n_estimators=300,
                  subsample=0.8, colsample_bytree=0.8,
                  scale_pos_weight=scale_pos,
                  objective="binary:logistic", eval_metric="auc",
                  random_state=_m.RANDOM_STATE, n_jobs=-1, verbosity=0)

    cal = _m.calibrate_and_evaluate(
        X_nonseq, y, params, splits,
        f"Stage {stage} non-sequence (calibrated)", groups=groups)

    uncal = {"y_true": cal["y_true"], "y_proba": cal["y_proba_uncal"]}
    fig_path = BASE / "results" / dataset / "figures" / cfg["fig"]
    _m.plot_calibration_comparison(uncal, cal, fig_path)
    print(f"  wrote {fig_path}")

    b_un = brier_score_loss(cal["y_true"], cal["y_proba_uncal"])
    b_cal = brier_score_loss(cal["y_true"], cal["y_proba"])
    const = float(np.mean((cal["y_true"].mean() - cal["y_true"]) ** 2))

    rpt = BASE / "results" / dataset / "reports" / cfg["report"]
    if rpt.exists():
        text = rpt.read_text()
        text = re.sub(r"(- \*\*Brier \(uncalibrated\)\*\*: )[0-9.]+",
                      rf"\g<1>{b_un:.4f}", text)
        text = re.sub(r"(- \*\*Brier \(calibrated\)\*\*: )[0-9.]+",
                      rf"\g<1>{b_cal:.4f}", text)
        text = re.sub(r"(- \*\*Improvement\*\*: )[+-]?[0-9.]+",
                      rf"\g<1>{b_un - b_cal:+.4f}", text)
        text = text.replace(
            "- Platt calibration trains on the full training fold; sigmoid is "
            "fit on a nested 20% held-out",
            "- Platt calibration trains the base model on the full training "
            "fold; the sigmoid is fit on inner\n  out-of-fold predictions "
            "spanning that fold, grouped by protein family, so no calibration "
            "target\n  is an in-sample prediction")
        # The calibrated row of the model-comparison table also moves: a
        # different probability mapping shifts F1 and MCC at the 0.5
        # threshold, even though the ranking (and so AUC) is unchanged.
        row = re.compile(
            r"^(\| [^|]*\(calibrated\) \| )[0-9.]+( \| )[0-9.+/\-]+"
            r"( \| )[0-9.]+( \| )[0-9.]+( \| )[0-9.]+( \|)", re.M)

        def _row(m):
            return (f"{m.group(1)}{cal['overall_auc']:.4f}{m.group(2)}"
                    f"{cal['mean_auc']:.4f}+/-{cal['std_auc']:.4f}"
                    f"{m.group(3)}{cal['overall_f1']:.3f}"
                    f"{m.group(4)}{cal['overall_mcc']:.3f}"
                    f"{m.group(5)}{b_cal:.4f}{m.group(6)}")

        text, n_row = row.subn(_row, text)
        rpt.write_text(text)
        print(f"  updated {rpt} (comparison row rewritten: {n_row})")

        _rebuild_comparison_figure(rpt, BASE / "results" / dataset / "figures"
                                   / cfg["comparison_fig"])

    print(f"  Brier {b_un:.4f} -> {b_cal:.4f} "
          f"({b_un - b_cal:+.4f}); constant predictor {const:.4f}")
    return {"stage": stage, "uncal": b_un, "cal": b_cal, "constant": const,
            "auc": cal["overall_auc"]}


def main():
    rows = [regenerate(s) for s in (1, 2)]
    print(f"\n{'=' * 70}\n  Summary (default hyperparameters, as published)\n{'=' * 70}")
    print(f"  {'stage':<8}{'uncal':>9}{'calibrated':>13}{'change':>10}"
          f"{'constant':>11}{'AUC':>9}")
    for r in rows:
        print(f"  {r['stage']:<8}{r['uncal']:>9.4f}{r['cal']:>13.4f}"
              f"{r['cal'] - r['uncal']:>+10.4f}{r['constant']:>11.4f}"
              f"{r['auc']:>9.4f}")


if __name__ == "__main__":
    main()
