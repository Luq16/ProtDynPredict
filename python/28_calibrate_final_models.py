#!/usr/bin/env python3
"""Calibrate the final models under their own training protocol.

25_calibration_recheck.py reproduces the published calibration experiment,
which trains the base model on the full training fold with no early stopping.
The final models reported in the manuscript are not trained that way: they use
the tuned hyperparameters with nested early stopping, and their Brier scores
(0.2103 for Stage 1, 0.2004 for Stage 2) come from that protocol. This script
calibrates those models, so the numbers quoted in the Discussion are the ones
being corrected.

Protocol, matching cv_evaluate_xgb exactly:

  * same outer splits from _build_groups / _get_cv_splits
  * tuned hyperparameters from the saved model bundle, in the bundle's own
    feature order
  * _nested_early_stop_split carves a 15% early-stopping holdout out of each
    training fold; the base model fits the remainder with early_stopping_rounds
    of 50 against that holdout

The Platt sigmoid is fitted on inner out-of-fold predictions spanning the
training fold, each inner model trained under the same nested early-stopping
rule, so no calibration target is an in-sample prediction and the calibrator
never sees the evaluation fold.

AUC is reported two ways, because they behave differently:

  within-fold  the mean over folds. A sigmoid is monotone, so this cannot
               change, and it does not.
  pooled       computed over the concatenated held-out predictions. Each fold
               fits its OWN sigmoid, so the maps differ between folds and the
               relative order of predictions from different folds can change.
               Pooled AUC therefore moves slightly even though no fold's
               internal ranking does.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
_m = __import__("13_improved_model")

BASE = Path(__file__).resolve().parent.parent
N_INNER = 5


def _fit_with_early_stopping(X, y, idx, params, fold):
    """Fit one model exactly as cv_evaluate_xgb does."""
    base_idx, es_idx = _m._nested_early_stop_split(idx, y, fold)
    p = {k: v for k, v in params.items() if k != "early_stopping_rounds"}
    clf = xgb.XGBClassifier(**p, early_stopping_rounds=50)
    clf.fit(X[base_idx], y[base_idx],
            eval_set=[(X[es_idx], y[es_idx])], verbose=False)
    return clf


def run(X, y, groups, params, splits):
    fold_u, fold_c, slopes = [], [], []
    pooled_y, pooled_u, pooled_c = [], [], []

    for fold, (train_idx, val_idx) in enumerate(splits):
        base = _fit_with_early_stopping(X, y, train_idx, params, fold)
        p_val = base.predict_proba(X[val_idx])[:, 1]

        # Inner out-of-fold predictions over the training fold, each inner
        # model early-stopped on its own nested holdout.
        g_tr = groups[train_idx]
        if len(np.unique(g_tr)) >= N_INNER * 2:
            inner = list(GroupKFold(N_INNER).split(
                X[train_idx], y[train_idx], g_tr))
        else:
            inner = list(StratifiedKFold(
                N_INNER, shuffle=True,
                random_state=_m.RANDOM_STATE + fold).split(
                    X[train_idx], y[train_idx]))

        oof = np.full(len(train_idx), np.nan)
        for k, (a, b) in enumerate(inner):
            if len(np.unique(y[train_idx][a])) < 2:
                continue
            clf = _fit_with_early_stopping(
                X, y, train_idx[a], params, fold * 100 + k)
            oof[b] = clf.predict_proba(X[train_idx[b]])[:, 1]
        if np.isnan(oof).any():
            raise RuntimeError("inner folds left training rows unscored")

        lr = LogisticRegression(max_iter=1000)
        lr.fit(oof.reshape(-1, 1), y[train_idx])
        p_cal = lr.predict_proba(p_val.reshape(-1, 1))[:, 1]
        slopes.append(float(lr.coef_[0][0]))

        fold_u.append(roc_auc_score(y[val_idx], p_val))
        fold_c.append(roc_auc_score(y[val_idx], p_cal))
        pooled_y.append(y[val_idx])
        pooled_u.append(p_val)
        pooled_c.append(p_cal)
        print(f"    fold {fold + 1}/{len(splits)}: "
              f"Brier {brier_score_loss(y[val_idx], p_val):.4f} -> "
              f"{brier_score_loss(y[val_idx], p_cal):.4f}", flush=True)

    yt = np.concatenate(pooled_y)
    pu = np.concatenate(pooled_u)
    pc = np.concatenate(pooled_c)
    return {
        "n": int(len(yt)),
        "base_rate": float(yt.mean()),
        "constant_brier": float(np.mean((yt.mean() - yt) ** 2)),
        "brier_uncal": float(brier_score_loss(yt, pu)),
        "brier_cal": float(brier_score_loss(yt, pc)),
        "log_loss_uncal": float(log_loss(yt, np.clip(pu, 1e-7, 1 - 1e-7))),
        "log_loss_cal": float(log_loss(yt, np.clip(pc, 1e-7, 1 - 1e-7))),
        "auc_pooled_uncal": float(roc_auc_score(yt, pu)),
        "auc_pooled_cal": float(roc_auc_score(yt, pc)),
        "auc_withinfold_uncal": float(np.mean(fold_u)),
        "auc_withinfold_cal": float(np.mean(fold_c)),
        "fold_auc_uncal": [round(a, 6) for a in fold_u],
        "fold_auc_cal": [round(a, 6) for a in fold_c],
        "fold_brier_improved": int(sum(
            1 for i in range(len(splits))
            if brier_score_loss(pooled_y[i], pooled_c[i])
            < brier_score_loss(pooled_y[i], pooled_u[i]))),
        "n_folds": len(splits),
        "sigmoid_slopes": [round(s, 4) for s in slopes],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="ucec")
    args = ap.parse_args()

    out = {}
    for stage in (1, 2):
        print(f"\n--- Stage {stage}: final model protocol "
              f"(tuned params, nested early stopping) ---", flush=True)
        X_all, X_seq, X_nonseq, y, feats, seq_cols, nonseq_cols, _ = _m.load_data(
            BASE / "data" / args.dataset / "processed"
            / "feature_matrix_train.csv", stage=stage)
        groups = _m._build_groups(X_all, feats)
        splits = _m._get_cv_splits(groups, y, _m.N_FOLDS, _m.RANDOM_STATE)

        bundle = joblib.load(BASE / "models" / args.dataset
                             / f"stage{stage}_improved_model.joblib")
        cols = bundle.get("feature_cols") or bundle.get("nonseq_cols")
        idx = [nonseq_cols.index(c) for c in cols if c in nonseq_cols]
        X = X_nonseq[:, idx]
        print(f"  features {X.shape[1]}, saved Brier "
              f"{bundle['metrics'].get('brier'):.4f}", flush=True)

        r = run(X, y, groups, dict(bundle["params"]), splits)
        r["saved_brier"] = float(bundle["metrics"].get("brier"))
        r["saved_auc"] = float(bundle["metrics"].get("overall_auc"))
        out[f"stage{stage}"] = r

    path = (BASE / "results" / args.dataset / "reports"
            / "calibration_final_models.json")
    path.write_text(json.dumps(out, indent=2))

    print(f"\n{'=' * 76}\n  Final models, calibrated\n{'=' * 76}")
    hdr = (f"  {'':<8}{'Brier':>18}{'pooled AUC':>20}"
           f"{'within-fold AUC':>22}")
    print(hdr)
    print(f"  {'stage':<8}{'uncal':>8}{'cal':>10}{'uncal':>10}{'cal':>10}"
          f"{'uncal':>11}{'cal':>11}   folds improved")
    for s in (1, 2):
        r = out[f"stage{s}"]
        print(f"  {s:<8}{r['brier_uncal']:>8.4f}{r['brier_cal']:>10.4f}"
              f"{r['auc_pooled_uncal']:>10.4f}{r['auc_pooled_cal']:>10.4f}"
              f"{r['auc_withinfold_uncal']:>11.4f}"
              f"{r['auc_withinfold_cal']:>11.4f}"
              f"   {r['fold_brier_improved']}/{r['n_folds']}")
    print(f"\n  Reproduction check against the saved bundles:")
    for s in (1, 2):
        r = out[f"stage{s}"]
        d = abs(r["brier_uncal"] - r["saved_brier"])
        print(f"    stage {s}: uncalibrated {r['brier_uncal']:.4f} vs saved "
              f"{r['saved_brier']:.4f}  (delta {d:.4f})"
              f"{'  OK' if d < 0.002 else '  MISMATCH'}")
    print(f"\n  Constant-predictor Brier: "
          + ", ".join(f"stage {s} {out[f'stage{s}']['constant_brier']:.4f}"
                      for s in (1, 2)))
    print(f"\nWrote {path}")


if __name__ == "__main__":
    main()
