#!/usr/bin/env python3
"""Re-examine Platt calibration with genuinely out-of-sample calibration data.

The calibration experiment in 13_improved_model.py fits the Platt sigmoid on
predictions the base model makes for rows it was itself trained on:

    base_clf.fit(X_train, y[train_idx])            # full training fold
    cal_proba = base_clf.predict_proba(X_train[cal_rows])

`cal_rows` is a subset of `train_idx`, so `cal_proba` is in-sample. A boosted
tree ensemble fits the training rows very closely, so those probabilities sit
near 0 and 1 and are far more confident than the model's genuine out-of-sample
behaviour. The sigmoid fitted to them learns that extreme scores are nearly
always right, which is true in-sample and false on the validation fold, so the
mapping sharpens probabilities that in reality need shrinking. The reported
conclusion -- that Platt scaling degrades the Brier score -- is therefore a
property of the experiment rather than of Platt scaling.

This script evaluates three ways of obtaining the calibration signal, holding
everything else fixed (same outer GroupKFold splits, same base model trained on
the full training fold, so AUC is identical across all of them):

  in_sample   the published procedure, reproduced as a control
  holdout     base refit on 80% of the fold, sigmoid fit on the held-out 20%
  oof         sigmoid fit on inner out-of-fold predictions covering the whole
              training fold, with the protein-family grouping respected

and does so for both the default and the final tuned hyperparameters, for both
stages, with isotonic regression alongside the sigmoid.

Platt scaling is monotone, so AUC, F1 and MCC at a fixed rank threshold are
unaffected; only the probability calibration metrics move.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import joblib
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
import xgboost as xgb

sys.path.insert(0, str(Path(__file__).resolve().parent))
_mod = __import__("13_improved_model")
load_data = _mod.load_data
_build_groups = _mod._build_groups
_get_cv_splits = _mod._get_cv_splits

RANDOM_STATE = 42
N_FOLDS = 5
N_INNER = 5
BASE = Path(__file__).resolve().parent.parent


def _fit(params, X, y):
    p = {k: v for k, v in params.items() if k != "early_stopping_rounds"}
    clf = xgb.XGBClassifier(**p)
    clf.fit(X, y, verbose=False)
    return clf


def _oof_predictions(X, y, groups, params, seed):
    """Inner out-of-fold predictions covering every training row."""
    oof = np.full(len(y), np.nan)
    n_groups = len(np.unique(groups))
    if n_groups >= N_INNER * 2:
        inner = list(GroupKFold(n_splits=N_INNER).split(X, y, groups))
    else:
        from sklearn.model_selection import StratifiedKFold
        inner = list(StratifiedKFold(N_INNER, shuffle=True,
                                     random_state=seed).split(X, y))
    for tr, va in inner:
        if len(np.unique(y[tr])) < 2:
            continue
        oof[va] = _fit(params, X[tr], y[tr]).predict_proba(X[va])[:, 1]
    if np.isnan(oof).any():
        raise RuntimeError("inner folds did not cover every training row")
    return oof


def _calibrators(cal_scores, cal_y):
    out = {}
    lr = LogisticRegression(max_iter=1000)
    lr.fit(cal_scores.reshape(-1, 1), cal_y)
    out["sigmoid"] = lambda s: lr.predict_proba(s.reshape(-1, 1))[:, 1]
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(cal_scores, cal_y)
    out["isotonic"] = lambda s: iso.predict(s)
    return out, float(lr.coef_[0][0]), float(lr.intercept_[0])


def run(X, y, groups, params, splits, label):
    """Return pooled held-out predictions for each calibration strategy."""
    pooled = {k: [] for k in ("y", "uncal",
                              "in_sample_sigmoid", "in_sample_isotonic",
                              "holdout_sigmoid", "holdout_isotonic",
                              "oof_sigmoid", "oof_isotonic")}
    slopes = {"in_sample": [], "holdout": [], "oof": []}

    for fold, (train_idx, val_idx) in enumerate(splits):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_va = X[val_idx]
        g_tr = groups[train_idx]

        # One base model per fold, trained on the full training fold. Every
        # strategy below scores the validation fold with THIS model, so the
        # uncalibrated predictions -- and hence AUC -- are shared.
        base = _fit(params, X_tr, y_tr)
        p_val = base.predict_proba(X_va)[:, 1]

        pooled["y"].append(y[val_idx])
        pooled["uncal"].append(p_val)

        rng = np.random.RandomState(RANDOM_STATE + fold + 100)
        perm = rng.permutation(len(train_idx))
        n_cal = max(int(len(train_idx) * 0.2), 50)
        cal_rows = perm[:n_cal]

        # 1. Published procedure: in-sample scores from the full-fold model.
        cal, slope, _ = _calibrators(
            base.predict_proba(X_tr[cal_rows])[:, 1], y_tr[cal_rows])
        slopes["in_sample"].append(slope)
        for name, fn in cal.items():
            pooled[f"in_sample_{name}"].append(fn(p_val))

        # 2. Honest holdout: a separate model never sees the calibration rows.
        keep = np.setdiff1d(np.arange(len(train_idx)), cal_rows)
        sub = _fit(params, X_tr[keep], y_tr[keep])
        cal, slope, _ = _calibrators(
            sub.predict_proba(X_tr[cal_rows])[:, 1], y_tr[cal_rows])
        slopes["holdout"].append(slope)
        for name, fn in cal.items():
            pooled[f"holdout_{name}"].append(fn(p_val))

        # 3. Inner out-of-fold, grouped by protein family, full-fold coverage.
        oof = _oof_predictions(X_tr, y_tr, g_tr, params, RANDOM_STATE + fold)
        cal, slope, _ = _calibrators(oof, y_tr)
        slopes["oof"].append(slope)
        for name, fn in cal.items():
            pooled[f"oof_{name}"].append(fn(p_val))

        print(f"    fold {fold + 1}/{len(splits)} done", flush=True)

    res = {k: np.concatenate(v) for k, v in pooled.items()}
    y_true = res.pop("y")

    out = {"label": label, "n": int(len(y_true)),
           "base_rate": float(y_true.mean()),
           "slopes": {k: [round(s, 4) for s in v] for k, v in slopes.items()},
           "metrics": {}}
    const = float(np.mean((y_true.mean() - y_true) ** 2))
    out["metrics"]["constant_predictor"] = {"brier": round(const, 4)}
    for key, p in res.items():
        p = np.clip(p, 1e-7, 1 - 1e-7)
        out["metrics"][key] = {
            "brier": round(brier_score_loss(y_true, p), 4),
            "log_loss": round(log_loss(y_true, p), 4),
            "auc": round(roc_auc_score(y_true, p), 4),
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", default="ucec")
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data_path = BASE / "data" / args.dataset / "processed" / "feature_matrix_train.csv"
    X_all, X_seq, X_nonseq, y, all_features, seq_cols, nonseq_cols, _ = load_data(
        data_path, stage=args.stage)

    groups = _build_groups(X_all, all_features)
    splits = _get_cv_splits(groups, y, N_FOLDS, RANDOM_STATE)

    # The calibration experiment, like the final models, uses the non-sequence
    # feature set. Restrict to the final model's own feature list so the tuned
    # hyperparameters are applied to the matrix they were tuned on.
    bundle = joblib.load(BASE / "models" / args.dataset /
                         f"stage{args.stage}_improved_model.joblib")
    tuned = dict(bundle["params"])
    feat_cols = bundle.get("feature_cols") or bundle.get("nonseq_cols")
    idx = [nonseq_cols.index(c) for c in feat_cols if c in nonseq_cols]
    if len(idx) != len(feat_cols):
        print(f"  NOTE: {len(feat_cols) - len(idx)} stored features absent "
              f"from the matrix; using the {len(idx)} that are present")
    X = X_nonseq[:, idx]
    print(f"  Feature matrix for calibration: {X.shape}")

    scale_pos = float(np.sum(y == 0) / max(np.sum(y == 1), 1))
    default = dict(max_depth=5, learning_rate=0.1, n_estimators=300,
                   subsample=0.8, colsample_bytree=0.8,
                   scale_pos_weight=scale_pos,
                   objective="binary:logistic", eval_metric="auc",
                   random_state=RANDOM_STATE, n_jobs=-1, verbosity=0)

    results = []
    for label, params in (("default", default), ("tuned", tuned)):
        print(f"\n--- Stage {args.stage}, {label} hyperparameters ---",
              flush=True)
        results.append(run(X, y, groups, params, splits, label))

    payload = {"dataset": args.dataset, "stage": args.stage,
               "n_features": int(X.shape[1]), "results": results}
    out = Path(args.out) if args.out else (
        BASE / "results" / args.dataset / "reports" /
        f"calibration_recheck_stage{args.stage}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))

    print(f"\n{'=' * 78}\nStage {args.stage} pooled held-out calibration\n{'=' * 78}")
    for r in results:
        m = r["metrics"]
        print(f"\n{r['label']} hyperparameters "
              f"(n={r['n']}, base rate={r['base_rate']:.3f}, "
              f"constant predictor Brier={m['constant_predictor']['brier']:.4f})")
        print(f"  {'strategy':<22}{'Brier':>9}{'log loss':>11}{'AUC':>9}"
              f"  mean sigmoid slope")
        print(f"  {'uncalibrated':<22}{m['uncal']['brier']:>9.4f}"
              f"{m['uncal']['log_loss']:>11.4f}{m['uncal']['auc']:>9.4f}")
        for strat in ("in_sample", "holdout", "oof"):
            slope = np.mean(r["slopes"][strat])
            for kind in ("sigmoid", "isotonic"):
                k = f"{strat}_{kind}"
                tag = f"{strat} / {kind}"
                s = f"{slope:>18.2f}" if kind == "sigmoid" else ""
                print(f"  {tag:<22}{m[k]['brier']:>9.4f}"
                      f"{m[k]['log_loss']:>11.4f}{m[k]['auc']:>9.4f}{s}")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
