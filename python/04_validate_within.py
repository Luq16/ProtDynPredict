#!/usr/bin/env python3
"""
04_validate_within.py
Rigorous within-experiment validation for ProtDynPredict.

Validation sections:
  1. Permutation test (1000 shuffles) — empirical p-value for Stage 1 and
     Stage 2 AUC
  2. Bootstrap confidence intervals (1000 iterations) — 95% CI for AUC, F1, MCC
  3. Threshold sensitivity — AUC stability across FC thresholds
  4. Calibration curve — reliability diagram + Brier score
  5. MNAR simulation — missing-not-at-random robustness check

Model variant (--model-variant):
  improved (default when present): the final non-sequence Optuna-tuned models
      saved by 13_improved_model.py (models/<ds>/stage{1,2}_improved_model.joblib,
      results/<ds>/cv_predictions_stage{1,2}_improved.npz). Retraining-based
      analyses (permutation, threshold sensitivity, MNAR) use the saved
      hyperparameters, the saved 164-feature non-sequence column list, and the
      same MiniBatchKMeans / agglomerative protein-family GroupKFold splits
      used in 13_improved_model.py.
  original: the full-feature models from 01_train_model.py (legacy behaviour).

Input:  data/<ds>/processed/feature_matrix_train.csv
        data/<ds>/raw/de_results.csv
        models/<ds>/stage{1,2}[_improved]_model.joblib
        results/<ds>/cv_predictions_stage{1,2}[_improved].npz
Output: results/<ds>/figures/permutation_test.png (both stages)
        results/<ds>/figures/bootstrap_ci.png
        results/<ds>/figures/threshold_sensitivity.png
        results/<ds>/figures/calibration_curve.png
        results/<ds>/reports/within_validation_report.md
"""

import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import AgglomerativeClustering
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.metrics import (
    roc_auc_score, f1_score, matthews_corrcoef, brier_score_loss,
)
from sklearn.calibration import calibration_curve
import xgboost as xgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
CONFIG = {
    "train_file": "data/ucec/processed/feature_matrix_train.csv",
    "de_file": "data/ucec/raw/de_results.csv",
    "model_dir": "models",
    "results_dir": "results",
    "figures_dir": "results/figures",
    "reports_dir": "results/reports",
    "n_permutations": 1000,
    "n_bootstraps": 1000,
    "n_folds": 5,
    "random_state": 42,
}

LEAKY_PREFIXES = [
    "ppi_frac_neighbors_", "ppi_weighted_frac_",
    "pw_max_frac_", "pw_mean_frac_",
    "GO_BP_sim_", "GO_MF_sim_", "GO_CC_sim_",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _safe_feature_cols(all_cols):
    """Return feature columns excluding metadata and leaky features."""
    meta = {"UniProt_ID", "label", "log2FC", "adj_pvalue"}
    return [c for c in all_cols
            if c not in meta and not any(c.startswith(p) for p in LEAKY_PREFIXES)]


def load_train_data(path):
    """Load training matrix, return X, y_stage1, y_stage2, de_mask, feature_cols, df."""
    df = pd.read_csv(path)
    feature_cols = _safe_feature_cols(df.columns)

    X = df[feature_cols].values.astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    y_stage1 = np.where(df["label"] == "unchanged", 0, 1)
    y_stage2 = np.where(df["label"] == "up", 1, 0)
    de_mask = df["label"].isin(["up", "down"]).values

    return X, y_stage1, y_stage2, de_mask, feature_cols, df


def _cv_auc(X, y, params, n_folds, seed, splits=None):
    """5-fold CV AUC. Uses the supplied (train_idx, val_idx) splits when given,
    otherwise StratifiedKFold."""
    if splits is None:
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splits = list(cv.split(X, y))
    aucs = []
    for train_idx, val_idx in splits:
        if len(np.unique(y[train_idx])) < 2 or len(np.unique(y[val_idx])) < 2:
            aucs.append(0.5)
            continue
        clf = xgb.XGBClassifier(**params)
        clf.fit(X[train_idx], y[train_idx],
                eval_set=[(X[val_idx], y[val_idx])],
                verbose=False)
        y_proba = clf.predict_proba(X[val_idx])[:, 1]
        try:
            aucs.append(roc_auc_score(y[val_idx], y_proba))
        except ValueError:
            aucs.append(0.5)
    return np.mean(aucs)


# --- Protein-family grouping (mirrors 13_improved_model.py exactly) --------

def _build_groups(X, feature_cols, n_min_groups=20):
    """Cluster proteins into approximate families for grouped CV.

    N > 3000  -> MiniBatchKMeans on AAC_+DC_ descriptors, k = max(20, N // 5)
    N <= 3000 -> average-linkage agglomerative clustering on cosine distance,
                 distance_threshold = 0.5
    """
    seq_idx = [i for i, c in enumerate(feature_cols)
               if c.startswith("AAC_") or c.startswith("DC_")]
    X_seq = X if len(seq_idx) == 0 else X[:, seq_idx]

    n = X_seq.shape[0]
    if n > 3000:
        from sklearn.cluster import MiniBatchKMeans
        n_clusters = max(n_min_groups, n // 5)
        groups = MiniBatchKMeans(n_clusters=n_clusters,
                                 random_state=42).fit_predict(X_seq)
    else:
        cos_dist = pdist(X_seq, metric="cosine")
        cos_dist = np.nan_to_num(cos_dist, nan=1.0)
        dist_matrix = squareform(cos_dist)
        clustering = AgglomerativeClustering(
            n_clusters=None, distance_threshold=0.5,
            metric="precomputed", linkage="average",
        )
        groups = clustering.fit_predict(dist_matrix)

    print(f"  Protein groups for CV: {len(np.unique(groups))}")
    return groups


def _get_cv_splits(groups, y, n_folds, seed):
    """GroupKFold splits when enough groups exist, else StratifiedKFold."""
    if groups is not None and len(np.unique(groups)) >= n_folds * 2:
        cv = GroupKFold(n_splits=n_folds)
        return list(cv.split(np.zeros(len(y)), y, groups))
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y))


def _load_stage_model(cfg, stage, variant):
    """Load saved model dict for a stage. Returns (dict, path) or (None, path)."""
    name = (f"stage{stage}_improved_model.joblib" if variant == "improved"
            else f"stage{stage}_model.joblib")
    path = Path(cfg["model_dir"]) / name
    if not path.exists():
        return None, path
    return joblib.load(path), path


def _predictions_path(cfg, stage, variant):
    """CV prediction file for a stage/variant, falling back to the original."""
    improved = Path(cfg["results_dir"]) / f"cv_predictions_stage{stage}_improved.npz"
    original = Path(cfg["results_dir"]) / f"cv_predictions_stage{stage}.npz"
    if variant == "improved" and improved.exists():
        return improved
    return original


def _preferred_stage2_predictions_path(cfg):
    """Prefer improved Stage 2 CV predictions when present (legacy helper)."""
    return _predictions_path(cfg, 2, "improved")


# ---------------------------------------------------------------------------
# Section 1: Permutation Test
# ---------------------------------------------------------------------------

def permutation_test(X, y, saved_params, observed_auc, cfg, splits=None,
                     stage_label="Stage 1"):
    """Permute labels, retrain, build null AUC distribution for one stage."""
    print(f"\n--- 1. Permutation Test [{stage_label}] ---")
    rng = np.random.RandomState(cfg["random_state"])

    # Strip early-stopping from params (no eval_set during permutation)
    params = {k: v for k, v in saved_params.items()
              if k != "early_stopping_rounds"}

    # Pre-generate the label shuffles in the parent process so the null
    # distribution is reproducible regardless of worker count.
    n_perm = cfg["n_permutations"]
    y_perms = [rng.permutation(y) for _ in range(n_perm)]

    n_workers = int(cfg.get("n_perm_workers", 1))
    if n_workers > 1:
        # One thread per XGBoost fit; parallelise across permutations instead.
        from joblib import Parallel, delayed
        worker_params = dict(params, n_jobs=1)
        print(f"  Running {n_perm} permutations on {n_workers} workers...", flush=True)
        null_aucs = Parallel(n_jobs=n_workers, verbose=5, batch_size=4)(
            delayed(_cv_auc)(X, y_perm, worker_params, cfg["n_folds"],
                             cfg["random_state"], splits)
            for y_perm in y_perms
        )
    else:
        null_aucs = []
        for i, y_perm in enumerate(y_perms):
            auc = _cv_auc(X, y_perm, params, cfg["n_folds"], cfg["random_state"],
                          splits=splits)
            null_aucs.append(auc)
            if (i + 1) % 10 == 0:
                print(f"  Shuffle {i + 1}/{n_perm}  (null AUC = {auc:.3f})",
                      flush=True)

    null_aucs = np.array(null_aucs)
    n_ge = np.sum(null_aucs >= observed_auc)
    p_value = (n_ge + 1) / (cfg["n_permutations"] + 1)

    print(f"  Observed AUC : {observed_auc:.4f}")
    print(f"  Null mean    : {null_aucs.mean():.4f} +/- {null_aucs.std():.4f}")
    print(f"  p-value      : {p_value:.4f}")

    return {
        "null_aucs": null_aucs,
        "observed_auc": observed_auc,
        "p_value": p_value,
        "null_mean": float(null_aucs.mean()),
        "null_std": float(null_aucs.std()),
        "stage_label": stage_label,
        "n_features": int(X.shape[1]),
        "n_proteins": int(X.shape[0]),
    }


def plot_permutation(perm_results, cfg):
    """Single-panel plot overlaying the null distributions of all stages run."""
    if not perm_results:
        return
    fig_dir = Path(cfg["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    colors = {"stage1": ("#7d8ea3", "#b24c2f"), "stage2": ("#c9b27a", "#2f6b59")}
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for stage, res in perm_results.items():
        null_c, obs_c = colors.get(stage, ("steelblue", "crimson"))
        label = res["stage_label"]
        ax.hist(res["null_aucs"], bins=25, color=null_c, edgecolor="white",
                alpha=0.75, label=f"{label} null (mean = {res['null_mean']:.3f})")
        ax.axvline(res["observed_auc"], color=obs_c, linewidth=2.2, linestyle="--",
                   label=f"{label} observed AUC = {res['observed_auc']:.3f} "
                         f"(p = {res['p_value']:.3f})")
    ax.set_xlabel("AUC (5-fold CV)")
    ax.set_ylabel("Count")
    ax.set_title(f"Permutation test (n = {cfg['n_permutations']} label shuffles per stage)")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    plt.tight_layout()
    plt.savefig(fig_dir / "permutation_test.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Also keep per-stage plots for supplementary use
    for stage, res in perm_results.items():
        fig, ax = plt.subplots(figsize=(7, 4.5))
        ax.hist(res["null_aucs"], bins=25, color="steelblue", edgecolor="white",
                alpha=0.8, label="Null distribution")
        ax.axvline(res["observed_auc"], color="crimson", linewidth=2, linestyle="--",
                   label=f"Observed AUC = {res['observed_auc']:.3f}")
        ax.set_xlabel("AUC (5-fold CV)")
        ax.set_ylabel("Count")
        ax.set_title(f"Permutation Test {res['stage_label']} "
                     f"(n={cfg['n_permutations']}, p = {res['p_value']:.4f})")
        ax.legend(loc="upper left")
        plt.tight_layout()
        plt.savefig(fig_dir / f"permutation_test_{stage}.png", dpi=150,
                    bbox_inches="tight")
        plt.close()


# ---------------------------------------------------------------------------
# Section 2: Bootstrap Confidence Intervals
# ---------------------------------------------------------------------------

def bootstrap_ci(cfg, variant="improved"):
    """Bootstrap 95% CIs for AUC, F1, MCC from saved CV predictions."""
    print("\n--- 2. Bootstrap Confidence Intervals ---")
    rng = np.random.RandomState(cfg["random_state"])

    results = {}
    for stage_n, stage, label in [(1, "stage1", "Stage 1"), (2, "stage2", "Stage 2")]:
        npz_path = _predictions_path(cfg, stage_n, variant)
        if not npz_path.exists():
            print(f"  {label}: {npz_path} not found, skipping.")
            continue
        print(f"  {label}: using {npz_path.name}")

        data = np.load(npz_path, allow_pickle=True)
        y_true = data["y_true"]
        y_proba = data["y_proba"]
        y_pred = data["y_pred"]

        n = len(y_true)
        boot_auc, boot_f1, boot_mcc = [], [], []

        for _ in range(cfg["n_bootstraps"]):
            idx = rng.choice(n, size=n, replace=True)
            yt, yp, ypr = y_true[idx], y_proba[idx], y_pred[idx]
            # Need both classes present
            if len(np.unique(yt)) < 2:
                continue
            boot_auc.append(roc_auc_score(yt, yp))
            boot_f1.append(f1_score(yt, ypr))
            boot_mcc.append(matthews_corrcoef(yt, ypr))

        boot_auc = np.array(boot_auc)
        boot_f1 = np.array(boot_f1)
        boot_mcc = np.array(boot_mcc)

        ci = {}
        for name, arr in [("AUC", boot_auc), ("F1", boot_f1), ("MCC", boot_mcc)]:
            lo, hi = np.percentile(arr, [2.5, 97.5])
            ci[name] = {"mean": float(arr.mean()), "lo": float(lo), "hi": float(hi)}
            print(f"  {label} {name}: {arr.mean():.3f}  "
                  f"95% CI [{lo:.3f}, {hi:.3f}]")

        results[stage] = {
            "ci": ci,
            "boot_auc": boot_auc,
            "boot_f1": boot_f1,
            "boot_mcc": boot_mcc,
        }

    # --- Plot ---
    if not results:
        print("  No CV predictions found; skipping bootstrap plot.")
        return results

    fig_dir = Path(cfg["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    n_stages = len(results)
    fig, axes = plt.subplots(1, n_stages, figsize=(6 * n_stages, 4.5),
                             squeeze=False)

    for col, (stage, res) in enumerate(results.items()):
        ax = axes[0, col]
        metrics = ["AUC", "F1", "MCC"]
        means = [res["ci"][m]["mean"] for m in metrics]
        los = [res["ci"][m]["lo"] for m in metrics]
        his = [res["ci"][m]["hi"] for m in metrics]
        errs_lo = [m - lo for m, lo in zip(means, los)]
        errs_hi = [hi - m for m, hi in zip(means, his)]

        x = np.arange(len(metrics))
        ax.bar(x, means, color=["steelblue", "coral", "seagreen"],
               edgecolor="white", alpha=0.85)
        ax.errorbar(x, means, yerr=[errs_lo, errs_hi], fmt="none",
                    ecolor="black", capsize=5, linewidth=1.5)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        stage_label = "Stage 1 (DE vs Unchanged)" if stage == "stage1" \
            else "Stage 2 (Up vs Down)"
        ax.set_title(f"Bootstrap 95% CI — {stage_label}")

        # Annotate
        for xi, m, lo, hi in zip(x, means, los, his):
            ax.text(xi, hi + 0.03, f"{m:.3f}\n[{lo:.3f}, {hi:.3f}]",
                    ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    plt.savefig(fig_dir / "bootstrap_ci.png", dpi=150, bbox_inches="tight")
    plt.close()

    return results


# ---------------------------------------------------------------------------
# Section 3: Threshold Sensitivity
# ---------------------------------------------------------------------------

def threshold_sensitivity(X_all, feature_cols, de_df, train_df, saved_params, cfg,
                          groups=None):
    """Re-label at various FC thresholds and measure Stage 1 AUC stability.

    When `groups` is given, each threshold subset is evaluated with GroupKFold
    on the subset's protein-family groups (matching the final-model CV)."""
    print("\n--- 3. Threshold Sensitivity ---")

    params = {k: v for k, v in saved_params.items()
              if k != "early_stopping_rounds"}

    thresholds = np.arange(0.3, 1.55, 0.1)
    threshold_aucs = []

    # Merge DE results with feature matrix on UniProt_ID
    merged = train_df.copy()
    if "log2FC" not in merged.columns or "adj_pvalue" not in merged.columns:
        # Fall back to the raw DE file
        de = pd.read_csv(de_df)
        merged = merged.merge(de[["UniProt_ID", "log2FC", "adj_pvalue"]],
                              on="UniProt_ID", how="left", suffixes=("", "_de"))

    for thresh in thresholds:
        fc = merged["log2FC"].values
        pv = merged["adj_pvalue"].values

        up_mask = (fc > thresh) & (pv < 0.05)
        down_mask = (fc < -thresh) & (pv < 0.05)
        unch_mask = (np.abs(fc) < thresh * 0.5) & (pv > 0.20)

        # Exclude ambiguous proteins
        keep = up_mask | down_mask | unch_mask
        if keep.sum() < 50:
            print(f"  FC>{thresh:.1f}: too few proteins ({keep.sum()}), skipping")
            threshold_aucs.append(np.nan)
            continue

        y_relabel = np.full(len(merged), -1, dtype=int)
        y_relabel[up_mask | down_mask] = 1   # DE
        y_relabel[unch_mask] = 0              # unchanged

        X_sub = X_all[keep]
        y_sub = y_relabel[keep]

        # Need both classes
        if len(np.unique(y_sub)) < 2:
            threshold_aucs.append(np.nan)
            continue

        splits = None
        if groups is not None:
            splits = _get_cv_splits(groups[keep], y_sub, cfg["n_folds"],
                                    cfg["random_state"])
        auc = _cv_auc(X_sub, y_sub, params, cfg["n_folds"], cfg["random_state"],
                      splits=splits)
        threshold_aucs.append(auc)
        n_de = np.sum(y_sub == 1)
        n_unch = np.sum(y_sub == 0)
        print(f"  FC>{thresh:.1f}: AUC={auc:.3f}  "
              f"(DE={n_de}, unchanged={n_unch}, excluded={len(merged) - keep.sum()})")

    threshold_aucs = np.array(threshold_aucs)

    # --- Plot ---
    fig_dir = Path(cfg["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    valid = ~np.isnan(threshold_aucs)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(thresholds[valid], threshold_aucs[valid], "o-", color="steelblue",
            linewidth=2, markersize=6)
    ax.axhline(0.5, color="gray", linestyle=":", alpha=0.5, label="Random")
    ax.set_xlabel("|log2FC| threshold")
    ax.set_ylabel("Stage 1 AUC (5-fold CV)")
    ax.set_title("Threshold Sensitivity: AUC vs FC Cutoff")
    ax.legend()
    ax.set_ylim(0.4, max(0.85, np.nanmax(threshold_aucs) + 0.05))
    plt.tight_layout()
    plt.savefig(fig_dir / "threshold_sensitivity.png", dpi=150, bbox_inches="tight")
    plt.close()

    return {
        "thresholds": thresholds.tolist(),
        "aucs": threshold_aucs.tolist(),
    }


# ---------------------------------------------------------------------------
# Section 4: Calibration Curve
# ---------------------------------------------------------------------------

def calibration_analysis(cfg, variant="improved"):
    """Plot reliability diagram from saved CV predictions."""
    print("\n--- 4. Calibration Curve ---")

    npz_path = _predictions_path(cfg, 1, variant)
    if not npz_path.exists():
        print(f"  {npz_path} not found, skipping calibration analysis.")
        return None
    print(f"  Using {npz_path.name}")

    data = np.load(npz_path, allow_pickle=True)
    y_true = data["y_true"]
    y_proba = data["y_proba"]

    brier = brier_score_loss(y_true, y_proba)
    # Reference: Brier of a constant predictor at the observed base rate
    base_rate = float(np.mean(y_true))
    brier_constant = float(np.mean((y_true - base_rate) ** 2))
    print(f"  Brier score: {brier:.4f}  (constant-predictor reference at "
          f"base rate {base_rate:.3f}: {brier_constant:.4f})")

    fraction_pos, mean_predicted = calibration_curve(
        y_true, y_proba, n_bins=10, strategy="uniform"
    )

    # --- Plot ---
    fig_dir = Path(cfg["figures_dir"])
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 7),
                                    gridspec_kw={"height_ratios": [3, 1]})

    # Reliability diagram
    ax1.plot([0, 1], [0, 1], "k:", linewidth=1, label="Perfectly calibrated")
    ax1.plot(mean_predicted, fraction_pos, "s-", color="steelblue",
             linewidth=2, markersize=7, label="Stage 1 model")
    ax1.set_xlabel("Mean predicted probability")
    ax1.set_ylabel("Observed frequency")
    ax1.set_title(f"Calibration Curve (Brier = {brier:.4f})")
    ax1.legend(loc="lower right")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)

    # Histogram of predicted probabilities
    ax2.hist(y_proba, bins=30, color="steelblue", edgecolor="white", alpha=0.8)
    ax2.set_xlabel("Predicted probability")
    ax2.set_ylabel("Count")
    ax2.set_title("Distribution of predicted probabilities")

    plt.tight_layout()
    plt.savefig(fig_dir / "calibration_curve.png", dpi=150, bbox_inches="tight")
    plt.close()

    return {
        "brier_score": float(brier),
        "brier_constant": brier_constant,
        "base_rate": base_rate,
        "fraction_positive": fraction_pos.tolist(),
        "mean_predicted": mean_predicted.tolist(),
    }


# ---------------------------------------------------------------------------
# Section 5: MNAR Simulation
# ---------------------------------------------------------------------------

def mnar_simulation(X, y_stage1, feature_cols, df, saved_params, cfg, groups=None):
    """Simulate missing-not-at-random: mask least detectable proteins."""
    print("\n--- 5. MNAR Simulation ---")

    params = {k: v for k, v in saved_params.items()
              if k != "early_stopping_rounds"}

    # Build detectability score from relevant features
    detect_features = []
    for col in ["det_n_tryptic", "det_tryptic_density", "det_gravy"]:
        if col in feature_cols:
            detect_features.append(col)

    if not detect_features:
        # Fallback: look for columns containing these substrings
        for col in feature_cols:
            if "tryptic" in col.lower() or "gravy" in col.lower():
                detect_features.append(col)

    if not detect_features:
        print("  No detectability features found, skipping MNAR simulation.")
        return None

    print(f"  Detectability features: {detect_features}")

    # Composite detectability score (rank average — higher = easier to detect)
    ranks = np.zeros(len(df))
    for feat in detect_features:
        idx = feature_cols.index(feat)
        col_vals = X[:, idx]
        # Rank: higher values = higher rank = more detectable
        ranks += pd.Series(col_vals).rank(method="average").values
    ranks /= len(detect_features)

    # Split: bottom 20% (hard to detect) vs top 80% (easy to detect)
    cutoff = np.percentile(ranks, 20)
    hard_mask = ranks <= cutoff
    easy_mask = ~hard_mask

    n_hard = hard_mask.sum()
    n_easy = easy_mask.sum()
    print(f"  Easy-to-detect (train): {n_easy}")
    print(f"  Hard-to-detect (test) : {n_hard}")

    # Need both classes in both splits
    for split_name, mask in [("easy", easy_mask), ("hard", hard_mask)]:
        classes = np.unique(y_stage1[mask])
        if len(classes) < 2:
            print(f"  {split_name} split has only class(es) {classes}, "
                  "cannot evaluate. Skipping.")
            return None

    # Standard CV AUC (for comparison)
    splits = None
    if groups is not None:
        splits = _get_cv_splits(groups, y_stage1, cfg["n_folds"], cfg["random_state"])
    standard_auc = _cv_auc(X, y_stage1, params, cfg["n_folds"],
                           cfg["random_state"], splits=splits)
    print(f"  Standard CV AUC   : {standard_auc:.3f}")

    # Train on easy, test on hard
    X_easy, y_easy = X[easy_mask], y_stage1[easy_mask]
    X_hard, y_hard = X[hard_mask], y_stage1[hard_mask]

    clf = xgb.XGBClassifier(**params)
    clf.fit(X_easy, y_easy, verbose=False)
    y_proba_hard = clf.predict_proba(X_hard)[:, 1]

    try:
        mnar_auc = roc_auc_score(y_hard, y_proba_hard)
    except ValueError:
        mnar_auc = 0.5

    auc_drop = standard_auc - mnar_auc
    print(f"  MNAR AUC (hard)   : {mnar_auc:.3f}")
    print(f"  AUC drop          : {auc_drop:+.3f}")

    return {
        "standard_auc": float(standard_auc),
        "mnar_auc": float(mnar_auc),
        "auc_drop": float(auc_drop),
        "n_easy": int(n_easy),
        "n_hard": int(n_hard),
        "detect_features": detect_features,
    }


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------

def generate_report(perm_res, boot_res, thresh_res, calib_res, mnar_res, cfg,
                    model_info=None):
    """Write comprehensive markdown validation report."""
    print("\n--- Generating Report ---")

    report_dir = Path(cfg["reports_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)

    lines = []
    lines.append("# ProtDynPredict - Within-Experiment Validation Report\n")
    lines.append(f"**Date**: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n")
    if model_info:
        lines.append(f"**Model variant**: {model_info.get('variant')}  ")
        lines.append(f"**Stage 1 model**: {model_info.get('s1_path')} "
                     f"({model_info.get('s1_n_features')} features, "
                     f"saved overall AUC = {model_info.get('s1_auc'):.4f})  ")
        if model_info.get("s2_path"):
            lines.append(f"**Stage 2 model**: {model_info.get('s2_path')} "
                         f"({model_info.get('s2_n_features')} features, "
                         f"saved overall AUC = {model_info.get('s2_auc'):.4f})  ")
        lines.append(f"**CV scheme for retraining analyses**: "
                     f"{model_info.get('cv_scheme')}\n")
    lines.append("---\n")

    # --- Section 1: Permutation Test ---
    lines.append("## 1. Permutation Test\n")
    if perm_res:
        lines.append(f"- **Number of permutations per stage**: {cfg['n_permutations']}\n")
        lines.append("| Stage | N proteins | Features | Observed AUC | Null mean | Null SD | Empirical p |")
        lines.append("|-------|-----------:|---------:|-------------:|----------:|--------:|------------:|")
        for stage, res in perm_res.items():
            lines.append(f"| {res['stage_label']} | {res['n_proteins']} | "
                         f"{res['n_features']} | {res['observed_auc']:.4f} | "
                         f"{res['null_mean']:.4f} | {res['null_std']:.4f} | "
                         f"{res['p_value']:.4f} |")
        lines.append("")
        all_sig = all(r["p_value"] < 0.05 for r in perm_res.values())
        if all_sig:
            lines.append("**Conclusion**: Each stage significantly outperforms random "
                         "label assignment (p < 0.05). The learned signal is unlikely "
                         "to be an artefact of label structure.\n")
        else:
            lines.append("**Conclusion**: At least one stage does NOT significantly "
                         "outperform random label assignment.\n")
        lines.append("![Permutation Test](../figures/permutation_test.png)\n")
    else:
        lines.append("*Permutation test was not run.*\n")

    # --- Section 2: Bootstrap CIs ---
    lines.append("## 2. Bootstrap Confidence Intervals\n")
    if boot_res:
        for stage, res in boot_res.items():
            stage_label = "Stage 1 (DE vs Unchanged)" if stage == "stage1" \
                else "Stage 2 (Up vs Down)"
            lines.append(f"### {stage_label}\n")
            lines.append("| Metric | Mean | 95% CI Lower | 95% CI Upper |")
            lines.append("|--------|------|-------------|-------------|")
            for metric in ["AUC", "F1", "MCC"]:
                ci = res["ci"][metric]
                lines.append(f"| {metric} | {ci['mean']:.3f} | "
                             f"{ci['lo']:.3f} | {ci['hi']:.3f} |")
            lines.append("")
        lines.append(f"- **Bootstrap iterations**: {cfg['n_bootstraps']}\n")
        lines.append("![Bootstrap CIs](../figures/bootstrap_ci.png)\n")
    else:
        lines.append("*Bootstrap analysis was not run (no CV predictions found).*\n")

    # --- Section 3: Threshold Sensitivity ---
    lines.append("## 3. Threshold Sensitivity\n")
    if thresh_res is not None:
        lines.append("| FC Threshold | AUC |")
        lines.append("|-------------|-----|")
        for t, a in zip(thresh_res["thresholds"], thresh_res["aucs"]):
            auc_str = f"{a:.3f}" if not np.isnan(a) else "N/A"
            lines.append(f"| {t:.1f} | {auc_str} |")
        lines.append("")

        valid_aucs = [a for a in thresh_res["aucs"] if not np.isnan(a)]
        if valid_aucs:
            lines.append(f"- **AUC range**: [{min(valid_aucs):.3f}, "
                         f"{max(valid_aucs):.3f}]")
            lines.append(f"- **AUC spread**: {max(valid_aucs) - min(valid_aucs):.3f}\n")
            if max(valid_aucs) - min(valid_aucs) < 0.05:
                lines.append("**Conclusion**: AUC is stable across thresholds, "
                             "indicating that the model is robust to the exact "
                             "FC cutoff used for labeling.\n")
            else:
                lines.append("**Conclusion**: AUC varies meaningfully across "
                             "thresholds. Careful threshold selection is important.\n")

        lines.append("![Threshold Sensitivity](../figures/threshold_sensitivity.png)\n")
    else:
        lines.append("*Threshold sensitivity analysis was not run.*\n")

    # --- Section 4: Calibration ---
    lines.append("## 4. Calibration Analysis\n")
    if calib_res is not None:
        lines.append(f"- **Brier score**: {calib_res['brier_score']:.4f}")
        lines.append(f"  (lower is better; 0 = perfect, 0.25 = uninformative at a "
                     f"50% base rate)")
        if "brier_constant" in calib_res:
            lines.append(f"- **Constant-predictor reference**: predicting the base "
                         f"rate ({calib_res['base_rate']:.3f}) for every protein "
                         f"gives Brier = {calib_res['brier_constant']:.4f}\n")
        if calib_res['brier_score'] < 0.20:
            lines.append("**Conclusion**: Predicted probabilities are reasonably "
                         "well-calibrated.\n")
        else:
            lines.append("**Conclusion**: Predicted probabilities show poor "
                         "calibration. Consider Platt scaling or isotonic "
                         "regression for post-hoc calibration.\n")
        lines.append("![Calibration Curve](../figures/calibration_curve.png)\n")
    else:
        lines.append("*Calibration analysis was not run (no CV predictions found).*\n")

    # --- Section 5: MNAR Simulation ---
    lines.append("## 5. MNAR (Missing Not At Random) Simulation\n")
    if mnar_res is not None:
        lines.append(f"- **Detectability features**: "
                     f"{', '.join(mnar_res['detect_features'])}")
        lines.append(f"- **Train set (easy-to-detect)**: "
                     f"{mnar_res['n_easy']} proteins")
        lines.append(f"- **Test set (hard-to-detect)**: "
                     f"{mnar_res['n_hard']} proteins")
        lines.append(f"- **Standard CV AUC**: {mnar_res['standard_auc']:.3f}")
        lines.append(f"- **MNAR AUC (hard-to-detect)**: {mnar_res['mnar_auc']:.3f}")
        lines.append(f"- **AUC drop**: {mnar_res['auc_drop']:+.3f}\n")
        if abs(mnar_res['auc_drop']) < 0.05:
            lines.append("**Conclusion**: Minimal performance drop under MNAR "
                         "conditions. The model generalizes well to hard-to-detect "
                         "proteins.\n")
        elif mnar_res['auc_drop'] > 0.10:
            lines.append("**Conclusion**: Substantial AUC drop under MNAR conditions "
                         f"({mnar_res['auc_drop']:+.3f}). The model may be biased "
                         "toward easy-to-detect proteins. Consider detectability-aware "
                         "training or inverse-probability weighting.\n")
        else:
            lines.append("**Conclusion**: Moderate AUC drop under MNAR conditions. "
                         "Some caution is warranted when interpreting predictions "
                         "for low-detectability proteins.\n")
    else:
        lines.append("*MNAR simulation was not run (detectability features "
                     "not available).*\n")

    # --- Overall Summary ---
    lines.append("---\n")
    lines.append("## Summary\n")
    verdicts = []
    if perm_res:
        for stage, res in perm_res.items():
            status = "PASS" if res["p_value"] < 0.05 else "FAIL"
            verdicts.append(f"| Permutation test ({res['stage_label']}) | "
                            f"p = {res['p_value']:.4f} | **{status}** |")
    if boot_res and "stage1" in boot_res:
        ci = boot_res["stage1"]["ci"]["AUC"]
        status = "PASS" if ci["lo"] > 0.55 else "MARGINAL"
        verdicts.append(f"| Bootstrap AUC 95% CI | "
                        f"[{ci['lo']:.3f}, {ci['hi']:.3f}] | **{status}** |")
    if mnar_res is not None:
        status = "PASS" if abs(mnar_res["auc_drop"]) < 0.10 else "WARN"
        verdicts.append(f"| MNAR robustness | "
                        f"drop = {mnar_res['auc_drop']:+.3f} | **{status}** |")

    if verdicts:
        lines.append("| Check | Value | Verdict |")
        lines.append("|-------|-------|---------|")
        lines.extend(verdicts)
        lines.append("")

    lines.append("\n*Report generated by `04_validate_within.py`*\n")

    report_path = report_dir / "within_validation_report.md"
    with open(report_path, "w") as f:
        f.write("\n".join(lines))
    print(f"  Report saved: {report_path}")

    return report_path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Within-experiment validation for ProtDynPredict."
    )
    parser.add_argument("--dataset", default="ucec",
                        help="Dataset name (e.g., ucec, coad, brca)")
    parser.add_argument("--skip-permutation", action="store_true",
                        help="Skip the slow permutation test.")
    parser.add_argument("--permutations", type=int, default=None,
                        help="Number of permutation iterations (default: 1000)")
    parser.add_argument("--model-variant", choices=["auto", "improved", "original"],
                        default="auto",
                        help="Which saved models to validate. 'auto' uses the "
                             "improved non-sequence models when present.")
    parser.add_argument("--skip-stage2-permutation", action="store_true",
                        help="Only permute Stage 1 labels.")
    parser.add_argument("--workers", type=int, default=1,
                        help="Parallel workers for the permutation test "
                             "(each XGBoost fit then uses a single thread).")
    args = parser.parse_args()

    if args.permutations is not None:
        CONFIG["n_permutations"] = args.permutations
    CONFIG["n_perm_workers"] = max(1, args.workers)

    print("=" * 60)
    print("  Phase 4: WITHIN-EXPERIMENT VALIDATION")
    print("=" * 60)

    # Resolve paths based on dataset name
    dataset = args.dataset
    CONFIG["train_file"] = f"data/{dataset}/processed/feature_matrix_train.csv"
    CONFIG["de_file"] = f"data/{dataset}/raw/de_results.csv"
    CONFIG["model_dir"] = f"models/{dataset}"
    CONFIG["results_dir"] = f"results/{dataset}"
    CONFIG["figures_dir"] = f"results/{dataset}/figures"
    CONFIG["reports_dir"] = f"results/{dataset}/reports"

    # --- Load data ---
    print("\nLoading training data...")
    X_full, y_s1, y_s2, de_mask, all_feature_cols, df = load_train_data(
        CONFIG["train_file"])
    print(f"  {X_full.shape[0]} proteins, {X_full.shape[1]} safe features")

    # --- Resolve model variant ---
    variant = args.model_variant
    if variant == "auto":
        improved_s1 = Path(CONFIG["model_dir"]) / "stage1_improved_model.joblib"
        variant = "improved" if improved_s1.exists() else "original"
    print(f"  Model variant: {variant}")

    # --- Load saved Stage 1 model ---
    s1_saved, s1_path = _load_stage_model(CONFIG, 1, variant)
    if s1_saved is None:
        raise FileNotFoundError(
            f"Stage 1 model not found at {s1_path}. Run 01_train_model.py "
            f"(original) or 13_improved_model.py (improved) first."
        )
    s1_params = s1_saved["params"]
    s1_metrics = s1_saved["metrics"]
    observed_auc = s1_metrics.get("overall_auc", s1_metrics.get("mean_auc", 0.703))

    # Feature columns the saved model was trained on (164 non-sequence for
    # the improved variant, 1163 safe features for the original)
    s1_cols = list(s1_saved.get("feature_cols", all_feature_cols))
    missing = [c for c in s1_cols if c not in all_feature_cols]
    if missing:
        raise ValueError(f"{len(missing)} model features missing from training "
                         f"matrix, e.g. {missing[:5]}")
    col_idx = [all_feature_cols.index(c) for c in s1_cols]
    X = X_full[:, col_idx]
    feature_cols = s1_cols
    print(f"  Loaded Stage 1 params from {s1_path.name} "
          f"({len(feature_cols)} features, observed AUC = {observed_auc:.4f})")

    # --- Protein-family groups for GroupKFold (as in 13_improved_model.py) ---
    groups_s1 = None
    cv_scheme = "StratifiedKFold(5, shuffle=True, random_state=42)"
    if variant == "improved":
        print("\nBuilding protein family groups (Stage 1)...")
        groups_s1 = _build_groups(X_full, all_feature_cols)
        cv_scheme = ("GroupKFold(5) on protein-family clusters built from AAC+DC "
                     "descriptors (MiniBatchKMeans k=N//5 for N>3000, "
                     "agglomerative cosine d=0.5 otherwise), identical to "
                     "13_improved_model.py; XGBoost hyperparameters are the saved "
                     "Optuna-tuned values with the saved n_estimators (no early stopping)")
    splits_s1 = _get_cv_splits(groups_s1, y_s1, CONFIG["n_folds"], CONFIG["random_state"])

    # --- Stage 2 model (for the Stage 2 permutation test) ---
    s2_saved, s2_path = _load_stage_model(CONFIG, 2, variant)
    model_info = {
        "variant": variant,
        "s1_path": str(s1_path), "s1_n_features": len(feature_cols), "s1_auc": observed_auc,
        "cv_scheme": cv_scheme,
    }
    if s2_saved is not None:
        s2_metrics = s2_saved["metrics"]
        model_info.update({
            "s2_path": str(s2_path),
            "s2_n_features": len(s2_saved.get("feature_cols", all_feature_cols)),
            "s2_auc": s2_metrics.get("overall_auc", s2_metrics.get("mean_auc", np.nan)),
        })

    # Ensure output directories exist
    for d in [CONFIG["figures_dir"], CONFIG["reports_dir"]]:
        Path(d).mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------------
    # 1. Permutation Test (Stage 1, then Stage 2)
    # -----------------------------------------------------------------------
    perm_res = {}
    if not args.skip_permutation:
        perm_res["stage1"] = permutation_test(
            X, y_s1, s1_params, observed_auc, CONFIG,
            splits=splits_s1 if variant == "improved" else None,
            stage_label="Stage 1 (DE vs Unchanged)")

        if s2_saved is not None and not args.skip_stage2_permutation:
            s2_cols = list(s2_saved.get("feature_cols", all_feature_cols))
            s2_idx = [all_feature_cols.index(c) for c in s2_cols]
            X2 = X_full[de_mask][:, s2_idx]
            y2 = y_s2[de_mask]
            s2_auc = model_info["s2_auc"]
            splits_s2 = None
            if variant == "improved":
                print("\nBuilding protein family groups (Stage 2, DE proteins only)...")
                groups_s2 = _build_groups(X_full[de_mask], all_feature_cols)
                splits_s2 = _get_cv_splits(groups_s2, y2, CONFIG["n_folds"],
                                           CONFIG["random_state"])
            perm_res["stage2"] = permutation_test(
                X2, y2, s2_saved["params"], s2_auc, CONFIG,
                splits=splits_s2, stage_label="Stage 2 (Up vs Down)")
        elif s2_saved is None:
            print(f"\n  Stage 2 model not found at {s2_path}; skipping Stage 2 permutation.")

        plot_permutation(perm_res, CONFIG)
    else:
        print("\n--- 1. Permutation Test (SKIPPED) ---")

    # -----------------------------------------------------------------------
    # 2. Bootstrap CIs
    # -----------------------------------------------------------------------
    boot_res = bootstrap_ci(CONFIG, variant)

    # -----------------------------------------------------------------------
    # 3. Threshold Sensitivity
    # -----------------------------------------------------------------------
    thresh_res = threshold_sensitivity(
        X, feature_cols, CONFIG["de_file"], df, s1_params, CONFIG, groups=groups_s1
    )

    # -----------------------------------------------------------------------
    # 4. Calibration Curve
    # -----------------------------------------------------------------------
    calib_res = calibration_analysis(CONFIG, variant)

    # -----------------------------------------------------------------------
    # 5. MNAR Simulation
    # -----------------------------------------------------------------------
    mnar_res = mnar_simulation(X, y_s1, feature_cols, df, s1_params, CONFIG,
                               groups=groups_s1)

    # -----------------------------------------------------------------------
    # Report
    # -----------------------------------------------------------------------
    report_path = generate_report(
        perm_res, boot_res, thresh_res, calib_res, mnar_res, CONFIG,
        model_info=model_info,
    )

    print("\n" + "=" * 60)
    print("  WITHIN-EXPERIMENT VALIDATION COMPLETE")
    print(f"  Report : {report_path}")
    print(f"  Figures: {CONFIG['figures_dir']}/")
    print("=" * 60)


if __name__ == "__main__":
    main()
