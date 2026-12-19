#!/usr/bin/env python3
"""Reproduce the UCEC feature ablation and duplicate-edge sensitivity analysis.

Run with venv/bin/python python/17_ucec_feature_sensitivity.py from the project.
Requires Rscript with igraph, the archived UCEC matrix and protein_metadata.rds,
and the saved improved models and CV predictions from 13_improved_model.py.
Uses the original folds, nested early stopping and fixed tuned settings. These
are within-cohort sensitivity comparisons, without separate model selection.
"""
from pathlib import Path
import runpy
import subprocess
import tempfile

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/ucec/processed"
RESULTS = ROOT / "results/ucec"
TRAIN = runpy.run_path(str(ROOT / "python/13_improved_model.py"))


def deduplicated_betweenness():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "betweenness.csv"
        subprocess.run([
            "Rscript", "--vanilla", ROOT / "R/ucec_edge_sensitivity.R",
            DATA / "protein_metadata.rds", path,
        ], check=True)
        return pd.read_csv(path, index_col="UniProt_ID")


def evaluate(stage, topology):
    saved = joblib.load(ROOT / f"models/ucec/stage{stage}_improved_model.joblib")
    path = DATA / "feature_matrix_train.csv"
    all_x, _, x, y, columns, _, names, _ = TRAIN["load_data"](path, stage)
    if names != saved["feature_cols"] or len(names) != 164:
        raise ValueError("Feature order or count differs from the archived model")
    groups = TRAIN["_build_groups"](all_x, columns)
    folds = TRAIN["_get_cv_splits"](groups, y, TRAIN["N_FOLDS"], TRAIN["RANDOM_STATE"])
    ordered = np.concatenate([idx for _, idx in folds])
    with np.load(RESULTS / f"cv_predictions_stage{stage}_improved.npz") as ref:
        np.testing.assert_array_equal(y[ordered], ref["y_true"])
        expected = ref["y_proba"]

    proteins = pd.read_csv(path, usecols=["UniProt_ID", "label"])
    if stage == 2:
        proteins = proteins[proteins.label.isin(["up", "down"])]
    # As in R/04_network_features.R, unmapped proteins receive zero.
    centrality = topology.reindex(proteins.UniProt_ID).fillna(0).astype(np.float32)
    col = names.index("ppi_betweenness")
    np.testing.assert_allclose(x[:, col], centrality.original, rtol=1e-6, atol=1e-12)
    corrected = x.copy()
    corrected[:, col] = centrality.dedup

    det = np.array([n.startswith("det_") for n in names])
    nbr = np.array(names) == "ppi_n_detected_neighbors"
    go = np.array([n.startswith("GOslim_") for n in names])
    if (det.sum(), nbr.sum(), go.sum()) != (10, 1, 150):
        raise ValueError("Unexpected UCEC feature groups")
    variants = {
        "full": x,
        "no_det": x[:, ~det],
        "no_nbr": x[:, ~nbr],
        "neither": x[:, ~(det | nbr)],
        "GO_only": x[:, go],
        "det_nbr_only": x[:, det | nbr],
        "nbr_only": x[:, nbr],
        "deduplicated_edges": corrected,
    }
    for label, features in variants.items():
        result = TRAIN["cv_evaluate_xgb"](
            features, y, dict(saved["params"], n_jobs=2), folds, label
        )
        if label == "full":
            np.testing.assert_allclose(result["y_proba"], expected, rtol=0, atol=1e-7)
        yield {
            "stage": stage, "features": label, "n_features": features.shape[1],
            "pooled_auc": result["overall_auc"],
            **{f"fold_{i}_auc": auc for i, auc in enumerate(result["fold_aucs"], 1)},
        }


def main():
    topology = deduplicated_betweenness()
    rows = [row for stage in (1, 2) for row in evaluate(stage, topology)]
    output = RESULTS / "supplementary/ucec_feature_sensitivity.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output, index=False)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
