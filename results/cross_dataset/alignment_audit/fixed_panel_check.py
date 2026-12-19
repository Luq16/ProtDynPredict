"""From the project root run venv/bin/python results/cross_dataset/alignment_audit/fixed_panel_check.py.

Hold the feature panel and default XGBoost settings constant across donors.
Use the project's training class-weight rule. By default the betweenness
column is left as stored, matching 05_validate_cross.py and Table S3; pass
--dedup-betweenness to substitute the de-duplicated column instead.
Score each held-out cohort on the same test proteins for each donor choice.
"""
from pathlib import Path
import runpy
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import sys
SUBSTITUTE_DEDUP = "--dedup-betweenness" in sys.argv
SUFFIX = "_dedup" if SUBSTITUTE_DEDUP else ""


root = Path(__file__).resolve().parent
model = runpy.run_path("python/05_validate_cross.py")
data = model["load_all_datasets"]()
assert set(data) == {"coad", "luad", "ucec"}
cols = [c for c in model["align_features"](data)[0]
        if c.startswith(("GOacc_", "ppi_", "det_", "pw_"))]
assert len(cols) == 136 and sum(c.startswith("GOacc_") for c in cols) == 125
for name, ds in data.items():
    edge = pd.read_csv(root / f"{name}-edges.csv", index_col="UniProt_ID")
    edge = edge.reindex(ds["df"].UniProt_ID).fillna(0)
    np.testing.assert_allclose(ds["df"].ppi_betweenness, edge.original, atol=1e-12)
    if SUBSTITUTE_DEDUP:
        ds["X"][:, ds["feature_cols"].index("ppi_betweenness")] = edge.dedup.to_numpy()

rows = []
for stage in (1, 2):
    panels = {}
    for name, ds in data.items():
        y, mask = model["prepare_binary_labels"](ds["labels"], stage)
        panels[name] = (model["_extract_aligned"](ds, cols)[mask],
                        y[mask], ds["df"].UniProt_ID.values[mask])
    for target, (xt, yt, ids) in panels.items():
        a, b = sorted(set(data) - {target})
        # Include all labeled proteins in either donor table before Stage 2 filtering.
        known = set(data[a]["df"].UniProt_ID) | set(data[b]["df"].UniProt_ID)
        absent = ~np.isin(ids, list(known))
        for sources in [(a,), (b,), (a,b)]:
            x = np.vstack([panels[s][0] for s in sources])
            y = np.concatenate([panels[s][1] for s in sources])
            _, clf = model["train_and_evaluate"](
                x, y, xt, yt, dict(model["DEFAULT_XGB_PARAMS"], n_jobs=3))
            score = clf.predict_proba(xt)[:,1]
            for subset, ix in [("all", np.ones(len(yt), bool)), ("absent_from_both", absent)]:
                rows.append(dict(stage=stage, target=target, donors="+".join(sources),
                                 subset=subset, n_train=len(y), n_test=ix.sum(),
                                 auc=roc_auc_score(yt[ix],score[ix])))
df = pd.DataFrame(rows)
assert len(df) == 36 and df.auc.notna().all()
df.to_csv(root/f"fixed_panel_check{SUFFIX}.csv",index=False)
single = df[~df.donors.str.contains("[+]")]
keys = ["subset","stage","target"]
ref = single.groupby(keys).auc.agg(["mean","max"])
ref["pooled"] = df[df.donors.str.contains("[+]")].set_index(keys).auc
ref["delta_best"] = ref.pooled-ref["max"]
print(ref)
print(ref.groupby(["subset","stage"]).mean())
