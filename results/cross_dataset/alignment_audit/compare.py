"""Run from the ML_project root after reconstruct.R to reproduce cross-cohort contrasts."""
from pathlib import Path
import sys
import runpy
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
# The baseline must load positional GO columns before applying the audit mappings.
m = runpy.run_path(str(root / "archived_validate_cross.py"))
ds = m["load_all_datasets"]()
assert set(ds) == {"coad","ucec","luad"}
maps, clean = {}, {}
for name,d in ds.items():
    mapping = pd.read_csv(root/f"{name}.csv")
    assert mapping.GO.is_unique and len(mapping) == 150
    maps[name] = dict(zip("GOslim_" + mapping.idx.astype(str),"GOslim_" + mapping.GO))
    cols = [c for c in d["feature_cols"] if c.startswith("GOslim_")]
    assert set(cols) == set(maps[name])
    slim = pd.read_csv(f"data/{name}/processed/go_slim_matrix.csv",index_col="UniProt_ID")
    raw = slim.reindex(d["df"].UniProt_ID)[cols]
    print(name,"unmapped",raw.isna().all(axis=1).sum())
    np.testing.assert_array_equal(raw.fillna(raw.median()).values,d["df"][cols].values)
    edge = pd.read_csv(root/f"{name}-edges.csv",index_col="UniProt_ID").reindex(d["df"].UniProt_ID).fillna(0)
    np.testing.assert_allclose(d["df"].ppi_betweenness,edge.original,rtol=1e-6,atol=1e-12)
    clean[name] = edge.dedup.to_numpy(dtype=np.float32)

original_spec = m["get_model_spec"]
raw_cols = {n:d["feature_cols"][:] for n,d in ds.items()}
original_centrality = {n:d["X"][:,raw_cols[n].index("ppi_betweenness")].copy() for n,d in ds.items()}

def run(mode):
    aligned = mode != "baseline"
    dedup = mode in ("both","consistent")
    def rename(name,cols):
        return [maps[name].get(c,c) for c in cols] if aligned else cols
    for name,d in ds.items():
        d["feature_cols"] = rename(name,raw_cols[name])
        d["X"][:,raw_cols[name].index("ppi_betweenness")] = (clean if dedup else original_centrality)[name]
    shared,_ = m["align_features"](ds)
    assert len(shared) == (1110 if aligned else 1135)
    def spec(dataset_name,stage):
        params,preferred = original_spec(dataset_name,stage)
        if mode=="consistent":
            preferred = [c for c in shared if c.startswith(("GOslim_", "ppi_", "det_", "pw_"))]
            assert len(preferred) == 136
        elif preferred is not None:
            preferred = rename(dataset_name,preferred)
        return dict(params,n_jobs=3),preferred

    m["pairwise_cross_validation"].__globals__["get_model_spec"] = spec
    results=m["pairwise_cross_validation"](ds,shared)+m["leave_one_cancer_out"](ds,shared)
    for r in results:
        active=set(shared)
        for n in r["train"].split("+"):
            pref=spec(n,r["stage"])[1]
            if pref is not None:
                active.intersection_update(pref)
        r["n_features"]=len(active)
        r["protocol"]="LOCO" if "+" in r["train"] else "pairwise"
    out=pd.DataFrame(results).drop(columns="cm")
    assert len(out)==18
    print(mode,out.groupby(["protocol","stage"]).auc.mean(),out.groupby("protocol").auc.mean())
    out.to_csv(root/f"{mode}.csv",index=False)

if __name__=="__main__":
    for mode in sys.argv[1:] or ["baseline","aligned","both","consistent"]:
        run(mode)
