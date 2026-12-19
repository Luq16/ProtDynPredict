"""Matched-row control for the fixed-panel analysis. Run from project root.
For each donor match both binary class counts. Each resample draws rows from
the two-cohort pool without replacement. Keep all evaluation subsets fixed.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import runpy
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent
REPS = 50
SEED = 20261219
model = runpy.run_path("python/05_validate_cross.py")
data = model["load_all_datasets"]()
assert set(data) == {"coad", "luad", "ucec"}
cols = [c for c in model["align_features"](data)[0]
        if c.startswith(("GOacc_", "ppi_", "det_", "pw_"))]
assert len(cols) == 136 and sum(c.startswith("GOacc_") for c in cols) == 125
# The stored feature matrices hold the ORIGINAL betweenness, computed from
# STRING tables that list each pair twice. Substituting the de-duplicated
# column makes this control use a different input from the principal analysis
# in 05_validate_cross.py, which reads the matrix as it stands. The two values
# differ by at most 1.5e-06, but that is enough to move a tree split and so to
# shift an AUC in the third decimal. Pass --dedup-betweenness to reproduce the
# earlier, unharmonised behaviour; the default now matches the principal
# analysis.
SUBSTITUTE_DEDUP = "--dedup-betweenness" in sys.argv
SUFFIX = "_dedup" if SUBSTITUTE_DEDUP else ""
for name, ds in data.items():
    edge = pd.read_csv(ROOT / f"{name}-edges.csv", index_col="UniProt_ID")
    edge = edge.reindex(ds["df"].UniProt_ID).fillna(0)
    np.testing.assert_allclose(ds["df"].ppi_betweenness, edge.original, atol=1e-12)
    if SUBSTITUTE_DEDUP:
        ds["X"][:, ds["feature_cols"].index("ppi_betweenness")] = edge.dedup.to_numpy()
print(f"  betweenness: {'de-duplicated (unharmonised)' if SUBSTITUTE_DEDUP else 'as stored, matching the principal analysis'}", flush=True)

ref = pd.read_csv(ROOT / f"fixed_panel_check{SUFFIX}.csv").set_index(["stage","target","donors","subset"])
params = dict(model["DEFAULT_XGB_PARAMS"], n_jobs=1)
rows = []
scores = {}
def run_target(stage, target, panels, executor):
    a,b = sorted(set(data)-{target})
    xt,yt,ids = panels[target]
    known = set(data[a]["df"].UniProt_ID) | set(data[b]["df"].UniProt_ID)
    subsets = {"all":np.ones(len(yt),bool), "absent_from_both":~np.isin(ids,list(known))}
    x = np.vstack([panels[a][0],panels[b][0]])
    y = np.concatenate([panels[a][1],panels[b][1]])
    train_ids = np.concatenate([panels[a][2],panels[b][2]])
    groups = [np.flatnonzero(y==v) for v in (0,1)]
    split = len(panels[a][1])
    key = f"{target}_{stage}"
    scores[key+"_y"] = yt
    scores[key+"_absent"] = subsets["absent_from_both"]
    assert len(set(ids))==len(ids)
    def fit(idx):
        clf = model["xgb"].XGBClassifier(**params,scale_pos_weight=(y[idx]==0).sum()/(y[idx]==1).sum())
        clf.fit(x[idx],y[idx],verbose=False)
        return clf.predict_proba(xt)[:,1]

    for donor,idx in [(a,np.arange(split)),(b,np.arange(split,len(y))),(a+"+"+b,np.arange(len(y)))]:
        pred = fit(idx)
        scores[key+"_"+donor] = pred
        for subset,mask in subsets.items():
            value = roc_auc_score(yt[mask],pred[mask])
            check = ref.loc[(stage,target,donor,subset)]
            np.testing.assert_allclose(value,check.auc,rtol=0,atol=1e-10)
            assert mask.sum()==check.n_test

    def repeat(task):
        donor,draw = task
        seed = np.random.SeedSequence([SEED,stage,sorted(data).index(target),int(donor==b),draw])
        rng = np.random.default_rng(seed)
        counts = np.bincount(panels[donor][1])
        idx = np.sort(np.concatenate([rng.choice(g,n,replace=False) for g,n in zip(groups,counts)]))
        np.testing.assert_array_equal(np.bincount(y[idx]),counts)
        assert idx[0]<split<=idx[-1]
        pred = fit(idx)
        unique = np.unique(train_ids[idx])
        out = []
        for subset,mask in subsets.items():
            orig = ref.loc[(stage,target,donor,subset)]
            pooled = ref.loc[(stage,target,a+"+"+b,subset)]
            auc = roc_auc_score(yt[mask],pred[mask])
            out.append(dict(stage=stage,target=target,subset=subset,donor=donor,draw=draw,
                            n_train=len(idx),n_positive=int(counts[1]),n_from_reference_donor=int(((idx<split)==(donor==a)).sum()),
                            n_unique=len(unique),n_test=int(mask.sum()),n_shared_test=int(np.isin(ids[mask],unique).sum()),
                            single=orig.auc,full_pool=pooled.auc,matched=auc,delta=auc-orig.auc))
        return out
    for result in executor.map(repeat,[(d,i) for d in (a,b) for i in range(REPS)]):
        rows.extend(result)
    print("Complete",stage,target,flush=True)

with ThreadPoolExecutor(max_workers=4) as pool:
    for stage in (1,2):
        panels={}
        for name, ds in data.items():
            y,mask=model["prepare_binary_labels"](ds["labels"],stage)
            panels[name]=(model["_extract_aligned"](ds,cols)[mask],y[mask],ds["df"].UniProt_ID.values[mask])
        for target in sorted(data):
            run_target(stage,target,panels,pool)

df = pd.DataFrame(rows)
assert len(df)==24*REPS and df[df.subset=="absent_from_both"].n_shared_test.max()==0
df.to_csv(ROOT/f"matched_draws{SUFFIX}.csv",index=False)
summary = df.groupby(["subset","stage","target","donor"]).agg(
    n_train=("n_train","first"),n_test=("n_test","first"),mean_unique=("n_unique","mean"),
    mean_shared_test=("n_shared_test","mean"),single=("single","first"),full_pool=("full_pool","first"),
    matched_mean=("matched","mean"),mean_delta=("delta","mean"),sd=("delta","std"),
    q025_delta=("delta",lambda x:x.quantile(.025)),q975_delta=("delta",lambda x:x.quantile(.975)),
    wins=("delta",lambda x:(x>0).sum())).reset_index()
summary["best_single"] = summary.single==summary.groupby(["subset","stage","target"]).single.transform("max")
summary.to_csv(ROOT/f"matched_summary{SUFFIX}.csv",index=False)
print(summary[summary.best_single].round(5).to_string(index=False))
print(summary.groupby(["subset","stage"])[["single","full_pool","matched_mean","mean_delta"]].mean())
# Reproduce the full-pool test AUC intervals without retaining protein-level predictions.
from scipy.stats import rankdata
ci=[]
for stage in (1,2):
    for target in sorted(data):
        key=f"{target}_{stage}"
        a,b=sorted(set(data)-{target})
        y=scores[key+"_y"]
        pred=scores[key+"_"+a+"+"+b]
        for subset,mask in [("all",np.ones(len(y),bool)),("absent_from_both",scores[key+"_absent"])]:
            pos,neg=pred[mask & (y==1)],pred[mask & (y==0)]
            n,m=len(pos),len(neg)
            rng=np.random.default_rng([SEED,stage,sorted(data).index(target),int(subset=="all")])
            draws=[]
            for _ in range(20):
                samples=np.column_stack((rng.choice(pos,(100,n)),rng.choice(neg,(100,m))))
                draws.extend((rankdata(samples,axis=1)[:,:n].sum(axis=1)-n*(n+1)/2)/(n*m))
            lo,hi=np.quantile(draws,[.025,.975])
            ci.append(dict(stage=stage,target=target,subset=subset,positive=n,negative=m,
                           auc=roc_auc_score(y[mask],pred[mask]),lower=lo,upper=hi))
pd.DataFrame(ci).to_csv(ROOT/f"pooled_test_bootstrap{SUFFIX}.csv",index=False)
print(pd.DataFrame(ci).round(4).to_string(index=False))
