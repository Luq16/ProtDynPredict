"""Measure held-out performance separately for proteins absent from all source training tables."""
import itertools
from sklearn.metrics import roc_auc_score
import compare as audit

m, ds, pd, np = audit.m, audit.ds, audit.pd, audit.np
for n,d in ds.items():
    d["feature_cols"] = [audit.maps[n].get(c,c) for c in audit.raw_cols[n]]
    d["X"][:,audit.raw_cols[n].index("ppi_betweenness")] = audit.clean[n]
cols = [c for c in m["align_features"](ds)[0] if c.startswith(("GOslim_", "ppi_", "det_", "pw_"))]
assert len(cols)==136
expected=pd.read_csv(audit.root/"consistent.csv").set_index(["train","test","stage"])
rows=[]
for n_sources in (1,2):
    for test in sorted(ds):
        for sources in itertools.combinations(sorted(set(ds)-{test}),n_sources):
            seen = set().union(*(set(ds[s]["df"].UniProt_ID) for s in sources))
            for stage in (1,2):
                def extract(k):
                    y, mask = m["prepare_binary_labels"](ds[k]["labels"],stage)
                    return m["_extract_aligned"](ds[k],cols)[mask],y[mask],ds[k]["df"].UniProt_ID.values[mask]
                tr = [extract(s) for s in sources]
                x,y,ids = extract(test)
                params = audit.original_spec(sources[0],stage)[0]
                metrics,clf=m["train_and_evaluate"](np.vstack([t[0] for t in tr]),np.concatenate([t[1] for t in tr]),x,y,dict(params,n_jobs=3))
                name="+".join(sources)
                np.testing.assert_allclose(metrics["auc"],expected.loc[(name,test,stage),"auc"],atol=1e-10)
                scores=clf.predict_proba(x)[:,1]
                new = ~np.isin(ids,list(seen))
                for group,mask in [("all",np.ones(len(y),bool)),("absent",new),("shared",~new)]:
                    rows.append(dict(protocol="pairwise" if n_sources==1 else "LOCO",train=name,test=test,stage=stage,subset=group,n=mask.sum(),positive=y[mask].sum(),auc=roc_auc_score(y[mask],scores[mask]) if len(np.unique(y[mask]))==2 else np.nan))
out=pd.DataFrame(rows)
out.to_csv(audit.root/"overlap.csv",index=False)
print(out.groupby(["protocol","stage","subset"]).agg({"auc":["mean","count"],"n":["min","max"]}))
