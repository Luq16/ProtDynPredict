from pathlib import Path
import pandas as pd
import numpy as np

root = Path(__file__).resolve().parent
maps = pd.concat({k: pd.read_csv(root / f"{k}.csv", index_col="idx").GO
                  for k in ("ucec", "coad", "luad")}, axis=1)
maps["same_at_rank"] = maps.nunique(axis=1).eq(1)
assert maps.same_at_rank.sum() == 2
maps.to_csv(root / "go_by_rank.csv")
tables = []
for mode in ("baseline", "aligned", "both", "consistent"):
    df = pd.read_csv(root / f"{mode}.csv")
    if mode == "baseline":
        orig = pd.read_csv("results/ucec/supplementary/Table_S3_cross_dataset_results.csv")
        assert df.train.equals(orig.train_dataset) and df.test.equals(orig.test_dataset)
        assert df.stage_label.equals(orig.stage)
        for metric in ("auc", "f1", "mcc"):
            np.testing.assert_allclose(df[metric].round(3), orig[metric])
        df["protocol"] = np.where(df.train.str.contains("[+]"), "LOCO", "pairwise")
        df["n_features"] = np.where(df.train.str.contains("ucec"), 161, 1135)
    assert len(df) == 18 and df.auc.notna().all()
    tables.append(df.assign(analysis=mode))
all_rows = pd.concat(tables, ignore_index=True)
all_rows.to_csv(root / "transfer_comparison.csv", index=False)
means = all_rows.groupby(["analysis","protocol","stage"],sort=False).auc.mean().unstack()
means["mean_both_stages"] = means.mean(axis=1)
print(means)
means.to_csv(root / "means.csv")
