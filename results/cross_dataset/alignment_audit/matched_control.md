# Does pooled training still help when the training sets have equal numbers of rows?

This exploratory control uses the same 136 features, matching GO terms by accession. Betweenness is taken from the stored per-cohort feature matrices without modification, the same values `python/05_validate_cross.py` and Table S3 use. Passing `--dedup-betweenness` instead substitutes a de-duplicated betweenness column, which the principal analysis does not use; that mode reproduces the superseded results this control originally reported. It uses the default settings from `python/05_validate_cross.py` at commit `ed535c2`, including the training class-weight rule. It evaluates the two classification tasks separately. Stage 2 is conditional on a differential-expression label.

## Design

Each of the three held-out cohorts has two possible donors. For each stage and each donor, sample from the combined training rows without replacement to exactly match the donor's positive and negative counts. Each of 50 draws uses a separate deterministic seed. Both cohorts contribute to each draw. The model seed remains fixed. The analysis fits 600 subsampled models and checks all 36 original full-data AUCs against `fixed_panel_check.csv`, or `fixed_panel_check_dedup.csv` in the de-duplicated mode.

Evaluate each held-out cohort on two fixed test sets. The first contains all eligible proteins. The second excludes every UniProt ID present in either original donor training table, prior to stage filtering or subsampling. Proteins outside the donor tables can include proteins with ambiguous labels, and all test proteins were measured in the target cohort.

## Interpretation

The pooled training rows represent protein–cohort observations. The same protein can appear in both cohorts. Matching the number of rows and class balance leaves the number of distinct proteins and target overlap free to vary. The comparison therefore cannot isolate the causal contribution of cancer-type diversity. A donor chosen for the highest test AUC is a retrospective benchmark. It cannot be chosen prospectively from these results alone.

The two donor references can have different sample sizes. Compare each matched training set with its own reference. Equal-weight averages across donors describe typical donor comparisons. For a comparison to the stronger observed donor, use only rows where `best_single` is true. The choice of stronger donor can differ across stages and test subsets.

## Outputs

- `matched_summary.csv` contains the original donor AUC, full-pool AUC, mean subsampled AUC, mean difference from the reference, resampling standard deviation, empirical quantiles, and number of positive differences in 50 draws. These quantiles describe variation across training draws conditional on a fixed test set.
- `matched_draws.csv` contains one row per training draw and evaluation subset. The two subsets share the same fitted model.
- `pooled_test_bootstrap.csv` gives percentile intervals for full-pool AUC from 2,000 stratified resamples of held-out protein rows. They treat test proteins as independent and condition on the fitted model. They omit dependence between related proteins, patient-level uncertainty, training variation and model selection.

Reproduce from the project root with the archived matrices, GO mappings, deduplicated betweenness files, and fixed-panel result table available.

```sh
python3 results/cross_dataset/alignment_audit/matched_pool.py
# add --dedup-betweenness to reproduce the superseded, unharmonised run
```

## Results

Values use the betweenness column as stored in the per-cohort feature
matrices, matching `05_validate_cross.py` and Table S3. An earlier version of
these scripts substituted a de-duplicated betweenness column that the
principal analysis does not use; those superseded numbers remain reproducible
with `--dedup-betweenness`.

AUCs below are unweighted means. The first four rows average six comparisons per stage and subset. The other rows use the three strongest observed single-donor results per stage and subset, with each matched pool sampled at that donor’s class counts. The full-pool model uses all available donor rows.

| Benchmark | Test set | Stage | Single | Matched pool | Full pool | Matched wins by mean AUC |
|---|---|---:|---:|---:|---:|---:|
| Each donor | Absent from both tables | 1 | 0.5936 | 0.5961 | 0.6039 | 4/6 |
| Each donor | Absent from both tables | 2 | 0.6773 | 0.6965 | 0.7090 | 3/6 |
| Each donor | All | 1 | 0.6731 | 0.6738 | 0.7039 | 3/6 |
| Each donor | All | 2 | 0.7944 | 0.8055 | 0.8512 | 3/6 |
| Best observed donor | Absent from both tables | 1 | 0.6095 | 0.5951 | 0.6039 | 1/3 |
| Best observed donor | Absent from both tables | 2 | 0.7232 | 0.6949 | 0.7090 | 0/3 |
| Best observed donor | All | 1 | 0.6846 | 0.6717 | 0.7039 | 0/3 |
| Best observed donor | All | 2 | 0.8132 | 0.8176 | 0.8512 | 1/3 |
