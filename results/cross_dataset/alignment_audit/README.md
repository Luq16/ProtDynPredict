# Cross-cohort alignment audit

Matching GO accessions increased mean transfer AUC in both stages. The within-cohort results do not require cross-cohort column alignment. The comparisons below are sensitivity analyses with archived hyperparameters. No source matrices or fitted model files were overwritten.

| Analysis | Pairwise DE | Pairwise direction | LOCO DE | LOCO direction |
|---|---:|---:|---:|---:|
| Original Table S3 protocol | 0.6424 | 0.7488 | 0.6361 | 0.7589 |
| Match GO IDs | 0.6830 | 0.8007 | 0.7074 | 0.8476 |
| Match GO IDs and deduplicate edges | 0.6820 | 0.8011 | 0.7088 | 0.8483 |
| Both changes with the same 136 features throughout | 0.6702 | 0.7911 | 0.7021 | 0.8274 |
| Same 136 features, test proteins absent from source training tables | 0.6072 | 0.6896 | 0.6247 | 0.7103 |

Each number averages six directed transfers or three leave-one-cancer-out (LOCO) tests. Direction is evaluated only on proteins labeled differentially expressed (DE). The final row uses the predictions from the preceding row, scored on a subset. Absence means that a UniProt ID was absent from every source training table before stage filtering. These proteins may have been measured and excluded by labeling thresholds. They were measured in the target cohort.

## Interpretation

The original workflow selected each cohort's 150 most frequent GO terms independently. Only positions 3 and 7 agree across all three cohorts. There are 125 common accessions. The reconstructed assignments matched every archived GO indicator before imputation. The training matrices also matched after their original median imputation. See go_by_rank.csv.

The original workflow has 1,135 shared columns. It uses 161 when UCEC is among the training cohorts, as only UCEC has the improved model with a feature restriction. Matching GO IDs changes those counts to 1,110 and 136. This also changes column order and the interaction with XGBoost feature sampling. The observed change reflects the complete alignment procedure. The common panel uses 125 GO terms, eight detectability features, two interaction metrics and one pathway count. The saved training-dependent hyperparameters still vary, with LOCO using the first training cohort in alphabetical order as in the original code. The cohort intersection and preprocessing use the existing datasets. A prospective validation would freeze the feature definitions using training data alone.

Every archived interaction is duplicated twice. For the edge sensitivity check we recompute betweenness from unique rows with the original weights and verify clustering stays unchanged. Degree is outside the intersection. These comparisons retain the archived preprocessing and hyperparameters.

## Reproduction

From the project root, use the archived data, model bundles and the included archived_validate_cross.py. This is the original version of python/05_validate_cross.py from commit 7e8072b. It preserves positional GO columns so the audit can measure the effect of matching by accession. The revised project loader already converts those columns. R reconstruction uses org.Hs.eg.db 3.22.0 and is optional when the supplied mappings and betweenness files are available.

```sh
A=results/cross_dataset/alignment_audit
Rscript --vanilla "$A/reconstruct.R"
venv/bin/python "$A/compare.py"
venv/bin/python "$A/overlap.py"
venv/bin/python "$A/summarize.py"
```

The summary checks all 18 original AUC, F1 and MCC rows against Table S3 at its displayed precision. See transfer_comparison.csv for per-split metrics, means.csv for averages and overlap.csv for counts and AUCs by source-table membership. In transfer_comparison.csv, baseline, aligned, both and consistent correspond to the first four rows above.
