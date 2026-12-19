#!/usr/bin/env python3
"""
16_update_manuscript_validation_text.py

Propagate the re-run within-dataset validation numbers (final 164-feature
non-sequence models; see 04_validate_within.py --model-variant improved) into
the bioRxiv manuscript docx and Supplementary Table S4.

All manuscript edits are written as Word tracked changes (w:del / w:ins,
author "ProtDynPredict validation update") so they can be reviewed and
accepted or rejected in Word. The input docx is never modified; a new file
with suffix `_validation_update.docx` is written next to it, together with a
markdown changelog listing every replacement.

Inputs:
  results/ucec/reports/within_validation_report.md   (from 04_validate_within.py)
  results/ucec/reports/interpretation_report.md       (SHAP rank check)
  results/ucec/manuscript/<input docx>
Outputs:
  results/ucec/manuscript/<input stem>_validation_update.docx
  results/ucec/manuscript/validation_update_changelog.md
  results/ucec/supplementary/Table_S4_robustness_calibration.{md,csv}
  results/ucec/supplementary/Table_S4_robustness_calibration_manuscript.csv
"""

import argparse
import copy
import datetime as dt
import re
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

AUTHOR = "ProtDynPredict validation update"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"

BASE = Path(__file__).resolve().parent.parent
REPORT = BASE / "results/ucec/reports/within_validation_report.md"
MANUSCRIPT_DIR = BASE / "results/ucec/manuscript"
SUPP_DIR = BASE / "results/ucec/supplementary"
DEFAULT_DOCX = MANUSCRIPT_DIR / (
    "ProtDynPredict_manuscript_revision.updated_edited2_biorxiv_preserve_flow.docx")


# ---------------------------------------------------------------------------
# 1. Parse the regenerated validation report
# ---------------------------------------------------------------------------

def parse_report(path: Path) -> dict:
    text = path.read_text()
    v = {}

    # Permutation table rows: | Stage | N | Features | Observed | Null mean | Null SD | p |
    perm = {}
    for m in re.finditer(
            r"^\|\s*(Stage [12][^|]*)\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*([\d.]+)\s*\|"
            r"\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|", text, re.M):
        key = "stage1" if m.group(1).startswith("Stage 1") else "stage2"
        perm[key] = dict(n=int(m.group(2)), n_features=int(m.group(3)),
                         observed=float(m.group(4)), null_mean=float(m.group(5)),
                         null_sd=float(m.group(6)), p=float(m.group(7)))
    v["perm"] = perm
    m = re.search(r"Number of permutations per stage\*\*: (\d+)", text)
    v["n_perm"] = int(m.group(1)) if m else 1000

    # Bootstrap tables
    boot = {}
    for stage, label in [("stage1", "### Stage 1 \\(DE vs Unchanged\\)"),
                         ("stage2", "### Stage 2 \\(Up vs Down\\)")]:
        # Anchor on the bootstrap sub-heading and stop at the next heading /
        # non-table block so the permutation table is never picked up.
        sec = re.search(label + r"[^\n]*\n\n?((?:\|[^\n]*\n)+)", text)
        if sec:
            rows = {}
            for r in re.finditer(r"^\|\s*(AUC|F1|MCC)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|",
                                 sec.group(1), re.M):
                rows[r.group(1)] = dict(mean=float(r.group(2)), lo=float(r.group(3)),
                                        hi=float(r.group(4)))
            boot[stage] = rows
    v["boot"] = boot
    if boot.get("stage1", {}).get("AUC", {}).get("mean") == boot.get("stage2", {}).get("AUC", {}).get("mean"):
        raise SystemExit("Bootstrap parse error: Stage 1 and Stage 2 CIs identical")

    # Threshold table
    thr = {}
    for m in re.finditer(r"^\|\s*([\d.]+)\s*\|\s*([\d.]+|N/A)\s*\|$", text, re.M):
        if m.group(2) != "N/A":
            thr[round(float(m.group(1)), 1)] = float(m.group(2))
    v["thr"] = thr

    # Calibration
    m = re.search(r"\*\*Brier score\*\*: ([\d.]+)", text)
    v["brier"] = float(m.group(1)) if m else None
    m = re.search(r"predicting the base rate \(([\d.]+)\) for every protein gives Brier = ([\d.]+)", text)
    v["base_rate"] = float(m.group(1)) if m else None
    v["brier_const"] = float(m.group(2)) if m else None

    # MNAR
    def grab(pat, cast=float):
        m = re.search(pat, text)
        return cast(m.group(1)) if m else None
    v["mnar"] = dict(
        n_easy=grab(r"Train set \(easy-to-detect\)\*\*: (\d+)", int),
        n_hard=grab(r"Test set \(hard-to-detect\)\*\*: (\d+)", int),
        std_auc=grab(r"Standard CV AUC\*\*: ([\d.]+)"),
        mnar_auc=grab(r"MNAR AUC \(hard-to-detect\)\*\*: ([\d.]+)"),
        drop=grab(r"AUC drop\*\*: ([+\-\d.]+)"),
    )
    return v


def fmt_p(p, n_perm):
    """Empirical p with the (n_ge + 1) / (n_perm + 1) estimator; the minimum
    attainable value with 1,000 shuffles is 0.001, reported as a point value."""
    return f"p = {p:.3f}"


# ---------------------------------------------------------------------------
# 2. Tracked-change helpers
# ---------------------------------------------------------------------------

_rev_id = [9000]


def _next_id():
    _rev_id[0] += 1
    return str(_rev_id[0])


def _make_run(template_r, text, deleted=False):
    """Clone formatting (rPr) of template run and set new text."""
    r = OxmlElement("w:r")
    rpr = template_r.find(qn("w:rPr"))
    if rpr is not None:
        r.append(copy.deepcopy(rpr))
    t = OxmlElement("w:delText" if deleted else "w:t")
    t.set(qn("xml:space"), "preserve")
    t.text = text
    r.append(t)
    return r


def _wrap(tag, run):
    el = OxmlElement(tag)
    el.set(qn("w:id"), _next_id())
    el.set(qn("w:author"), AUTHOR)
    el.set(qn("w:date"), dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    el.append(run)
    return el


def tracked_replace(paragraph, old, new, log, context):
    """Replace `old` with `new` inside a single run of `paragraph`, as a
    tracked deletion + insertion. Raises if `old` is not found in one run."""
    for run in paragraph.runs:
        if old in run.text:
            r = run._r
            before, after = run.text.split(old, 1)
            parent = r.getparent()
            idx = parent.index(r)
            new_nodes = []
            if before:
                new_nodes.append(_make_run(r, before))
            new_nodes.append(_wrap("w:del", _make_run(r, old, deleted=True)))
            new_nodes.append(_wrap("w:ins", _make_run(r, new)))
            if after:
                new_nodes.append(_make_run(r, after))
            parent.remove(r)
            for k, node in enumerate(new_nodes):
                parent.insert(idx + k, node)
            log.append((context, old, new))
            return True
    raise ValueError(f"[{context}] phrase not found in a single run:\n  {old[:120]}")


def find_paragraph(doc, needle, context):
    hits = [p for p in doc.paragraphs if needle in p.text]
    if len(hits) != 1:
        raise ValueError(f"[{context}] expected 1 paragraph containing {needle!r}, "
                         f"found {len(hits)}")
    return hits[0]


# ---------------------------------------------------------------------------
# 3. Edits
# ---------------------------------------------------------------------------

def apply_edits(doc, v, log):
    s1, s2 = v["perm"]["stage1"], v["perm"]["stage2"]
    b1 = v["boot"]["stage1"]
    thr = v["thr"]
    mn = v["mnar"]
    n_perm = v["n_perm"]
    p1, p2 = fmt_p(s1["p"], n_perm), fmt_p(s2["p"], n_perm)
    both_p = p1 if p1 == p2 else f"Stage 1 {p1}; Stage 2 {p2}"
    base_pct = f"{100 * v['base_rate']:.1f}%"

    # Threshold-curve summary numbers
    t05 = thr[0.5]
    peak_t = max(thr, key=lambda k: thr[k])
    peak = thr[peak_t]
    tail = {k: a for k, a in thr.items() if k > peak_t}
    tail_lo, tail_hi = (min(tail.values()), max(tail.values())) if tail else (peak, peak)

    # --- Abstract -----------------------------------------------------------
    p = find_paragraph(doc, "with AUC = 0.7088 and MCC = 0.275 (permutation p < 0.001)", "abstract")
    tracked_replace(
        p,
        "with AUC = 0.7088 and MCC = 0.275 (permutation p < 0.001)",
        f"with AUC = 0.7088 (95% CI: {b1['AUC']['lo']:.3f}-{b1['AUC']['hi']:.3f}) and "
        f"MCC = 0.275 (permutation {p1})",
        log, "Abstract: Stage 1 bootstrap CI added")

    # --- Methods 2.4: clustering / CV fallback ------------------------------
    p = find_paragraph(doc, "For smaller datasets, cosine distances were computed", "methods clustering")
    tracked_replace(
        p,
        "yielding 623 clusters for the UCEC dataset. For smaller datasets, cosine distances "
        "were computed and agglomerative clustering (sklearn AgglomerativeClustering, "
        "distance_threshold = 0.5, linkage = \u201caverage\u201d, metric = \u201cprecomputed\u201d) "
        "was applied with a minimum of 20 clusters. GroupKFold cross-validation (k = 5) was "
        "then performed with these assignments as groups.",
        "yielding 619-623 clusters for the UCEC Stage 1 dataset across runs (MiniBatchKMeans "
        "discards empty clusters). For smaller inputs (N \u2264 3,000), cosine distances were "
        "computed and agglomerative clustering (sklearn AgglomerativeClustering, "
        "distance_threshold = 0.5, linkage = \u201caverage\u201d, metric = \u201cprecomputed\u201d) "
        "was applied. GroupKFold cross-validation (k = 5) was then performed with these "
        "assignments as groups whenever at least ten clusters were obtained; otherwise the "
        "pipeline fell back to stratified five-fold cross-validation. For the UCEC Stage 2 "
        "subset (N = 2,226 DE proteins) the agglomerative step yielded only two clusters, so "
        "the within-dataset Stage 2 estimates reported here derive from stratified rather than "
        "family-grouped cross-validation.",
        log, "Methods 2.4: document Stage 2 CV fallback to StratifiedKFold")

    # --- Methods 2.5: within-dataset validation -----------------------------
    p = find_paragraph(doc, "A permutation test (1,000 iterations of randomly shuffled labels)", "methods validation")
    tracked_replace(
        p,
        "A permutation test (1,000 iterations of randomly shuffled labels) established an "
        "empirical null distribution for Stage 1 performance, and bootstrap resampling (1,000 "
        "iterations) constructed 95% confidence intervals for AUC, F1, and Matthews correlation "
        "coefficient (MCC). Threshold sensitivity analysis evaluated model performance across "
        "fold-change thresholds (|log2FC| from 0.3 to 1.5 in increments of 0.1). Calibration was "
        "assessed via the Brier score. A missing-not-at-random (MNAR) simulation stratified "
        "proteins by mass spectrometry detectability to evaluate whether performance degraded "
        "for hard-to-detect proteins.",
        f"All within-dataset validation analyses were performed on the final 164-feature "
        f"non-sequence models. Permutation tests ({n_perm:,} iterations of randomly shuffled "
        f"labels per stage, retraining the final model with its tuned hyperparameters under the "
        f"same cross-validation splits) established empirical null distributions for Stage 1 and "
        f"Stage 2 performance, and bootstrap resampling (1,000 iterations of the pooled held-out "
        f"predictions) constructed 95% confidence intervals for AUC, F1, and Matthews correlation "
        f"coefficient (MCC). Threshold sensitivity analysis evaluated the final Stage 1 model "
        f"across fold-change thresholds (|log2FC| from 0.3 to 1.5 in increments of 0.1), "
        f"relabeling the 3,117 training proteins at each threshold. Calibration was assessed via "
        f"the Brier score of the pooled held-out predictions, compared with the Brier score of a "
        f"constant predictor at the observed DE base rate. A missing-not-at-random (MNAR) "
        f"simulation ranked proteins by mass spectrometry detectability (tryptic peptide count "
        f"and GRAVY), trained the final Stage 1 model on the most detectable 80% of proteins, and "
        f"tested it on the least detectable 20% to evaluate whether performance degraded for "
        f"hard-to-detect proteins.",
        log, "Methods 2.5: validation run on final models, both stages permuted")

    # --- Results 3.1 first paragraph: CI + permutation ----------------------
    p = find_paragraph(doc, "Permutation tests (1,000 label-shuffling iterations each)", "results permutation")
    tracked_replace(
        p,
        "improved Stage 1 performance to AUC = 0.7088 with MCC = 0.275 (Table 1a; Figure 2A,B).",
        f"improved Stage 1 performance to AUC = 0.7088 (bootstrap 95% CI: "
        f"{b1['AUC']['lo']:.3f}-{b1['AUC']['hi']:.3f}) with MCC = 0.275 (95% CI: "
        f"{b1['MCC']['lo']:.3f}-{b1['MCC']['hi']:.3f}) (Table 1a; Figure 2A,B).",
        log, "Results 3.1: Stage 1 bootstrap CIs")
    tracked_replace(
        p,
        "Permutation tests (1,000 label-shuffling iterations each) yielded null distributions "
        "with mean AUC = 0.500 for both stages (Stage 1 empirical p < 0.001; Stage 2 empirical "
        "p < 0.001; Figure 2C), confirming",
        f"Permutation tests ({n_perm:,} label-shuffling iterations per stage, retraining the "
        f"final non-sequence models) yielded null distributions with mean AUC = "
        f"{s1['null_mean']:.3f} (SD {s1['null_sd']:.3f}) for Stage 1 and "
        f"{s2['null_mean']:.3f} (SD {s2['null_sd']:.3f}) for Stage 2; no permuted model "
        f"approached the observed AUCs of 0.7088 and 0.7533 (empirical {both_p} for both "
        f"stages; Figure 2C), confirming",
        log, "Results 3.1: permutation results for final models, both stages")

    # --- Results 3.1: Platt sentence ----------------------------------------
    p = find_paragraph(doc, "Platt calibration (sigmoid scaling)", "results platt")
    tracked_replace(
        p,
        "Platt calibration (sigmoid scaling) on the non-sequence model did not improve the "
        "Brier score (0.197 uncalibrated versus 0.206 calibrated), indicating that the default "
        "XGBoost probabilities are already reasonably well-calibrated for this task.",
        "Platt calibration (sigmoid scaling) on the non-sequence model did not improve the "
        "Brier score (0.197 uncalibrated versus 0.206 calibrated in the calibration experiment, "
        "which refits the base model on the full training fold), so no post-hoc calibration "
        "was applied; the absolute calibration of the final model is examined below.",
        log, "Results 3.1: Platt sentence no longer claims good calibration")

    # --- Results 3.1: threshold / MNAR / Brier paragraph --------------------
    p = find_paragraph(doc, "Threshold sensitivity analysis revealed a monotonic increase", "results robustness")
    old = p.text
    new = (
        f"Threshold sensitivity analysis showed that Stage 1 AUC of the final model increased "
        f"with more stringent fold-change definitions, from {t05:.3f} at the |log2FC| > 0.5 "
        f"threshold used in the main analysis to {peak:.3f} at |log2FC| > {peak_t:.1f}, and then "
        f"fluctuated between {tail_lo:.2f} and {tail_hi:.2f} at the most extreme thresholds, where "
        f"few DE proteins remain (N = 106 at |log2FC| > 1.5) and estimates become unstable. This "
        f"pattern is consistent with a genuine biological signal: strongly dysregulated proteins "
        f"are more likely to possess distinguishing intrinsic properties. An MNAR simulation that "
        f"trained the final Stage 1 model on the easy-to-detect 80% of proteins (N = "
        f"{mn['n_easy']:,}) and tested it on the hard-to-detect 20% (N = {mn['n_hard']}) gave "
        f"AUC = {mn['mnar_auc']:.3f} on the hard-to-detect subset, compared with "
        f"{mn['std_auc']:.3f} under standard cross-validation (Supplementary Table S4), "
        f"indicating no measurable loss of predictive signal for lower-detectability proteins "
        f"within the detected proteome. The pooled cross-validated predictions of the final "
        f"Stage 1 model had a Brier score of {v['brier']:.3f}, compared with "
        f"{v['brier_const']:.3f} for a constant predictor at the {base_pct} DE base rate "
        f"(Supplementary Table S4); the model is therefore discriminative but only weakly "
        f"calibrated in absolute terms."
    )
    tracked_replace(p, old, new, log, "Results 3.1: threshold, MNAR and Brier from final model")

    # --- Results 3.2: SHAP table citation -----------------------------------
    p = find_paragraph(doc, "SHAP attribution on the final Stage 1 model.", "results shap S2")
    tracked_replace(p, " (0.147). Additional high-ranking features",
                    " (0.147; full rankings in Supplementary Table S2). Additional high-ranking features",
                    log, "Results 3.2: cite Table S2")

    # --- Results 3.2: Stage 2 ablation -> Table S5 --------------------------
    p = find_paragraph(doc, "Stage 2 yielded the same qualitative pattern.", "results S5")
    tracked_replace(p, "reduced AUC to 0.679 (p = 0.0015).",
                    "reduced AUC to 0.679 (p = 0.0015; Supplementary Table S5).",
                    log, "Results 3.2: cite Table S5")

    # --- Results 3.3: GO-slim baselines -> Table S6 -------------------------
    p = find_paragraph(doc, "GO-slim-only XGBoost baselines.", "results S6")
    tracked_replace(p, "below the Optuna-tuned final model (AUC = 0.7088).",
                    "below the Optuna-tuned final model (AUC = 0.7088; Supplementary Table S6).",
                    log, "Results 3.3: cite Table S6")

    # --- Results 3.4: cross-dataset -> Table S3 -----------------------------
    p = find_paragraph(doc, "yielded a mean AUC of 0.696 (range", "results S3")
    tracked_replace(p, "yielded a mean AUC of 0.696 (range: 0.585-0.820).",
                    "yielded a mean AUC of 0.696 (range: 0.585-0.820; Supplementary Table S3).",
                    log, "Results 3.4: cite Table S3")

    # --- Methods 2.2: feature table -> Table S1 -----------------------------
    p = find_paragraph(doc, "a total of 1,176 raw features were computed", "methods S1")
    tracked_replace(p, "detectability proxies, and pathway context.",
                    "detectability proxies, and pathway context (Supplementary Table S1).",
                    log, "Methods 2.2: cite Table S1")

    # --- Discussion: MNAR sentence ------------------------------------------
    p = find_paragraph(doc, "The MNAR simulation (Section 3.1)", "discussion MNAR")
    tracked_replace(
        p,
        "The MNAR simulation (Section 3.1), which showed only a modest AUC drop from 0.683 to "
        "0.636 for hard-to-detect proteins, provides initial evidence that some learned signal "
        "extends across the detectability spectrum,",
        f"The MNAR simulation (Section 3.1), in which the final model trained on the most "
        f"detectable 80% of proteins performed as well on the least detectable 20% (AUC "
        f"{mn['mnar_auc']:.3f} versus {mn['std_auc']:.3f}), provides initial evidence that the "
        f"learned signal extends across the detectability spectrum of the detected proteome,",
        log, "Discussion: MNAR numbers from final model")

    # --- Discussion: stale SHAP rank ----------------------------------------
    p = find_paragraph(doc, "The fourth-ranked feature, number of detected PPI neighbors", "discussion SHAP")
    tracked_replace(p,
                    "The fourth-ranked feature, number of detected PPI neighbors (mean |SHAP| = 0.079),",
                    "The second-ranked Stage 1 feature, number of detected PPI neighbors (mean |SHAP| = 0.237),",
                    log, "Discussion: SHAP rank/value of ppi_n_detected_neighbors")

    # --- Limitation (6) ------------------------------------------------------
    p = find_paragraph(doc, "(6) Moderate absolute performance.", "limitation 6")
    tracked_replace(p,
                    "The Brier score near 0.20 and the low MCC values",
                    f"The Brier score of {v['brier']:.3f}, barely below the {v['brier_const']:.3f} "
                    f"of a constant base-rate predictor, and the low MCC values",
                    log, "Limitation 6: Brier in context")

    # --- Limitation (8) ------------------------------------------------------
    p = find_paragraph(doc, "(8) Calibration.", "limitation 8")
    tracked_replace(
        p,
        " Predicted probabilities show moderate calibration (Brier score = 0.197); Platt scaling "
        "did not improve calibration (Brier = 0.206), suggesting the default XGBoost "
        "probabilities are already near-optimal for this task.",
        f" The pooled cross-validated predictions of the final Stage 1 model have a Brier score "
        f"of {v['brier']:.3f}, versus {v['brier_const']:.3f} for a constant predictor at the "
        f"{base_pct} DE base rate; the model therefore ranks proteins usefully (AUC = 0.7088) but "
        f"its probabilities carry little absolute calibration information. Platt scaling did not "
        f"improve the Brier score (0.197 uncalibrated versus 0.206 calibrated in the calibration "
        f"experiment), so predicted probabilities should be treated as relative scores rather "
        f"than calibrated probabilities.",
        log, "Limitation 8: honest calibration statement")

    # --- Figure 2 legend -----------------------------------------------------
    p = find_paragraph(doc, "Figure 2. Within-dataset model performance and robustness.", "figure 2 legend")
    tracked_replace(
        p,
        "(C) Permutation-test null distribution (1,000 label shuffles; mean null AUC = 0.500) "
        "with the observed AUC indicated. (D) Threshold sensitivity analysis showing how Stage 1 "
        "AUC varies with the |log2FC| threshold used to define differential expression.",
        f"(C) Permutation-test null distributions for the final Stage 1 (mean null AUC = "
        f"{s1['null_mean']:.3f}) and Stage 2 (mean null AUC = {s2['null_mean']:.3f}) "
        f"non-sequence models ({n_perm:,} label shuffles per stage), with the observed AUCs "
        f"(0.7088 and 0.7533) indicated; empirical {both_p} for both stages. (D) Threshold "
        f"sensitivity analysis showing how Stage 1 AUC of the final non-sequence model varies "
        f"with the |log2FC| threshold used to define differential expression.",
        log, "Figure 2 legend: panels C and D")


# ---------------------------------------------------------------------------
# 4. Supplementary Table S4
# ---------------------------------------------------------------------------

def write_table_s4(v):
    mn = v["mnar"]
    s1, s2 = v["perm"]["stage1"], v["perm"]["stage2"]
    b1 = v["boot"]["stage1"]
    rows = [
        ("Permutation test", "Stage 1 observed AUC (final non-sequence model)", "", f"{s1['observed']:.4f}",
         f"{v['n_perm']:,} label shuffles; null mean {s1['null_mean']:.3f}, SD {s1['null_sd']:.3f}; empirical p = {s1['p']:.3f}"),
        ("Permutation test", "Stage 2 observed AUC (final non-sequence model)", "", f"{s2['observed']:.4f}",
         f"{v['n_perm']:,} label shuffles; null mean {s2['null_mean']:.3f}, SD {s2['null_sd']:.3f}; empirical p = {s2['p']:.3f}"),
        ("Bootstrap", "Stage 1 AUC 95% CI", "", f"{b1['AUC']['lo']:.3f}-{b1['AUC']['hi']:.3f}", "1,000 resamples of pooled held-out predictions"),
        ("Bootstrap", "Stage 1 MCC 95% CI", "", f"{b1['MCC']['lo']:.3f}-{b1['MCC']['hi']:.3f}", "1,000 resamples of pooled held-out predictions"),
        ("MNAR simulation", "Easy-to-detect training subset", f"{mn['n_easy']:,}", "", "Most detectable 80% of proteins (tryptic peptide count, GRAVY) used for training"),
        ("MNAR simulation", "Hard-to-detect test subset", f"{mn['n_hard']}", "", "Least detectable 20% of proteins used for testing"),
        ("MNAR simulation", "Standard cross-validation AUC", "", f"{mn['std_auc']:.3f}", "Reference performance of the final Stage 1 model before detectability-based partitioning"),
        ("MNAR simulation", "Hard-to-detect MNAR AUC", "", f"{mn['mnar_auc']:.3f}", "Performance on lower-detectability proteins"),
        ("MNAR simulation", "AUC change (standard minus MNAR)", "", f"{mn['drop']:+.3f}", "No measurable loss under detectability shift"),
        ("Calibration analysis", "Brier score, pooled CV predictions of final Stage 1 model", "", f"{v['brier']:.3f}", "Lower values indicate better probability calibration"),
        ("Calibration analysis", f"Brier score, constant predictor at DE base rate ({100 * v['base_rate']:.1f}%)", "", f"{v['brier_const']:.3f}", "Reference: predicting the base rate for every protein"),
        ("Calibration analysis", "Brier score after Platt calibration (calibration experiment)", "", "0.206", "Platt scaling did not improve on the uncalibrated refit (0.197)"),
    ]
    md = ["# Table S4. Robustness and calibration checks (final 164-feature non-sequence models)", "",
          "| Analysis | Subset or metric | N | Value | Interpretation |", "|---|---|---:|---:|---|"]
    md += [f"| {a} | {b} | {n} | {val} | {interp} |" for a, b, n, val, interp in rows]
    md += ["", "Sources: `results/ucec/reports/within_validation_report.md` "
               "(04_validate_within.py, --model-variant improved) and "
               "`results/ucec/reports/model_improvement_report.md` (Platt experiment)."]
    (SUPP_DIR / "Table_S4_robustness_calibration.md").write_text("\n".join(md) + "\n")

    import csv
    with open(SUPP_DIR / "Table_S4_robustness_calibration.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Analysis", "Subset_or_metric", "N", "Value", "Interpretation", "Source"])
        for a, b, n, val, interp in rows:
            src = "model_improvement_report.md" if "Platt" in b else "within_validation_report.md"
            w.writerow([a, b, n, val, interp, src])
    with open(SUPP_DIR / "Table_S4_robustness_calibration_manuscript.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Analysis", "Metric_or_subset", "N", "Value", "Interpretation"])
        for a, b, n, val, interp in rows:
            w.writerow([a, b, n, val, interp])


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docx", default=str(DEFAULT_DOCX))
    ap.add_argument("--report", default=str(REPORT))
    args = ap.parse_args()

    v = parse_report(Path(args.report))
    for k in ("stage1", "stage2"):
        if k not in v["perm"]:
            raise SystemExit(f"Permutation results for {k} missing from {args.report}; "
                             f"run 04_validate_within.py first.")
    print("Parsed validation numbers:")
    for k, val in v.items():
        print(f"  {k}: {val}")

    src = Path(args.docx)
    out = src.with_name(src.stem + "_validation_update.docx")
    doc = Document(str(src))
    log = []
    apply_edits(doc, v, log)
    doc.save(str(out))
    print(f"\nSaved tracked-change manuscript: {out}")

    write_table_s4(v)
    print(f"Rewrote Supplementary Table S4 files in {SUPP_DIR}")

    lines = [f"# Validation-update changelog ({dt.date.today().isoformat()})", "",
             f"Source docx: `{src.name}`  ", f"Output docx: `{out.name}` (all edits as tracked changes, author \"{AUTHOR}\")  ",
             f"Numbers from: `{Path(args.report).relative_to(BASE)}`", "",
             "| # | Location | Old text | New text |", "|---|---|---|---|"]
    for i, (ctx, old, new) in enumerate(log, 1):
        esc = lambda s: s.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {i} | {ctx} | {esc(old)} | {esc(new)} |")
    lines += ["", "## Not changed (needs author decision)", "",
              "- Title: the docx carries a tracked change from \"... Across Cancer Types\" to "
              "\"... and Undetected-Protein Prioritization\". The new title sits awkwardly with the "
              "abstract's closing sentence that the work is not a prioritization tool.",
              "- Author Contributions and Acknowledgements placeholders.",
              "- Table 1a Brier (0.210) is now consistent with the text; Table 1a is otherwise untouched.",
              "- Section 3.4 LOCO Table 4 and Table S3 already agree.",
              "- limma robustness paragraph (insert_robustness_text.txt) not yet inserted."]
    (MANUSCRIPT_DIR / "validation_update_changelog.md").write_text("\n".join(lines) + "\n")
    print(f"Changelog: {MANUSCRIPT_DIR / 'validation_update_changelog.md'}")
    print(f"\n{len(log)} tracked replacements applied.")


if __name__ == "__main__":
    main()
