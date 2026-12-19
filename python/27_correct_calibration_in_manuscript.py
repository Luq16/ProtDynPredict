#!/usr/bin/env python3
"""Propagate the corrected Platt calibration result into the manuscript.

The calibration experiment in 13_improved_model.py fitted the Platt sigmoid to
predictions the base model made for its own training rows. Those in-sample
probabilities sit near 0 and 1, so the fitted sigmoid was about three times too
steep (mean slope 8.2 against 2.6 on honest calibration data) and sharpened
held-out probabilities that needed shrinking. The reported conclusion -- that
Platt scaling degrades the Brier score -- was an artefact of the experiment.

With the sigmoid fitted to inner out-of-fold predictions the conclusion
reverses in all four configurations (25_calibration_recheck.py):

    stage  params    uncalibrated  published (in-sample)  corrected (OOF)
    1      default         0.1971                 0.2063           0.1818
    1      tuned           0.2000                 0.2038           0.1819
    2      default         0.2137                 0.2333           0.2036
    2      tuned           0.2257                 0.2454           0.2085

Stage 1 calibrated now sits below the 0.2041 of a constant predictor at the DE
base rate, which the uncalibrated model did not.

This pass writes the corrected result into Results, Discussion and the
supplementary captions, swaps the two supplementary diagnostics to their Stage
1 panels so figure and caption agree, and corrects a stale cross-cancer AUC.
Every edit is a tracked change; a clean all-revisions-accepted copy is written
beside the tracked master.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import shutil
import sys
import zipfile
from pathlib import Path

from docx import Document

BASE = Path(__file__).resolve().parent.parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, BASE / "python" / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_cdu = _load("_cdu", "18_update_manuscript_crossdataset.py")
_con = _load("_con", "21_consolidated_manuscript_pass.py")

para_text = _cdu.para_text
tracked_replace = _cdu.tracked_replace
find_paragraph = _cdu.find_paragraph
accept_all_revisions = _con.accept_all_revisions

AUTHOR = "ProtDynPredict calibration correction"
_cdu.AUTHOR = AUTHOR

MANUSCRIPT = BASE / "results" / "ucec" / "manuscript"
FIGURES = BASE / "results" / "ucec" / "figures"

DEFAULT_DOCX = (MANUSCRIPT /
                "ProtDynPredict_manuscript_revision.updated_edited2_"
                "biorxiv_preserve_flow_validation_update_v2_tracked.docx")

# ── Edits ────────────────────────────────────────────────────────────────
# (anchor paragraph substring, old text, new text, note)

EDITS = [
    # Methods: describe the procedure actually used.
    ("Calibration was assessed via the Brier score",
     "Calibration was assessed via the Brier score of the pooled held-out "
     "predictions, compared with the Brier score of a constant predictor at "
     "the observed DE base rate.",
     "Calibration was assessed via the Brier score of the pooled held-out "
     "predictions, compared with the Brier score of a constant predictor at "
     "the observed DE base rate. Post-hoc Platt scaling was evaluated by "
     "training the base model on the full training fold and fitting a "
     "sigmoid to inner out-of-fold predictions spanning that fold, generated "
     "under the same protein-family grouping, before applying the sigmoid to "
     "the held-out fold. Fitting the sigmoid to predictions the base model "
     "makes for its own training rows was avoided: those in-sample "
     "probabilities are near-deterministic, and the resulting mapping "
     "sharpens held-out probabilities rather than shrinking them.",
     "Methods: corrected description of the Platt procedure"),

    # Results, Stage 1.
    ("Platt calibration (sigmoid scaling) on the non-sequence model",
     "Platt calibration (sigmoid scaling) on the non-sequence model did not "
     "improve the Brier score (0.197 uncalibrated versus 0.206 calibrated in "
     "the calibration experiment, which refits the base model on the full "
     "training fold), so no post-hoc calibration was applied; the absolute "
     "calibration of the final model is examined below.",
     "Platt calibration (sigmoid scaling) on the non-sequence model improved "
     "the Brier score from 0.197 to 0.182, below the 0.204 of a constant "
     "predictor at the observed DE base rate. Because the sigmoid is "
     "monotone, AUC is unchanged (0.704): calibration corrects the "
     "probability scale rather than the ranking. The absolute calibration of "
     "the final model is examined below.",
     "Results 3.2: Stage 1 calibration reversed (0.197 -> 0.182)"),

    # Results, Stage 2.
    ("Platt calibration again did not help",
     "Platt calibration again did not help (Brier 0.214 uncalibrated versus "
     "0.233 calibrated), so the non-sequence Optuna-tuned classifier was "
     "adopted as the final Stage 2 model.",
     "Platt calibration likewise improved Stage 2 calibration (Brier 0.214 "
     "uncalibrated versus 0.204 calibrated), again without altering the "
     "ranking. The non-sequence Optuna-tuned classifier was adopted as the "
     "final Stage 2 model.",
     "Results 3.2: Stage 2 calibration reversed (0.214 -> 0.204)"),

    # Stale cross-cancer value, inconsistent with the range in the same section.
    ("whereas Stage 1 transfer was weakest for UCEC to LUAD",
     "UCEC to LUAD (AUC = 0.653)",
     "UCEC to LUAD (AUC = 0.650)",
     "Results 3.4: stale 0.653 corrected to 0.650 (Table S3)"),

    # Discussion point 6. The sentence spans a run boundary -- its first half
    # sits inside an earlier tracked insertion -- so it is corrected as two
    # single-run edits rather than one.
    ("The Brier score of 0.210, barely below the 0.204",
     "The Brier score of 0.210, barely below the 0.204 of a constant "
     "base-rate predictor",
     "The uncalibrated Brier score of 0.210, barely below the 0.204 of a "
     "constant base-rate predictor",
     "Discussion (6): Brier identified as uncalibrated"),

    ("The model demonstrates proof of concept",
     "The model demonstrates proof of concept rather than a "
     "deployment-ready predictor.",
     "Post-hoc Platt scaling lowers the Brier score to 0.182 (Section 3.2), "
     "so the probability scale is correctable; it leaves the ranking, and "
     "therefore the discrimination that limits the framework, unchanged. The "
     "model demonstrates proof of concept rather than a deployment-ready "
     "predictor.",
     "Discussion (6): calibration is correctable, discrimination is not"),

    # Discussion point 8.
    ("(8) Calibration.",
     "Platt scaling did not improve the Brier score (0.197 uncalibrated "
     "versus 0.206 calibrated in the calibration experiment), so predicted "
     "probabilities should be treated as relative scores rather than "
     "calibrated probabilities.",
     "Platt scaling fitted on inner out-of-fold predictions corrects this, "
     "lowering the Brier score to 0.182 for both the default and the tuned "
     "non-sequence model and compressing the predictions into the range the "
     "data support. Calibrated probabilities "
     "should therefore be used wherever an absolute risk is required; "
     "because the sigmoid is monotone, the ranking and hence the AUC are "
     "unaffected.",
     "Discussion (8): calibration now recommended rather than dismissed"),

    ("(8) Calibration.",
     "the model therefore ranks proteins usefully (AUC = 0.7088) but its "
     "probabilities carry little absolute calibration information.",
     "the model therefore ranks proteins usefully (AUC = 0.7088) while its "
     "raw probabilities are systematically under-confident, falling below "
     "the observed event frequency across the whole range "
     "(Supplementary Figure S2).",
     "Discussion (8): under-confidence stated precisely"),

    # Results 3.3: the final model's own calibration statement.
    ("the model is therefore discriminative but only weakly calibrated",
     "the model is therefore discriminative but only weakly calibrated in "
     "absolute terms.",
     "the model is therefore discriminative but only weakly calibrated in "
     "absolute terms; post-hoc Platt scaling fitted on inner out-of-fold "
     "predictions reduces the Brier score to 0.182 (Section 3.2).",
     "Results 3.3: final-model calibration qualified"),

    # Methods 2.5: "differs at that magnitude" reads as though a fresh run
    # would move the AUCs by 1.3e-06, which is the betweenness tolerance, not
    # the AUC tolerance. A perturbation that small can still flip a tree
    # split. State the provenance instead of implying a precision we have not
    # measured.
    ("Archived STRING interaction tables contain each pair twice",
     "de-duplicating them changes betweenness by at most 1.3e-06 and is "
     "applied in the current pipeline, so a fresh run differs from the "
     "reported values at that magnitude.",
     "de-duplicating them changes betweenness by at most 1.3e-06 and is "
     "applied in the current pipeline. The cross-cancer control results "
     "reported here were produced from the archived network features with "
     "de-duplicated betweenness substituted, so a fresh run of the full "
     "pipeline may differ from them in the third decimal: a perturbation of "
     "that size leaves the features essentially unchanged but can still move "
     "an individual tree split.",
     "Methods 2.5: network-input provenance stated precisely"),

    # Supplementary captions.
    ("Supplementary Figure S1. Model comparison.",
     "Supplementary Figure S1. Model comparison. Cross-validated AUC (left) "
     "and Brier score (right) for the candidate model configurations,",
     "Supplementary Figure S1. Model comparison for Stage 1 (DE versus "
     "unchanged). Cross-validated AUC (left) and Brier score (right) for the "
     "candidate model configurations,",
     "Supplementary Figure S1 caption: stage stated"),

    ("Supplementary Figure S2. Calibration",
     "Platt scaling degraded the Brier score from 0.206 to 0.233, so the "
     "uncalibrated model was retained.",
     "Platt scaling improved the Brier score from 0.197 to 0.182. Before "
     "calibration the curve lies above the diagonal across the full range, "
     "indicating systematic under-confidence; after calibration it tracks "
     "the diagonal closely. The sigmoid is fitted to inner out-of-fold "
     "predictions, so no calibration target is a prediction the base model "
     "made for a protein it was trained on.",
     "Supplementary Figure S2 caption: corrected direction and figures"),
]

# The two supplementary diagnostics were embedded from the Stage 2 runs while
# their captions describe Stage 1. Swap in the Stage 1 panels so that figure,
# caption and the Results text all refer to the same stage. S3 is genuinely a
# Stage 2 figure and is captioned as such, so it is left alone.
REEMBED = {
    "word/media/image7.png": (
        FIGURES / "model_comparison.png",
        "Supplementary Figure S1 showed the Stage 2 model comparison"),
    "word/media/image8.png": (
        FIGURES / "calibration_improved.png",
        "Supplementary Figure S2 showed the Stage 2 calibration curves, and "
        "predated the calibration fix"),
}


def reembed_figures(path: Path, log):
    with zipfile.ZipFile(path) as z:
        items = z.infolist()
        data = {i.filename: z.read(i.filename) for i in items}
    for served, (src, stale) in REEMBED.items():
        if served not in data:
            raise KeyError(f"{served} not present in {path.name}")
        if not src.exists():
            raise FileNotFoundError(src)
        data[served] = src.read_bytes()
        log.append((f"Re-embedded {src.name}", stale, src.name))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for i in items:
            z.writestr(i, data[i.filename])


def apply_edits(doc, log):
    for anchor, old, new, note in EDITS:
        p = find_paragraph(doc, anchor, note)
        before = para_text(p)
        if old not in before:
            raise LookupError(
                f"text to replace not found under anchor {anchor!r}:\n"
                f"  wanted: {old[:110]}...\n  have:   {before[:220]}...")
        tracked_replace(p, old, new, log, note)
        print(f"  [ok] {note}")


def write_changelog(path, src, out, clean, log):
    lines = [
        f"# Calibration correction ({dt.date.today()})",
        "",
        f"Source docx: `{src.name}`  ",
        f"Tracked master: `{out.name}` (author \"{AUTHOR}\")  ",
        f"Clean copy: `{clean.name}`",
        "",
        "## Why",
        "",
        "The calibration experiment in `13_improved_model.py` fitted the "
        "Platt sigmoid to predictions the base model made for rows it had "
        "itself been trained on. Boosted trees fit their training rows "
        "closely, so those probabilities sit near 0 and 1, and the sigmoid "
        "fitted to them was about three times too steep (mean slope 8.2 "
        "against 2.6 on honest calibration data). Applied to the validation "
        "fold it sharpened probabilities that needed shrinking, which made "
        "Platt scaling look harmful.",
        "",
        "Refitting the sigmoid on inner out-of-fold predictions reverses the "
        "conclusion in all four configurations:",
        "",
        "| Stage | Hyperparameters | Uncalibrated | Published (in-sample) "
        "| Corrected (out-of-fold) |",
        "|---|---|---:|---:|---:|",
        "| 1 | default | 0.1971 | 0.2063 | **0.1818** |",
        "| 1 | tuned | 0.2000 | 0.2038 | **0.1819** |",
        "| 2 | default | 0.2137 | 0.2333 | **0.2036** |",
        "| 2 | tuned | 0.2257 | 0.2454 | **0.2085** |",
        "",
        "Stage 1 calibrated now falls below the 0.2041 of a constant "
        "predictor at the DE base rate, which the uncalibrated model did "
        "not. The sigmoid is monotone, so AUC, and every rank-based result "
        "in the manuscript, is unchanged.",
        "",
        "The published pair was reproduced exactly by running the old "
        "procedure as a control, so the harness is validated against the "
        "code that produced the manuscript's numbers.",
        "",
        "## Changes",
        "",
        "| # | Change | Before | After |",
        "|---|--------|--------|-------|",
    ]
    for i, (note, old, new) in enumerate(log, 1):
        o = old.replace("|", "\\|").replace("\n", " ")
        n = new.replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {i} | {note} | {o} | {n} |")
    lines += [
        "",
        "## Not changed",
        "",
        "- The saved model bundles and the Optuna search were left alone, so "
        "the published Stage 1 AUC of 0.7088 and Stage 2 AUC of 0.7533 "
        "cannot have moved.",
        "- Supplementary Figure S3 is a Stage 2 figure captioned as one, so "
        "it was left as it was.",
        "",
        "## Outstanding",
        "",
        "- Funding in the Acknowledgements.",
        "- Accept or reject the tracked changes, then read the Methods and "
        "Results through once end to end.",
        "- Render and inspect the clean document before declaring it "
        "submission-ready.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DOCX
    if not src.exists():
        raise SystemExit(f"source not found: {src}")

    out = src.with_name(src.name.replace("_v2_tracked", "_v3_tracked"))
    clean = out.with_name(out.name.replace("_tracked", "_clean"))
    shutil.copy(src, out)

    log = []
    print(f"Reading {src.name}")
    doc = Document(out)
    apply_edits(doc, log)
    doc.save(out)

    reembed_figures(out, log)
    print(f"  [ok] re-embedded {len(REEMBED)} figures")

    accept_all_revisions(out, clean)
    print(f"  [ok] wrote clean copy {clean.name}")

    changelog = MANUSCRIPT / "calibration_correction_changelog.md"
    write_changelog(changelog, src, out, clean, log)

    print(f"\nTracked: {out}")
    print(f"Clean:   {clean}")
    print(f"Changelog: {changelog}")
    print(f"{len(log)} changes")


if __name__ == "__main__":
    main()
