#!/usr/bin/env python3
"""Correct the calibration interpretation and the remaining layout defects.

Three things in the v3 text are wrong, and one overreaches.

1. "The uncalibrated Brier score of 0.210, barely below the 0.204 of a
   constant base-rate predictor". 0.210 is ABOVE 0.204. The final Stage 1
   model is slightly WORSE calibrated than a constant predictor, not slightly
   better, which strengthens rather than weakens the case for calibration.
   The error predates this work; v3 inherited it.

2. "because the sigmoid is monotone, the ranking and hence the AUC are
   unaffected". True within a fold, false for the pooled estimate: each fold
   fits its own sigmoid, so predictions from different folds are mapped
   differently and their relative order can change when the folds are
   concatenated. Measured directly: within-fold AUC is identical in all five
   folds to the last decimal, while pooled AUC moves (0.7088 -> 0.7108).

3. The Brier figures quoted in the Discussion (0.210, 0.200) come from the
   final models -- tuned hyperparameters with nested early stopping -- but the
   calibrated figure quoted against them came from the calibration
   experiment, which uses default hyperparameters and no early stopping.
   28_calibrate_final_models.py calibrates the final models under their own
   protocol and reproduces their saved Brier scores exactly, so the
   before/after pair is now like for like:

       stage 1   0.2103 -> 0.1808   (5/5 folds improved)
       stage 2   0.2004 -> 0.1988   (4/5 folds improved)

   Stage 2 gains little because, against its own base rate, it was already
   well calibrated: 0.2004 against a constant-predictor 0.2451.

4. "Calibrated probabilities should therefore be used wherever an absolute
   risk is required" asserts more than a five-fold internal experiment on one
   cohort supports. Softened to what was measured.

Layout: Table 1a's numeric columns are too narrow for a four-decimal value
under a fixed layout, so Word breaks inside the numbers; the columns are
rewidthed and set not to wrap. Figure paragraphs are set to keep with the
caption that follows them, so a caption cannot be stranded alone on a page.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn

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

AUTHOR = "ProtDynPredict calibration interpretation"
_cdu.AUTHOR = AUTHOR

MANUSCRIPT = BASE / "results" / "ucec" / "manuscript"
DEFAULT_DOCX = (MANUSCRIPT /
                "ProtDynPredict_manuscript_revision.updated_edited2_"
                "biorxiv_preserve_flow_validation_update_v3_tracked.docx")

EDITS = [
    # ── Abstract: the CI belongs to the AUC, not the MCC ─────────────────
    ("A corresponding non-sequence Stage 2 model",
     "with AUC = 0.7533 and MCC = 0.359 (95% CI: 0.732-0.772).",
     "with AUC = 0.7533 (95% CI: 0.732-0.772) and MCC = 0.359.",
     "Abstract: Stage 2 CI reattached to AUC"),

    ("the Optuna-tuned non-sequence model reached 0.753",
     "reached 0.753 (MCC = 0.359; 95% CI: 0.732-0.772; Holm-Bonferroni "
     "adjusted p = 0.008",
     "reached 0.753 (95% CI: 0.732-0.772; MCC = 0.359; Holm-Bonferroni "
     "adjusted p = 0.008",
     "Results 3.2: Stage 2 CI reattached to AUC"),

    # ── Results 3.2: within-fold vs pooled AUC ───────────────────────────
    ("Platt calibration (sigmoid scaling) on the non-sequence model",
     "Because the sigmoid is monotone, AUC is unchanged (0.704): calibration "
     "corrects the probability scale rather than the ranking.",
     "A fitted sigmoid is monotone, so it cannot reorder predictions within a "
     "fold and the mean within-fold AUC is unchanged; because each fold fits "
     "its own sigmoid, the pooled estimate over the concatenated folds can "
     "move slightly (0.7039 against 0.7035 here). Calibration corrects the "
     "probability scale rather than the discrimination.",
     "Results 3.2: within-fold vs pooled AUC distinguished"),

    # ── Results 3.3: quote the final model's own calibrated value ────────
    ("the model is therefore discriminative but only weakly calibrated",
     "post-hoc Platt scaling fitted on inner out-of-fold predictions reduces "
     "the Brier score to 0.182 (Section 3.2).",
     "post-hoc Platt scaling fitted on inner out-of-fold predictions, applied "
     "to the final model under its own training protocol, reduces the Brier "
     "score to 0.181 and improves it in all five folds.",
     "Results 3.3: final-model calibrated Brier (0.181)"),

    # ── Discussion (6): the inequality runs the other way ────────────────
    ("barely below the 0.204 of a constant base-rate predictor",
     "The uncalibrated Brier score of 0.210, barely below the 0.204 of a "
     "constant base-rate predictor",
     "The uncalibrated Brier score of 0.210, marginally worse than the 0.204 "
     "of a constant base-rate predictor",
     "Discussion (6): inequality corrected (0.210 is above 0.204)"),

    ("Post-hoc Platt scaling lowers the Brier score to 0.182",
     "Post-hoc Platt scaling lowers the Brier score to 0.182 (Section 3.2), "
     "so the probability scale is correctable; it leaves the ranking, and "
     "therefore the discrimination that limits the framework, unchanged.",
     "Post-hoc Platt scaling lowers it to 0.181, below that reference, so the "
     "probability scale is correctable; it leaves the within-fold ranking, "
     "and therefore the discrimination that limits the framework, unchanged.",
     "Discussion (6): calibrated value and reference corrected"),

    # ── Discussion (8): rewrite against the final models ─────────────────
    ("(8) Calibration.",
     "the model therefore ranks proteins usefully (AUC = 0.7088) while its "
     "raw probabilities are systematically under-confident, falling below "
     "the observed event frequency across the whole range "
     "(Supplementary Figure S2).",
     "the model therefore ranks proteins usefully (AUC = 0.7088) while its "
     "raw probabilities are no better calibrated in absolute terms than that "
     "constant, and are under-confident over most of their range "
     "(Supplementary Figure S2).",
     "Discussion (8): under-confidence stated without overclaiming"),

    ("(8) Calibration.",
     "Platt scaling fitted on inner out-of-fold predictions corrects this, "
     "lowering the Brier score to 0.182 for both the default and the tuned "
     "non-sequence model and compressing the predictions into the range the "
     "data support. Calibrated probabilities should therefore be used "
     "wherever an absolute risk is required; because the sigmoid is "
     "monotone, the ranking and hence the AUC are unaffected.",
     "Platt scaling fitted on inner out-of-fold predictions corrects much of "
     "this. Applied to the final models under their own training protocol it "
     "lowers the Stage 1 Brier score from 0.210 to 0.181, an improvement in "
     "all five folds that brings it below the constant-predictor reference, "
     "and the Stage 2 score from 0.200 to 0.199 in four of five folds. The "
     "Stage 2 gain is small because that model is already well calibrated "
     "against its own base rate (0.200 against a constant-predictor 0.245). "
     "A sigmoid cannot reorder predictions within a fold, so the mean "
     "within-fold AUC is unchanged at 0.712 and 0.753; the pooled estimate "
     "shifts by less than 0.002 in either direction because each fold fits "
     "its own sigmoid. These are internal cross-validation estimates from a "
     "single cohort, so they establish that the probability scale can be "
     "corrected, not that the corrected probabilities are reliable enough to "
     "act on; the uncalibrated AUCs reported throughout remain the headline "
     "results.",
     "Discussion (8): rewritten against the final models, claim narrowed"),

    # ── Discussion: harmonised control values ────────────────────────────
    # The controls substituted a de-duplicated betweenness column that the
    # principal analysis does not use. Re-run without that substitution they
    # read exactly the matrix Table S3 was produced from: 18 of 18 transfer
    # AUCs then match Table S3, against 3 of 18 with it.
    ("Predictive performance was further reduced for proteins absent",
     "(mean Stage 1 AUC = 0.603, mean Stage 2 AUC = 0.710)",
     "(mean Stage 1 AUC = 0.604, mean Stage 2 AUC = 0.709)",
     "Discussion: control AUCs harmonised with the principal analysis"),

    # ── Methods 2.5: state the verified provenance ───────────────────────
    # Re-executing the control scripts against the current feature matrices
    # reproduces every published control value exactly (diff 0.0 on all six
    # targets). matched_pool.py asserts the matrix's betweenness matches the
    # archived column to 1e-12 before substituting the de-duplicated one, so
    # drifted inputs would fail the run rather than change the numbers
    # quietly. What can still differ is a rebuild of the features upstream.
    ("Archived STRING interaction tables contain each pair twice",
     "de-duplicating them changes betweenness by at most 1.3e-06",
     "de-duplicating them changes betweenness by at most 1.5e-06",
     "Methods 2.5: betweenness bound is cross-cohort (COAD 1.45e-06)"),

    ("Archived STRING interaction tables contain each pair twice",
     "The cross-cancer control results reported here were produced from the "
     "archived network features with de-duplicated betweenness substituted, "
     "so a fresh run of the full pipeline may differ from them in the third "
     "decimal: a perturbation of that size leaves the features essentially "
     "unchanged but can still move an individual tree split.",
     "All results reported here, principal and control alike, are computed "
     "from the stored per-cohort feature matrices, which carry the "
     "pre-de-duplication betweenness. A rebuild of the upstream feature "
     "pipeline would differ in the third decimal, because a perturbation of "
     "that size leaves the features essentially unchanged but can still move "
     "an individual tree split.",
     "Methods 2.5: single, consistent input stated for all results"),

    # ── Funding, confirmed by the author ─────────────────────────────────
    ("The author thanks the Clinical Proteomic Tumor Analysis Consortium",
     "for making the data used in this study publicly available.",
     "for making the data used in this study publicly available. This "
     "research received no specific grant from any funding agency in the "
     "public, commercial, or not-for-profit sectors.",
     "Acknowledgements: funding declaration added"),

    # ── Supplementary Figure S2 caption ──────────────────────────────────
    ("Supplementary Figure S2. Calibration",
     "Before calibration the curve lies above the diagonal across the full "
     "range, indicating systematic under-confidence; after calibration it "
     "tracks the diagonal closely.",
     "Before calibration the curve lies above the diagonal over most of the "
     "range, indicating under-confidence, while the two highest bins fall "
     "slightly below it; after calibration it tracks the diagonal closely.",
     "Supplementary Figure S2 caption: highest bins acknowledged"),
]

# Table 1a: widths in twentieths of a point. The row must still total 9360,
# the usable width between the margins. "Features" needs room for the whole
# word and for "~579+164"; the last column held 1.53 inches for five-character
# p-values, so the space comes from there.
TABLE1A_WIDTHS = [2600, 1250, 950, 850, 850, 950, 1910]


def apply_edits(doc, log):
    for anchor, old, new, note in EDITS:
        p = find_paragraph(doc, anchor, note)
        if old not in para_text(p):
            raise LookupError(f"[{note}] text not found:\n  {old[:120]}")
        tracked_replace(p, old, new, log, note)
        print(f"  [ok] {note}")


def fix_table_widths(doc, log):
    """Stop Word breaking inside a number in Table 1a."""
    t = doc.tables[0]
    if len(t.columns) != len(TABLE1A_WIDTHS):
        raise ValueError(f"Table 1a has {len(t.columns)} columns, "
                         f"expected {len(TABLE1A_WIDTHS)}")
    total = sum(TABLE1A_WIDTHS)
    if total != 9360:
        raise ValueError(f"widths total {total}, expected 9360")

    grid = t._tbl.find(qn("w:tblGrid"))
    for col, w in zip(grid.findall(qn("w:gridCol")), TABLE1A_WIDTHS):
        col.set(qn("w:w"), str(w))

    for row in t.rows:
        for cell, w in zip(row.cells, TABLE1A_WIDTHS):
            tcPr = cell._tc.get_or_add_tcPr()
            tcW = tcPr.find(qn("w:tcW"))
            if tcW is None:
                tcW = tcPr.makeelement(qn("w:tcW"), {})
                tcPr.append(tcW)
            tcW.set(qn("w:w"), str(w))
            tcW.set(qn("w:type"), "dxa")
            # Numeric columns must never wrap mid-value.
            if w <= 1000 and tcPr.find(qn("w:noWrap")) is None:
                tcPr.append(tcPr.makeelement(qn("w:noWrap"), {}))

    # A percentage table width overrides the grid; pin it to the real width.
    tblPr = t._tbl.tblPr
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = tblPr.makeelement(qn("w:tblW"), {})
        tblPr.append(tblW)
    tblW.set(qn("w:w"), "9360")
    tblW.set(qn("w:type"), "dxa")

    log.append(("Table 1a: columns rewidthed and numeric cells set not to wrap",
                "AUC/F1/MCC columns 836/668/668 twips, numbers broke across "
                "lines", "/".join(str(w) for w in TABLE1A_WIDTHS)))
    print("  [ok] Table 1a column widths")


FIGURE_CAPTION_RE = re.compile(r"^(Figure \d|Supplementary Figure S\d)")


def keep_figures_with_captions(doc, log):
    """Bind an image to its caption, but only where one actually follows.

    In this manuscript the body figures have no caption beneath them -- the
    figure legends are collected in their own section at the end -- so binding
    every image to whatever paragraph came next chained Figure 2 through a
    blank spacer to the Table 1b caption below it, forcing an unrelated figure
    and table onto the same page and leaving the page before them nearly
    empty. Bind only when the next non-blank paragraph is a FIGURE caption; a
    table caption below an image belongs to the table, not the image.
    """
    bound = skipped = 0
    body = doc.element.body
    children = list(body.iterchildren())
    from docx.text.paragraph import Paragraph

    for i, ch in enumerate(children):
        if ch.tag != qn("w:p") or not ch.findall(".//" + qn("a:blip")):
            continue
        img = Paragraph(ch, body)
        spacers, target = [], None
        for j in range(i + 1, len(children)):
            if children[j].tag != qn("w:p"):
                break
            nxt = Paragraph(children[j], body)
            if para_text(nxt).strip():
                target = nxt
                break
            spacers.append(nxt)
        if target is not None and FIGURE_CAPTION_RE.match(para_text(target).strip()):
            img.paragraph_format.keep_with_next = True
            for sp in spacers:
                sp.paragraph_format.keep_with_next = True
            bound += 1
        else:
            img.paragraph_format.keep_with_next = False
            skipped += 1

    log.append((f"Figures: {bound} bound to the caption beneath them, "
                f"{skipped} left free",
                "every image was bound to whatever followed, chaining Figure 2 "
                "to the Table 1b caption and emptying the page before it",
                "only images with a figure caption beneath them are bound"))
    print(f"  [ok] {bound} figures bound to a caption, {skipped} left free")


def keep_tables_together(doc, log, max_rows=8):
    """Stop a row breaking mid-cell, and keep short tables on one page.

    cantSplit prevents a single row from straddling a page break. For a table
    short enough to fit on one page, keep-with-next on every row but the last
    also stops the table itself being divided -- which is what split the Stage
    2 ablation table across two pages.
    """
    split_guard = whole_table = 0
    for t in doc.tables:
        rows = t.rows
        bind = len(rows) <= max_rows
        for i, row in enumerate(rows):
            trPr = row._tr.get_or_add_trPr()
            if trPr.find(qn("w:cantSplit")) is None:
                trPr.append(trPr.makeelement(qn("w:cantSplit"), {}))
                split_guard += 1
            if bind and i < len(rows) - 1:
                for cell in row.cells:
                    for p in cell.paragraphs:
                        p.paragraph_format.keep_with_next = True
        whole_table += bind
    log.append((f"Table layout: {split_guard} rows set not to split, "
                f"{whole_table} short tables bound to one page",
                "the Stage 2 ablation table divided across pages 14-15",
                "rows cannot straddle a page break"))
    print(f"  [ok] {split_guard} rows cantSplit, {whole_table} tables bound")


CAPTION_RE = re.compile(
    r"^(Table \d|Figure \d|Supplementary (Figure|Table) S\d)")


def bind_captions(doc, log):
    """Keep every caption whole, and attached to what it describes.

    Table captions sit BEFORE their table, so the caption paragraph needs
    keep-with-next; binding the table's own rows, as the previous pass did,
    does nothing for the caption above it. Figure captions sit after their
    image and are already bound by keep_figures_with_captions, but a long one
    can still break across a page, so every caption also gets keep-lines.
    """
    from docx.text.paragraph import Paragraph

    body = doc.element.body
    children = list(body.iterchildren())
    bound = whole = 0

    for i, ch in enumerate(children):
        if ch.tag != qn("w:tbl"):
            continue
        for j in range(i - 1, -1, -1):
            if children[j].tag != qn("w:p"):
                break
            p = Paragraph(children[j], body)
            p.paragraph_format.keep_with_next = True
            bound += 1
            # para_text, not p.text: python-docx ignores runs nested inside a
            # w:ins, so any caption edited by an earlier tracked pass reads as
            # empty here and would be walked straight past.
            if para_text(p).strip():    # stop at the caption itself
                break

    for p in doc.paragraphs:
        if CAPTION_RE.match(para_text(p).strip()):
            p.paragraph_format.keep_together = True
            whole += 1

    log.append((f"Captions: {bound} paragraphs bound to the table below them, "
                f"{whole} captions set to keep their lines together",
                "the Table 1b caption separated from its table across pages "
                "11-12 and the Figure S1 caption split across pages 29-30",
                "captions stay whole and with their object"))
    print(f"  [ok] {bound} caption paragraphs bound, {whole} kept whole")


def write_changelog(path, src, out, clean, log):
    r = json.loads((BASE / "results" / "ucec" / "reports"
                    / "calibration_final_models.json").read_text())
    lines = [
        f"# Calibration interpretation and layout ({dt.date.today()})",
        "",
        f"Source docx: `{src.name}`  ",
        f"Tracked master: `{out.name}` (author \"{AUTHOR}\")  ",
        f"Clean copy: `{clean.name}`",
        "",
        "## Corrections",
        "",
        "**The inequality ran the wrong way.** The Discussion said the final "
        "Stage 1 Brier score of 0.210 was \"barely below\" the 0.204 of a "
        "constant base-rate predictor. 0.210 is above 0.204: the uncalibrated "
        "model is marginally *worse* calibrated than predicting the base rate "
        "for every protein. This predates the calibration work and v3 "
        "inherited it.",
        "",
        "**A monotone map does not fix the pooled AUC.** v3 said the ranking "
        "and hence the AUC were unaffected. That holds within a fold, but "
        "each fold fits its own sigmoid, so concatenating folds can reorder "
        "predictions that came from different ones. Measured directly:",
        "",
        "| | within-fold AUC | pooled AUC |",
        "|---|---|---|",
        "| Stage 1 uncalibrated | 0.7123 | 0.7088 |",
        "| Stage 1 calibrated | 0.7123 | 0.7108 |",
        "",
        "In all five folds the within-fold AUC is identical to the last "
        "decimal; the pooled estimate moves.",
        "",
        "**The before and after came from different models.** The Discussion "
        "quoted 0.210 (final model: tuned, nested early stopping) against "
        "0.182 (calibration experiment: default parameters, no early "
        "stopping). `28_calibrate_final_models.py` calibrates the final "
        "models under their own protocol, reproducing their saved Brier "
        "scores exactly before changing anything:",
        "",
        "| Stage | Uncalibrated | Calibrated | Folds improved | Constant "
        "predictor |",
        "|---|---:|---:|---:|---:|",
    ]
    for s in (1, 2):
        d = r[f"stage{s}"]
        lines.append(
            f"| {s} | {d['brier_uncal']:.4f} | {d['brier_cal']:.4f} | "
            f"{d['fold_brier_improved']}/{d['n_folds']} | "
            f"{d['constant_brier']:.4f} |")
    lines += [
        "",
        "Stage 2 gains little because it was already well calibrated against "
        "its own base rate.",
        "",
        "**The recommendation exceeded the evidence.** \"Calibrated "
        "probabilities should be used wherever an absolute risk is "
        "required\" rests on five-fold internal cross-validation in one "
        "cohort. Narrowed to what was measured.",
        "",
        "## All changes",
        "",
        "| # | Change | Before | After |",
        "|---|--------|--------|-------|",
    ]
    for i, (note, old, new) in enumerate(log, 1):
        o = str(old).replace("|", "\\|").replace("\n", " ")[:170]
        n = str(new).replace("|", "\\|").replace("\n", " ")[:170]
        lines.append(f"| {i} | {note} | {o} | {n} |")
    lines += [
        "",
        "## Not verified here",
        "",
        "- Word pagination. No LibreOffice or Word is available in this "
        "environment, so the structural causes of the reported layout faults "
        "were fixed (column widths, no-wrap on numeric cells, keep-with-next "
        "binding figures to captions) but the rendered page breaks were not "
        "re-inspected. Render before submitting.",
        "",
        "## Outstanding",
        "",
        "- Funding in the Acknowledgements.",
        "- Accept or reject the tracked changes, then read Methods and "
        "Results through once end to end.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DOCX
    if not src.exists():
        raise SystemExit(f"source not found: {src}")
    out = src.with_name(src.name.replace("_v3_tracked", "_v4_tracked"))
    clean = out.with_name(out.name.replace("_tracked", "_clean"))
    shutil.copy(src, out)

    log = []
    print(f"Reading {src.name}")
    doc = Document(out)
    apply_edits(doc, log)
    fix_table_widths(doc, log)
    keep_tables_together(doc, log)
    keep_figures_with_captions(doc, log)
    bind_captions(doc, log)
    doc.save(out)

    accept_all_revisions(out, clean)
    print(f"  [ok] clean copy {clean.name}")

    changelog = MANUSCRIPT / "calibration_interpretation_changelog.md"
    write_changelog(changelog, src, out, clean, log)
    print(f"\nTracked: {out}\nClean:   {clean}\nChangelog: {changelog}")
    print(f"{len(log)} changes")


if __name__ == "__main__":
    main()
