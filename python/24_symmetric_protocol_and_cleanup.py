#!/usr/bin/env python3
"""Adopt a fully symmetric cross-cancer protocol, and clear the layout defects.

The protocol
------------
05_validate_cross.py pooled a LOCO model's hyperparameters with
`params = params or params_tn` over `sorted(datasets)`, so a pooled model
silently inherited the alphabetically first donor cohort's tuning. The tuned
values differ sharply between cohorts (max_depth 4-8, learning rate
0.017-0.118), and the choice is not cosmetic: held-out UCEC Stage 2 moves from
0.728 to 0.794 depending on which donor's values are used.

Alphabetical order is not a scientific justification, so the principal
analysis is now a single 136-feature panel with shared default
hyperparameters for every training configuration
(`--consistent-panel --default-params`):

    mean pairwise AUC 0.734   (tuned, mixed inheritance: 0.731)
    mean LOCO     AUC 0.778   (tuned, mixed inheritance: 0.764)

This also makes the headline comparable with the subsampling and coverage
controls, which already used default hyperparameters. Their reported values
(0.603 / 0.710 for proteins absent from both donors, and pooled training
beating the strongest single donor in one of six comparisons) are unchanged
and now share the headline's configuration.

Layout defects
--------------
    * 37 consecutive empty paragraphs between Methods and Results produced a
      blank page, and 13 more sat after the reference list.
    * Nine runs carried w:delText with no w:del parent, so a pasted citation
      block that pass 19 meant to delete was still visible after the
      references.
    * The Stage 2 ablation table was raw Markdown text, not a Word table.
    * The first page claimed trained models are available, contradicting
      Section 5.
    * Three charts sat after the figure legends with no captions. They are
      substantive -- model comparison, calibration, and the Stage 2 ablation
      -- so they are captioned as Supplementary Figures S1-S3 rather than
      dropped, and the third is re-embedded from its regenerated file so its
      labels no longer read "GO-slim".

Usage:
    venv/bin/python python/24_symmetric_protocol_and_cleanup.py [--docx PATH]
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import importlib.util
import sys
import zipfile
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

AUTHOR = "ProtDynPredict symmetric protocol"
_cdu.AUTHOR = AUTHOR

DEFAULT_DOCX = (BASE / "results" / "ucec" / "manuscript" /
                "ProtDynPredict_manuscript_revision.updated_edited2_"
                "biorxiv_preserve_flow_validation_update_submission_tracked"
                ".docx")

FIGURES = BASE / "results" / "ucec" / "figures"

# Leave-one-cancer-out results, symmetric protocol.
TABLE4 = {
    ("LUAD+UCEC", "DE vs Unchanged"): ("0.725", "0.742", "0.312"),
    ("LUAD+UCEC", "Up vs Down"):      ("0.910", "0.764", "0.641"),
    ("COAD+UCEC", "DE vs Unchanged"): ("0.688", "0.759", "0.265"),
    ("COAD+UCEC", "Up vs Down"):      ("0.863", "0.755", "0.588"),
    ("COAD+LUAD", "DE vs Unchanged"): ("0.698", "0.743", "0.283"),
    ("COAD+LUAD", "Up vs Down"):      ("0.780", "0.635", "0.422"),
}

STAGE2_ABLATION = [
    ("Condition", "Features", "AUC (mean +/- SD)", "Delta AUC"),
    ("All features", "1,163", "0.714 +/- 0.023", "0.000"),
    ("w/o Sequence", "164", "0.743 +/- 0.009", "+0.028"),
    ("w/o GO annotations", "1,013", "0.679 +/- 0.018", "-0.035"),
    ("w/o PPI network", "1,160", "0.705 +/- 0.025", "-0.009"),
    ("w/o Detectability", "1,153", "0.710 +/- 0.021", "-0.004"),
    ("w/o Pathway", "1,162", "0.708 +/- 0.014", "-0.006"),
]

SUPP_CAPTIONS = [
    "Supplementary Figure S1. Model comparison. Cross-validated AUC (left) "
    "and Brier score (right) for the candidate model configurations, "
    "including PCA+XGBoost, the non-sequence feature set, L1-penalised "
    "logistic regression, LightGBM, the Optuna-tuned non-sequence model, and "
    "its Platt-calibrated variant. Error bars are standard deviations across "
    "folds.",
    "Supplementary Figure S2. Calibration of the Stage 1 non-sequence model "
    "before (left) and after (right) Platt scaling. Platt scaling degraded "
    "the Brier score from 0.206 to 0.233, so the uncalibrated model was "
    "retained.",
    "Supplementary Figure S3. Stage 2 feature category ablation "
    "(up versus down, five-fold cross-validation, default XGBoost "
    "parameters). Removing GO annotations produces the largest loss "
    "(-0.035 AUC); removing sequence descriptors improves performance "
    "(+0.028 AUC).",
]


def adopt_symmetric(doc, log):
    p = find_paragraph(doc, "Cross-dataset evaluation across three CPTAC",
                       "Abstract")
    tracked_replace(p, "0.731 and 0.764", "0.734 and 0.778", log,
                    "Abstract: symmetric-protocol means")
    tracked_replace(p, "best leave-one-cancer-out AUC = 0.911",
                    "best leave-one-cancer-out AUC = 0.910", log,
                    "Abstract: best LOCO transfer")

    p = find_paragraph(doc, "cancer-type-agnostic properties", "Results 3.4")
    tracked_replace(
        p, "and held fixed across every training configuration",
        "and held fixed across every training configuration, with shared "
        "default XGBoost hyperparameters throughout so that no transfer "
        "depends on which cohort donated its tuning",
        log, "Results 3.4: state the hyperparameter protocol")
    tracked_replace(p, "0.731 (range: 0.653-0.878", "0.734 (range: 0.650-0.880",
                    log, "Results 3.4: pairwise mean and range")
    tracked_replace(p, "0.764 (range: 0.696-0.911", "0.778 (range: 0.688-0.910",
                    log, "Results 3.4: LOCO mean and range")

    p = find_paragraph(doc, "The strongest cross-dataset AUCs were Stage 2",
                       "Results 3.4: strongest transfers")
    tracked_replace(p, "LUAD+UCEC to COAD (AUC = 0.911)",
                    "LUAD+UCEC to COAD (AUC = 0.910)", log,
                    "Results 3.4: best LOCO transfer")
    tracked_replace(p, "LUAD to COAD (AUC = 0.878)",
                    "LUAD to COAD (AUC = 0.880)", log,
                    "Results 3.4: best pairwise transfer")
    tracked_replace(p, "COAD+UCEC to LUAD (AUC = 0.842)",
                    "COAD+UCEC to LUAD (AUC = 0.863)", log,
                    "Results 3.4: third strongest transfer")

    p = find_paragraph(doc, "Second, training on two cancer types yielded",
                       "Results 3.4: multi-cancer")
    tracked_replace(p, "mean LOCO AUC = 0.764 versus mean pairwise AUC = 0.731",
                    "mean LOCO AUC = 0.778 versus mean pairwise AUC = 0.734",
                    log, "Results 3.4: multi-cancer means")
    tracked_replace(p, "LUAD to COAD (AUC = 0.878)",
                    "LUAD to COAD (AUC = 0.880)", log,
                    "Results 3.4: strongest transfer in summary")
    tracked_replace(p, "LUAD to UCEC (AUC = 0.656)",
                    "LUAD to UCEC (AUC = 0.659)", log,
                    "Results 3.4: weakest Stage 1 transfer")
    tracked_replace(p, "LUAD+UCEC to COAD (AUC = 0.911)",
                    "LUAD+UCEC to COAD (AUC = 0.910)", log,
                    "Results 3.4: Figure 4B strongest transfer")

    p = find_paragraph(doc, "The refreshed cross-dataset analysis yielded",
                       "Discussion")
    tracked_replace(p, "mean pairwise AUC = 0.731; mean LOCO AUC = 0.764",
                    "mean pairwise AUC = 0.734; mean LOCO AUC = 0.778", log,
                    "Discussion: means")
    tracked_replace(p, "best LOCO AUC of 0.911", "best LOCO AUC of 0.910", log,
                    "Discussion: best LOCO transfer")
    tracked_replace(p, "best pairwise AUC of 0.878",
                    "best pairwise AUC of 0.880", log,
                    "Discussion: best pairwise transfer")

    p = find_paragraph(doc, "Figure 4. Cross-dataset generalization.",
                       "Figure 4 legend")
    tracked_replace(p, "mean LOCO AUC 0.764 vs pairwise 0.731",
                    "mean LOCO AUC 0.778 vs pairwise 0.734", log,
                    "Figure 4 legend: symmetric-protocol means")


    p = find_paragraph(doc, "Stored feature restrictions exist only for UCEC",
                       "Methods 2.5")
    tracked_replace(
        p,
        "All cross-cancer results reported here therefore use a single panel "
        "of these 136 non-sequence features for every training configuration. "
        "The subsampling and protein-coverage controls use the same panel "
        "with default XGBoost hyperparameters rather than the stored tuned "
        "values, and are not directly comparable with the tuned estimates "
        "above.",
        "All cross-cancer results reported here therefore use a single panel "
        "of these 136 non-sequence features together with shared default "
        "XGBoost hyperparameters for every training configuration, including "
        "the subsampling and protein-coverage controls. Per-cohort tuned "
        "hyperparameters were not carried into transfer experiments, because "
        "a model pooled over two donor cohorts has no principled claim on "
        "either cohort's tuned values; repeating the leave-one-cancer-out "
        "experiments with one donor's tuned values instead changed individual "
        "AUCs by up to 0.066, so those estimates are reported as a "
        "sensitivity analysis rather than as the primary result.",
        log, "Methods 2.5: symmetric hyperparameter protocol and its "
             "sensitivity")

    p = find_paragraph(doc, "Availability: Source code and trained models",
                       "Front matter: availability")
    tracked_replace(p, "Source code and trained models are available",
                    "Source code is available", log,
                    "Front matter: models are not distributed (see Section 5)")


def update_table4(doc, log):
    for t in doc.tables:
        header = [para_text(c.paragraphs[0]).strip() for c in t.rows[0].cells]
        if header[:3] != ["Training set", "Held-out", "Stage"]:
            continue
        for row in t.rows[1:]:
            cells = row.cells
            key = (cells[0].text.strip(),
                   para_text(cells[2].paragraphs[0]).strip())
            for cell, new in zip(cells[3:6], TABLE4[key]):
                old = para_text(cell.paragraphs[0]).strip()
                if old != new:
                    tracked_replace(cell.paragraphs[0], old, new, log,
                                    f"Table 4: {key[0]} {key[1]}")
        return
    raise ValueError("[Table 4] not found")


def convert_markdown_table(doc, log):
    """Replace the raw Markdown Stage 2 ablation rows with a Word table."""
    paras = doc.paragraphs
    start = None
    for i, p in enumerate(paras):
        if para_text(p).strip().startswith("| Condition | Features |"):
            start = i
            break
    if start is None:
        log.append(("Stage 2 ablation table: already a Word table", "", ""))
        return
    end = start
    while end + 1 < len(paras) and para_text(paras[end + 1]).strip().startswith("|"):
        end += 1

    model = next((t for t in doc.tables
                  if [c.text.strip() for c in t.rows[0].cells][:3]
                  == ["Training set", "Held-out", "Stage"]), None)

    table = doc.add_table(rows=len(STAGE2_ABLATION), cols=4)
    if model is not None:
        table.style = model.style
    for r, row in enumerate(STAGE2_ABLATION):
        for c, val in enumerate(row):
            cell = table.cell(r, c)
            cell.text = val
            if r == 0:
                for run in cell.paragraphs[0].runs:
                    run.bold = True
    paras[start]._p.addprevious(table._tbl)
    for i in range(start, end + 1):
        paras[i]._p.getparent().remove(paras[i]._p)
    log.append((f"Stage 2 ablation: {end - start + 1} Markdown lines converted "
                "to a Word table", "raw Markdown text", "Word table"))


def strip_orphan_deletions(doc, log):
    """Remove runs carrying w:delText with no w:del parent."""
    n = 0
    for el in list(doc.element.body.findall(f".//{qn('w:delText')}")):
        run = el.getparent()
        if run is None:
            continue
        if run.getparent() is not None and run.getparent().tag != qn("w:del"):
            run.getparent().remove(run)
            n += 1
    # Drop paragraphs that are now empty shells of the pasted block.
    for p in list(doc.paragraphs):
        if (not para_text(p).strip()
                and not p._p.findall(f".//{qn('w:drawing')}")
                and p._p.findall(f".//{qn('w:delText')}")):
            p._p.getparent().remove(p._p)
    if n:
        log.append((f"Removed {n} orphan deleted-text runs left after the "
                    "reference list", "visible pasted citation block",
                    "(removed)"))


def collapse_blank_runs(doc, log, keep=1):
    """Collapse long runs of empty paragraphs that render as blank pages."""
    removed = 0
    run: list = []
    for p in list(doc.paragraphs):
        empty = (not para_text(p).strip()
                 and not p._p.findall(f".//{qn('w:drawing')}"))
        if empty:
            run.append(p)
            continue
        if len(run) > keep:
            for victim in run[keep:]:
                victim._p.getparent().remove(victim._p)
                removed += 1
        run = []
    if len(run) > keep:
        for victim in run[keep:]:
            victim._p.getparent().remove(victim._p)
            removed += 1
    if removed:
        log.append((f"Collapsed {removed} empty paragraphs, including the "
                    "blank page between Methods and Results",
                    "37 consecutive empties", f"at most {keep} kept"))


def caption_supplementary(doc, log):
    """Caption the three charts that follow the figure legends."""
    drawing_paras = [p for p in doc.paragraphs
                     if p._p.findall(f".//{qn('w:drawing')}")]
    targets = drawing_paras[-3:]
    legend = find_paragraph(doc, "Figure 6. Subcellular compartment",
                            "Figure 6 legend")
    for p, text in zip(targets, SUPP_CAPTIONS):
        cap = copy.deepcopy(legend._p)
        for child in list(cap):
            if child.tag == qn("w:r"):
                cap.remove(child)
        new_p = doc.add_paragraph()
        new_p._p.getparent().remove(new_p._p)
        p._p.addnext(cap)
        from docx.text.paragraph import Paragraph
        Paragraph(cap, p._parent).add_run(text)
        log.append((f"Caption added: {text.split('.')[0]}", "(uncaptioned)",
                    text[:60] + "..."))


# Regenerating a figure file does not update the copy inside the docx, so
# every figure this pass invalidates has to be swapped back in explicitly.
REEMBED = {
    "word/media/image5.png": (BASE / "results" / "ucec" / "manuscript_figures"
                              / "Figure_4.png",
                              "Figure 4, mixed-hyperparameter transfer values"),
    "word/media/image9.png": (FIGURES / "feature_ablation_stage2.png",
                              "Supplementary Figure S3, 'w/o GO-slim' labels"),
}


def reembed_figures(path: Path, log):
    with zipfile.ZipFile(path) as z:
        items = z.infolist()
        data = {i.filename: z.read(i.filename) for i in items}
    for served, (src, stale) in REEMBED.items():
        if served not in data:
            raise KeyError(f"{served} not in {path.name}")
        data[served] = src.read_bytes()
        log.append((f"Re-embedded {src.name}", stale, src.name))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for i in items:
            z.writestr(i, data[i.filename])


def write_changelog(path, src, out, clean, log):
    lines = [
        f"# Symmetric protocol and layout cleanup ({dt.date.today()})",
        "",
        f"Source docx: `{src.name}`  ",
        f"Tracked master: `{out.name}` (author \"{AUTHOR}\")  ",
        f"Clean copy: `{clean.name}`",
        "",
        "## Why the headline numbers moved again",
        "",
        "A LOCO model pooled over two donor cohorts was taking its "
        "hyperparameters from whichever cohort sorted first alphabetically "
        "(`params = params or params_tn` in 05_validate_cross.py). The tuned "
        "values differ sharply between cohorts, and the choice changed "
        "held-out UCEC Stage 2 from 0.728 to 0.794. The principal analysis "
        "now uses a single 136-feature panel with shared default "
        "hyperparameters for every configuration, which also matches the "
        "controls. Mean pairwise 0.731 -> 0.734, mean LOCO 0.764 -> 0.778.",
        "",
        "| # | Change | Old | New |",
        "|---|---|---|---|",
    ]
    for i, (ctx, old, new) in enumerate(log, 1):
        o = (old or "(inserted)").replace("|", r"\|")[:120]
        n = (new or "").replace("|", r"\|")[:120]
        lines.append(f"| {i} | {ctx} | {o} | {n} |")
    lines += [
        "",
        "## Still needs the author",
        "",
        "- **Funding** in the Acknowledgements.",
        "- **Push the branch.** The public default branch is still at 7e8072b, "
        "so the repository the manuscript cites does not yet contain this "
        "work.",
        "- **Accept or reject the tracked changes**, then read the Methods and "
        "Results through once end to end.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--docx", default=str(DEFAULT_DOCX))
    args = ap.parse_args()

    src = Path(args.docx)
    if not src.exists():
        raise SystemExit(f"Manuscript not found: {src}")
    stem = src.stem.replace("_submission_tracked", "")
    out = src.with_name(stem + "_v2_tracked.docx")
    clean = src.with_name(stem + "_v2_clean.docx")

    doc = Document(str(src))
    log = []
    adopt_symmetric(doc, log)
    update_table4(doc, log)
    convert_markdown_table(doc, log)
    strip_orphan_deletions(doc, log)
    caption_supplementary(doc, log)
    collapse_blank_runs(doc, log)
    doc.save(str(out))

    reembed_figures(out, log)
    accept_all_revisions(out, clean)

    changelog = out.with_name("symmetric_protocol_changelog.md")
    write_changelog(changelog, src, out, clean, log)

    print(f"Wrote {out}")
    print(f"Wrote {clean}")
    print(f"Wrote {changelog}")
    print(f"{len(log)} changes")
    for ctx, _, _ in log:
        print(f"  - {ctx}")


if __name__ == "__main__":
    main()
