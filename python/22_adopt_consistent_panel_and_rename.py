#!/usr/bin/env python3
"""Adopt the 136-feature panel as the principal cross-cancer analysis, and
rename "GO-slim" to "GO annotation" throughout.

Principal analysis
------------------
Stored feature restrictions exist only for UCEC, so a default cross-dataset
run used 136 features when UCEC was a training cohort and 1,110 otherwise.
Transfers were therefore not directly comparable, and the headline means did
not share a configuration with the subsampling and coverage controls.

python/05_validate_cross.py --consistent-panel now fixes one shared
non-sequence panel (136 features: GO accessions, PPI, detectability, pathway)
for every training configuration. Rerunning gives:

    mean pairwise AUC 0.731   (was 0.742 with mixed panels)
    mean LOCO     AUC 0.764   (was 0.778)

reproducing the audit's 0.7307 / 0.7647 independently. Table 4, Supplementary
Table S3 and Figure 4 have been regenerated from that run.

Terminology
-----------
The features are the 150 most frequently annotated GO terms per cohort, with
no mapping to GO-slim ancestors, so "GO-slim" was wrong everywhere it
appeared. It is renamed to "GO annotation" in the text and tables.

Usage:
    venv/bin/python python/22_adopt_consistent_panel_and_rename.py [--docx P]
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import sys
from pathlib import Path

from docx import Document

BASE = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location(
    "_cdu", BASE / "python" / "18_update_manuscript_crossdataset.py")
_cdu = importlib.util.module_from_spec(_spec)
sys.modules["_cdu"] = _cdu
_spec.loader.exec_module(_cdu)

_spec21 = importlib.util.spec_from_file_location(
    "_con", BASE / "python" / "21_consolidated_manuscript_pass.py")
_con = importlib.util.module_from_spec(_spec21)
sys.modules["_con"] = _con
_spec21.loader.exec_module(_con)

para_text = _cdu.para_text
tracked_replace = _cdu.tracked_replace
find_paragraph = _cdu.find_paragraph
accept_all_revisions = _con.accept_all_revisions

AUTHOR = "ProtDynPredict final pass"
_cdu.AUTHOR = AUTHOR

DEFAULT_DOCX = (BASE / "results" / "ucec" / "manuscript" /
                "ProtDynPredict_manuscript_revision.updated_edited2_"
                "biorxiv_preserve_flow_validation_update_methodsfix_update"
                ".docx")

# Ordered: longer, more specific forms first so the generic rule at the end
# only catches what is left.
RENAMES = [
    ("GO-slim annotations", "GO annotations"),
    ("GO-slim annotation", "GO annotation"),
    ("GO-slim terms", "GO terms"),
    ("GO-slim indicator columns", "GO indicator columns"),
    ("GO-slim-only", "GO-annotation-only"),
    ("GO-slim removal", "GO annotation removal"),
    ("w/o GO-slim", "w/o GO annotations"),
    ("GO-slim binary", "GO annotation binary"),
    ("GO-slim features", "GO annotation features"),
    ("GO-slim compartments", "GO annotation compartments"),
    ("GO-slim circularity", "GO annotation circularity"),
    ("GO-slim", "GO annotations"),
]

# The Methods sentence recording that no GO-slim ancestor mapping is performed
# is the one place the old term is correct, so the blanket rule skips it.
KEEP_PHRASE = "mapping to GO-slim ancestors"


# Leave-one-cancer-out results from the consistent 136-feature run.
TABLE4 = {
    ("LUAD+UCEC", "DE vs Unchanged"): ("0.710", "0.705", "0.294"),
    ("LUAD+UCEC", "Up vs Down"):      ("0.911", "0.765", "0.642"),
    ("COAD+UCEC", "DE vs Unchanged"): ("0.696", "0.755", "0.283"),
    ("COAD+UCEC", "Up vs Down"):      ("0.842", "0.723", "0.528"),
    ("COAD+LUAD", "DE vs Unchanged"): ("0.697", "0.715", "0.259"),
    ("COAD+LUAD", "Up vs Down"):      ("0.728", "0.577", "0.323"),
}


def _all_paragraphs(doc):
    yield from doc.paragraphs
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                yield from cell.paragraphs


def replace_everywhere(doc, old, new, log, context, skip_phrase=None):
    """Replace every occurrence of `old`, in body text and table cells.

    Paragraphs containing `skip_phrase` are left alone.
    """
    n = 0
    changed = True
    while changed:
        changed = False
        for p in _all_paragraphs(doc):
            text = para_text(p)
            if skip_phrase and skip_phrase in text:
                continue
            if old in text:
                try:
                    tracked_replace(p, old, new, [], context)
                except ValueError:
                    continue  # split across runs; handled by a shorter rule
                n += 1
                changed = True
                break
    if n:
        log.append((context, f"{old}  (x{n})", new))
    return n


def rename_go_slim(doc, log):
    total = 0
    for old, new in RENAMES:
        # Only the blanket rule needs the exemption; the specific phrases
        # above cannot match the protected sentence anyway.
        skip = KEEP_PHRASE if old == "GO-slim" else None
        total += replace_everywhere(doc, old, new, log,
                                    f"Rename: {old!r} -> {new!r}",
                                    skip_phrase=skip)
    leftover = sum(1 for p in _all_paragraphs(doc)
                   if "GO-slim" in para_text(p)
                   and "GO-slim ancestors" not in para_text(p))
    return total, leftover


def adopt_consistent_panel(doc, log):
    # -- Abstract ---------------------------------------------------------
    p = find_paragraph(doc, "Cross-dataset evaluation across three CPTAC",
                       "Abstract: cross-dataset means")
    tracked_replace(p, "0.742 and 0.778", "0.731 and 0.764", log,
                    "Abstract: means from the consistent 136-feature panel")

    # -- Results 3.4: means and ranges ------------------------------------
    p = find_paragraph(doc, "cancer-type-agnostic properties",
                       "Results 3.4: means")
    tracked_replace(
        p, "1,110 shared features aligned by Gene Ontology accession",
        "a single panel of 136 non-sequence features, aligned by Gene Ontology "
        "accession and held fixed across every training configuration",
        log, "Results 3.4: describe the consistent panel")
    tracked_replace(p, "0.742 (range: 0.653-0.891", "0.731 (range: 0.653-0.878",
                    log, "Results 3.4: pairwise mean and range")
    tracked_replace(p, "0.778 (range: 0.696-0.911", "0.764 (range: 0.696-0.911",
                    log, "Results 3.4: LOCO mean and range")

    # -- Results 3.4: strongest transfers ---------------------------------
    p = find_paragraph(doc, "The strongest cross-dataset AUCs were Stage 2",
                       "Results 3.4: strongest transfers")
    tracked_replace(p, "LUAD to COAD (AUC = 0.891)", "LUAD to COAD (AUC = 0.878)",
                    log, "Results 3.4: strongest pairwise transfer")

    # -- Results 3.4: multi-cancer paragraph ------------------------------
    p = find_paragraph(doc, "Second, training on two cancer types yielded",
                       "Results 3.4: multi-cancer claim")
    tracked_replace(p, "mean LOCO AUC = 0.778 versus mean pairwise AUC = 0.742",
                    "mean LOCO AUC = 0.764 versus mean pairwise AUC = 0.731",
                    log, "Results 3.4: multi-cancer means")
    tracked_replace(p, "LUAD to COAD (AUC = 0.891)", "LUAD to COAD (AUC = 0.878)",
                    log, "Results 3.4: strongest transfer in summary")
    tracked_replace(p, "LUAD to UCEC (AUC = 0.666)", "LUAD to UCEC (AUC = 0.656)",
                    log, "Results 3.4: weakest Stage 1 transfer")

    # -- Discussion -------------------------------------------------------
    p = find_paragraph(doc, "The refreshed cross-dataset analysis yielded",
                       "Discussion: means")
    tracked_replace(p, "mean pairwise AUC = 0.742; mean LOCO AUC = 0.778",
                    "mean pairwise AUC = 0.731; mean LOCO AUC = 0.764", log,
                    "Discussion: corrected means")
    tracked_replace(p, "best pairwise AUC of 0.891 for LUAD to COAD",
                    "best pairwise AUC of 0.878 for LUAD to COAD", log,
                    "Discussion: best pairwise transfer")

    # -- Figure 4 legend --------------------------------------------------
    p = find_paragraph(doc, "Figure 4. Cross-dataset generalization.",
                       "Figure 4 legend")
    tracked_replace(p, "mean LOCO AUC 0.778 vs pairwise 0.742",
                    "mean LOCO AUC 0.764 vs pairwise 0.731", log,
                    "Figure 4 legend: consistent-panel means")

    # -- Methods 2.5: the panel is now the principal analysis -------------
    p = find_paragraph(doc, "Because tuned feature restrictions were available",
                       "Methods 2.5: feature panel")
    tracked_replace(
        p,
        "Because tuned feature restrictions were available only for UCEC, the "
        "number of features differs by training configuration (136 when UCEC "
        "is a training cohort, 1,110 otherwise); a sensitivity analysis using "
        "a single consistent 136-feature panel throughout gave mean pairwise "
        "and leave-one-cancer-out AUCs of 0.731 and 0.765.",
        "Stored feature restrictions exist only for UCEC, which would make the "
        "number of features depend on the training cohort (136 when UCEC is a "
        "training cohort, 1,110 otherwise) and the transfers not directly "
        "comparable. All cross-cancer results reported here therefore use a "
        "single panel of these 136 non-sequence features for every training "
        "configuration. The subsampling and protein-coverage controls use the "
        "same panel with default XGBoost hyperparameters rather than the "
        "stored tuned values, and are not directly comparable with the tuned "
        "estimates above.",
        log, "Methods 2.5: consistent panel is the principal analysis")


def update_table4(doc, log):
    target = None
    for t in doc.tables:
        header = [para_text(c.paragraphs[0]).strip() for c in t.rows[0].cells]
        if header[:3] == ["Training set", "Held-out", "Stage"]:
            target = t
            break
    if target is None:
        raise ValueError("[Table 4] not found")
    for row in target.rows[1:]:
        cells = row.cells
        key = (cells[0].text.strip(), para_text(cells[2].paragraphs[0]).strip())
        if key not in TABLE4:
            raise ValueError(f"[Table 4] unexpected row {key}")
        for cell, new in zip(cells[3:6], TABLE4[key]):
            old = para_text(cell.paragraphs[0]).strip()
            if old != new:
                tracked_replace(cell.paragraphs[0], old, new, log,
                                f"Table 4: {key[0]} {key[1]}")


def write_changelog(path, src, out, clean, log, renamed, leftover):
    lines = [
        f"# Final pass: consistent panel and GO terminology ({dt.date.today()})",
        "",
        f"Source docx: `{src.name}`  ",
        f"Tracked master: `{out.name}` (author \"{AUTHOR}\")  ",
        f"Clean copy, all revisions accepted: `{clean.name}`",
        "",
        "## Principal cross-cancer analysis",
        "",
        "All cross-cancer results now come from one panel of 136 non-sequence "
        "features held fixed across every training configuration "
        "(`05_validate_cross.py --consistent-panel`), replacing the mixed "
        "136/1,110 configuration. Mean pairwise AUC 0.742 -> 0.731, mean LOCO "
        "AUC 0.778 -> 0.764. Table 4, Supplementary Table S3 and Figure 4 were "
        "regenerated from that run.",
        "",
        f"## Terminology: {renamed} replacements",
        "",
        "\"GO-slim\" renamed to \"GO annotation\". The features are the 150 "
        "most frequently annotated GO terms per cohort; no GO-slim ancestor "
        "mapping is performed anywhere in the pipeline.",
        "",
        "| # | Change | Old | New |",
        "|---|---|---|---|",
    ]
    for i, (ctx, old, new) in enumerate(log, 1):
        o = (old or "(inserted)").replace("|", r"\|")[:140]
        n = new.replace("|", r"\|")[:140]
        lines.append(f"| {i} | {ctx} | {o} | {n} |")
    lines += [
        "",
        "## Remaining work",
        "",
        f"- **{leftover} paragraphs still contain \"GO-slim\"** where the text "
        "was split across runs and could not be replaced safely. Search for it "
        "in Word and fix by hand.",
        "- **Figure panel labels still read \"GO-slim\"** inside Figures 3 and "
        "3 (Stage 2). Those labels come from `python/07_interpret.py` "
        "(lines 87 and 217) and `python/09_report.py` (line 798); changing "
        "them means rerunning the interpretation step, which recomputes SHAP "
        "values. Not done here, because it could perturb the reported "
        "58.7 / 25.8 / 14.4 percentage split.",
        "- Author Contributions and Acknowledgements placeholders.",
        "- Figure 1 has a legend but no embedded image.",
        "- Panel 2B still shows the untuned XGBoost bar.",
        "- Hanahan and Zhang remain uncited.",
        "- Data availability claims processed data are in the repository, but "
        "`data/` and `models/` are git-ignored.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--docx", default=str(DEFAULT_DOCX))
    args = ap.parse_args()

    src = Path(args.docx)
    if not src.exists():
        raise SystemExit(f"Manuscript not found: {src}")
    stem = src.stem.replace("_methodsfix_update", "")
    out = src.with_name(stem + "_final_tracked.docx")
    clean = src.with_name(stem + "_final_clean.docx")

    doc = Document(str(src))
    log = []
    adopt_consistent_panel(doc, log)
    update_table4(doc, log)
    renamed, leftover = rename_go_slim(doc, log)
    doc.save(str(out))

    accept_all_revisions(out, clean)

    changelog = out.with_name("final_pass_changelog.md")
    write_changelog(changelog, src, out, clean, log, renamed, leftover)

    print(f"Wrote {out}")
    print(f"Wrote {clean}  (all revisions accepted)")
    print(f"Wrote {changelog}")
    print(f"{len(log)} tracked edit groups; {renamed} GO-slim replacements")
    if leftover:
        print(f"WARNING: {leftover} paragraphs still contain 'GO-slim'")
    for ctx, old, _ in log:
        print(f"  - {ctx}")


if __name__ == "__main__":
    main()
