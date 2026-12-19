#!/usr/bin/env python3
"""Final consolidated manuscript pass, and a clean submission copy.

Groups of edits, all written as tracked changes:

Methods must match the code
    * "GO terms were mapped to their corresponding GO-slim ancestors" is
      wrong: R/03_go_similarity.R performs no ancestor mapping and uses no
      slim. It counts annotation frequency and keeps the top 150 per cohort.
    * STRING is v12.0 in R/01_fetch_protein_data.R, not v11.5.
    * scale_pos_weight is computed from class frequencies
      (13_improved_model.py:399) and assigned after the Optuna search
      (line 453); it is not tuned by it.

Numbers left stale by the cross-dataset pass
    * Methods asserted "the 1,135 features shared across all three datasets"
      while a later sentence in the same paragraph gives 1,110.
    * The Figure 4 legend still reported LOCO 0.698 vs pairwise 0.696.
    * The Agarwal title was never corrected to the published wording.

Content that was prepared but never inserted
    * The limma robustness paragraph (insert_robustness_text.txt), with its
      placeholder table number resolved to Supplementary Table S7 (S6 is the
      highest currently used) and Ritchie et al. (2015) added.

Uncited references
    Five are cited where they clearly belong: Szklarczyk (STRING), Kalluri
    (EMT), Gygi (transcript-protein correspondence), Strobl and Hooker
    (importance-measure bias). Hanahan and Zhang are left alone: neither has
    an unambiguous home, and inventing one would misrepresent them.

NOT done here, because they are author decisions:
    * Renaming "GO-slim" to "GO annotation" throughout. This pass corrects the
      Methods sentence that was factually wrong; the label still appears in
      the abstract, keywords, Table 2 and the figure panels.
    * Whether the consistent 136-feature configuration becomes the principal
      cross-cancer analysis.

Also writes a clean copy with every revision accepted, for submission, while
the tracked master is preserved.

Usage:
    venv/bin/python python/21_consolidated_manuscript_pass.py [--docx PATH]
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import shutil
import sys
import zipfile
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from lxml import etree

BASE = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location(
    "_cdu", BASE / "python" / "18_update_manuscript_crossdataset.py")
_cdu = importlib.util.module_from_spec(_spec)
sys.modules["_cdu"] = _cdu
_spec.loader.exec_module(_cdu)

_spec19 = importlib.util.spec_from_file_location(
    "_cit", BASE / "python" / "19_fix_manuscript_citations.py")
_cit = importlib.util.module_from_spec(_spec19)
sys.modules["_cit"] = _cit
_spec19.loader.exec_module(_cit)

para_text = _cdu.para_text
tracked_replace = _cdu.tracked_replace
find_paragraph = _cdu.find_paragraph
insert_reference_after = _cit.insert_reference_after

AUTHOR = "ProtDynPredict consolidated pass"
_cdu.AUTHOR = AUTHOR
_cit.AUTHOR = AUTHOR

DEFAULT_DOCX = (BASE / "results" / "ucec" / "manuscript" /
                "ProtDynPredict_manuscript_revision.updated_edited2_"
                "biorxiv_preserve_flow_validation_update_relatedwork_update"
                ".docx")

RITCHIE = ("Ritchie,M.E. et al. (2015) limma powers differential expression "
           "analyses for RNA-sequencing and microarray studies. Nucleic Acids "
           "Res., 43, e47.")

# From results/ucec/manuscript/insert_robustness_text.txt, with the placeholder
# table number resolved. Supporting CSVs are the Welch-vs-limma tables already
# in the manuscript folder.
LIMMA_TEXT = (
    " Results were robust to the choice of statistical test: a parallel "
    "analysis using limma's moderated t-test with empirical Bayes variance "
    "shrinkage (Ritchie et al., 2015) yielded identical fold-changes "
    "(Pearson r = 1.0) and highly concordant adjusted p-values "
    "(Pearson r = 0.97 on the -log10 scale). No proteins changed "
    "classification between DE and unchanged categories, and no proteins "
    "changed direction (upregulated versus downregulated), with 97.3% overall "
    "concordance across all four categories (Supplementary Table S7)."
)


def apply_edits(doc, log):
    # -- Methods 2.2: GO features are frequency-selected, not slim ancestors --
    p = find_paragraph(doc, "GO-slim annotations. Binary membership vectors",
                       "Methods 2.2: GO features")
    tracked_replace(
        p, "top 150 GO-slim terms", "top 150 GO terms", log,
        "Methods 2.2: these are GO terms, not GO-slim terms")
    tracked_replace(
        p,
        ", and GO terms were mapped to their corresponding GO-slim ancestors",
        "; within each cohort the 150 most frequently annotated terms were "
        "retained, without mapping to GO-slim ancestors, so the retained set "
        "differs between cohorts",
        log, "Methods 2.2: remove incorrect GO-slim ancestor mapping claim")

    # -- Methods 2.2: STRING version, and cite the database --------------
    p = find_paragraph(doc, "PPI network features. Protein-protein interaction",
                       "Methods 2.2: STRING")
    tracked_replace(
        p, "STRING v11.5 (combined",
        "STRING v12.0 (Szklarczyk et al., 2021; combined", log,
        "Methods 2.2: STRING is v12.0 in the code, and cite Szklarczyk")

    # -- Methods 2.4: scale_pos_weight is computed, not tuned -------------
    p = find_paragraph(doc, "Class imbalance handling.",
                       "Methods 2.4: class imbalance")
    tracked_replace(
        p,
        "The scale_pos_weight parameter was tuned within the Optuna search to "
        "accommodate class imbalance",
        "The scale_pos_weight parameter was set to the ratio of negative to "
        "positive training examples rather than tuned, to accommodate class "
        "imbalance",
        log, "Methods 2.4: scale_pos_weight is computed from class frequencies")

    # -- Methods 2.5: drop the superseded shared-feature count ------------
    p = find_paragraph(doc, "Feature alignment was performed by restricting",
                       "Methods 2.5: shared feature count")
    tracked_replace(
        p, "restricting to the 1,135 features shared across all three datasets",
        "restricting to the features shared across all three datasets", log,
        "Methods 2.5: remove superseded 1,135 count, superseded by 1,110 below")

    # -- Methods 2.3: importance-measure caveat ---------------------------
    p = find_paragraph(doc, "Feature importance was assessed using SHAP",
                       "Methods 2.3: SHAP")
    tracked_replace(
        p, "TreeExplainer values.",
        "TreeExplainer values, in preference to impurity- or "
        "permutation-based importance measures, which can be biased when "
        "predictors are correlated (Strobl et al., 2007; Hooker et al., 2021).",
        log, "Methods 2.3: cite Strobl and Hooker on importance-measure bias")

    # -- Methods 2.1: limma robustness paragraph --------------------------
    p = find_paragraph(doc, "addressed by the threshold sensitivity analysis",
                       "Methods 2.1: limma robustness")
    tracked_replace(
        p, "threshold sensitivity analysis in Section 3.1.",
        "threshold sensitivity analysis in Section 3.1." + LIMMA_TEXT, log,
        "Methods 2.1: insert limma robustness result (Supplementary Table S7)")

    # -- Results 3.4: cite Kalluri for EMT --------------------------------
    p = find_paragraph(doc, "upregulation of extracellular and membrane "
                            "proteins during processes such as",
                       "Results 3.4: EMT")
    tracked_replace(
        p, "epithelial-mesenchymal transition (EMT)",
        "epithelial-mesenchymal transition (EMT; Kalluri and Weinberg, 2009)",
        log, "Results 3.4: cite Kalluri and Weinberg for EMT")

    # -- Results 3.5: cite Gygi for transcript-protein correspondence -----
    p = find_paragraph(doc, "Transcriptomic concordance.",
                       "Results 3.5: transcriptomic concordance")
    tracked_replace(
        p, "between protein and mRNA log2FC values.",
        "between protein and mRNA log2FC values, consistent with the "
        "imperfect transcript-protein correspondence long reported in "
        "quantitative proteomics (Gygi et al., 1999).",
        log, "Results 3.5: cite Gygi et al. for transcript-protein correlation")

    # -- Figure 4 legend --------------------------------------------------
    p = find_paragraph(doc, "Figure 4. Cross-dataset generalization.",
                       "Figure 4 legend")
    tracked_replace(
        p,
        "showing broadly similar performance for multi-cancer and pairwise "
        "training (mean LOCO AUC 0.698 vs pairwise 0.696)",
        "showing stronger mean transfer for multi-cancer than for pairwise "
        "training (mean LOCO AUC 0.778 vs pairwise 0.742)",
        log, "Figure 4 legend: corrected means")

    # -- Agarwal title ----------------------------------------------------
    p = find_paragraph(doc, "Agarwal,V. and Shendure,J.", "Reference: Agarwal")
    tracked_replace(
        p, "using deep learning.",
        "using deep convolutional neural networks.", log,
        "Reference: Agarwal published title")

    # -- Data availability: STRING version --------------------------------
    p = find_paragraph(doc, "CPTAC proteomics data were accessed via the cptac",
                       "Data availability: STRING version")
    tracked_replace(p, "STRING v11.5", "STRING v12.0", log,
                    "Data availability: STRING is v12.0")


def accept_all_revisions(src: Path, dst: Path) -> None:
    """Write a copy with every tracked revision accepted.

    Insertions are unwrapped, deletions dropped, and the revision marks on
    paragraph marks removed, so the result carries no tracked changes.
    """
    W = ("{http://schemas.openxmlformats.org/wordprocessingml/2006/main}")
    with zipfile.ZipFile(src) as zin:
        parts = {i.filename: zin.read(i.filename) for i in zin.infolist()}
        order = [i for i in zin.infolist()]

    for name in list(parts):
        if not (name.startswith("word/") and name.endswith(".xml")):
            continue
        root = etree.fromstring(parts[name])

        # Drop deletions outright.
        for el in root.findall(f".//{W}del"):
            el.getparent().remove(el)
        # A run can carry w:delText without a w:del parent, which Word still
        # renders as ordinary text. Those runs are deleted content too.
        for el in root.findall(f".//{W}delText"):
            run = el.getparent()
            if run is not None and run.getparent() is not None:
                run.getparent().remove(run)
        # Formatting revisions: keep the new formatting, drop the record of
        # the old. Leaving these behind marks the document as still revised.
        for tag in ("rPrChange", "pPrChange", "tblPrChange", "tcPrChange",
                    "trPrChange", "sectPrChange", "numberingChange"):
            for el in root.findall(f".//{W}{tag}"):
                el.getparent().remove(el)
        # Drop paragraph-mark revision flags.
        for tag in (f"{W}ins", f"{W}del"):
            for rpr in root.findall(f".//{W}pPr/{W}rPr"):
                for el in rpr.findall(tag):
                    rpr.remove(el)
        # Unwrap insertions, keeping their runs in place.
        for el in root.findall(f".//{W}ins"):
            parent = el.getparent()
            if parent is None:
                continue
            idx = parent.index(el)
            for k, child in enumerate(list(el)):
                parent.insert(idx + k, child)
            parent.remove(el)
        parts[name] = etree.tostring(
            root, xml_declaration=True, encoding="UTF-8", standalone=True)

    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in order:
            zout.writestr(item, parts[item.filename])


def write_changelog(path, src, out, clean, log):
    lines = [
        f"# Consolidated manuscript pass ({dt.date.today()})",
        "",
        f"Source docx: `{src.name}`  ",
        f"Tracked master: `{out.name}` (author \"{AUTHOR}\")  ",
        f"Clean copy, all revisions accepted: `{clean.name}`",
        "",
        "| # | Change | Old | New |",
        "|---|---|---|---|",
    ]
    for i, (ctx, old, new) in enumerate(log, 1):
        o = (old or "(inserted)").replace("|", r"\|")[:150]
        n = new.replace("|", r"\|")[:150]
        lines.append(f"| {i} | {ctx} | {o} | {n} |")
    lines += [
        "",
        "## Methods corrected to match the code",
        "",
        "- GO features are the 150 most frequently annotated terms per cohort. "
        "`R/03_go_similarity.R` performs no GO-slim ancestor mapping; the "
        "previous Methods text described a procedure the code does not run.",
        "- STRING is v12.0 (`R/01_fetch_protein_data.R:25`), not v11.5.",
        "- `scale_pos_weight` is computed from class frequencies "
        "(`13_improved_model.py:399`) and assigned after the Optuna search "
        "(line 453), so it is not tuned by it.",
        "",
        "## Author decisions now taken, handled in later passes",
        "",
        "1. **Rename \"GO-slim\" to \"GO annotation\" throughout.** This pass "
        "fixed only the Methods sentence that was factually wrong. The label "
        "remains in the abstract, the keywords, Table 2, the `GOslim_N` "
        "column names and the category labels rendered inside Figures 3 and "
        "4, which must be regenerated.",
        "2. **Adopt the consistent 136-feature configuration as the principal "
        "cross-cancer analysis.** This requires rerunning 05_validate_cross.py "
        "restricted to that panel, then regenerating Table 4, Supplementary "
        "Table S3 and Figure 4 from the rerun.",
        "",
        "## Still open",
        "",
        "3. **Hanahan and Zhang** remain uncited. Neither has an unambiguous "
        "home in the current text, so they were left for you to place or "
        "remove.",
        "4. **Author Contributions and Acknowledgements** still contain "
        "`[Author 1]`, `[Author 2]` and placeholder instructions.",
        "5. **Figure 1** has a legend but no embedded image.",
        "6. **Panel 2B** still shows the untuned XGBoost bar; fixing it means "
        "regenerating the figure, not swapping the image.",
        "7. **Data availability** states that processed datasets and feature "
        "matrices are in the repository, but `data/` and `models/` are "
        "git-ignored.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--docx", default=str(DEFAULT_DOCX))
    args = ap.parse_args()

    src = Path(args.docx)
    if not src.exists():
        raise SystemExit(f"Manuscript not found: {src}")
    stem = src.stem.replace("_relatedwork_update", "")
    out = src.with_name(stem + "_methodsfix_update.docx")
    clean = src.with_name(stem + "_methodsfix_clean.docx")

    doc = Document(str(src))
    log = []
    apply_edits(doc, log)
    insert_reference_after(doc, "Nadeau,C. and Bengio,Y.", RITCHIE, log)
    doc.save(str(out))

    accept_all_revisions(out, clean)

    changelog = out.with_name("consolidated_pass_changelog.md")
    write_changelog(changelog, src, out, clean, log)

    print(f"Wrote {out}")
    print(f"Wrote {clean}  (all revisions accepted)")
    print(f"Wrote {changelog}")
    print(f"{len(log)} tracked edits, author {AUTHOR!r}")
    for ctx, old, _ in log:
        print(f"  - {ctx}" + ("" if old else "  (insertion)"))


if __name__ == "__main__":
    main()
