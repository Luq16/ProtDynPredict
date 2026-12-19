#!/usr/bin/env python3
"""Correct the related-work paragraph and restore the remaining figures.

Related work
------------
Four descriptions overstate or misdescribe what the cited papers established:

* McShane et al. (2016) analysed age-dependent, non-exponential degradation
  and the protein characteristics associated with it. They did not show that
  half-life is predictable from amino acid sequence.
* Wilhelm et al. (2014) estimated protein abundance from measured mRNA using
  gene-specific protein-to-mRNA ratios, not from sequence properties.
* Lin et al. (2023) demonstrated structure prediction from learned sequence
  representations; "a range of functional properties" is broader than that
  paper's contribution.
* The novelty claim is too strong: Barzine et al. (2020) already predicted
  abundance for proteins not assayed by mass spectrometry, using gene
  functional annotations. That paper is added to the reference list and cited.

"without recourse to any expression data" is also softened, because
ppi_n_detected_neighbors is derived from which neighbours were detected in the
experiment. It does not use the target protein's own measurement, so the
accurate claim is "without requiring expression measurements for the target
protein".

Figures
-------
A Word save downsampled the embedded figures to 1430 px wide. Figures 2 and 4
were restored by 18_update_manuscript_crossdataset.py; this pass restores the
rest at source resolution.

Usage:
    venv/bin/python python/20_fix_related_work_and_figures.py [--docx PATH]
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
import sys
import zipfile
from pathlib import Path

from docx import Document

BASE = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location(
    "_cdu", BASE / "python" / "18_update_manuscript_crossdataset.py")
_cdu = importlib.util.module_from_spec(_spec)
sys.modules["_cdu"] = _cdu
_spec.loader.exec_module(_cdu)

para_text = _cdu.para_text
tracked_replace = _cdu.tracked_replace
find_paragraph = _cdu.find_paragraph

_spec19 = importlib.util.spec_from_file_location(
    "_cit", BASE / "python" / "19_fix_manuscript_citations.py")
_cit = importlib.util.module_from_spec(_spec19)
sys.modules["_cit"] = _cit
_spec19.loader.exec_module(_cit)

insert_reference_after = _cit.insert_reference_after

AUTHOR = "ProtDynPredict related-work fixes"
_cdu.AUTHOR = AUTHOR
_cit.AUTHOR = AUTHOR

DEFAULT_DOCX = (BASE / "results" / "ucec" / "manuscript" /
                "ProtDynPredict_manuscript_revision.updated_edited2_"
                "biorxiv_preserve_flow_validation_update_citations_update"
                ".docx")

FIGDIR = BASE / "results" / "ucec" / "manuscript_figures"
# Verified by rendering each embedded part and comparing with the source PNGs.
# image1 (Figure 2) and image5 (Figure 4) were restored in the earlier pass.
FIGURE_PARTS = {
    "word/media/image2.png": FIGDIR / "Figure_3.png",
    "word/media/image3.png": FIGDIR / "Figure_3_stage2.png",
    "word/media/image4.png": FIGDIR / "Figure_6.png",
    "word/media/image6.png": FIGDIR / "Figure_5.png",
}

BARZINE = ("Barzine,M.P. et al. (2020) Using deep learning to extrapolate "
           "protein expression measurements. Proteomics, 20, e2000009.")


def fix_related_work(doc, log):
    p = find_paragraph(doc, "Several lines of prior work motivate",
                       "Introduction: related work")

    tracked_replace(
        p,
        "demonstrated that protein half-life can be predicted from amino acid "
        "sequence features, establishing that turnover dynamics are encoded in "
        "primary structure",
        "showed that protein degradation kinetics are associated with "
        "measurable protein characteristics, with a substantial fraction of "
        "proteins degrading non-exponentially in an age-dependent manner",
        log, "Related work: McShane describes degradation kinetics, not "
             "sequence-based half-life prediction")

    tracked_replace(
        p,
        "showed that gene expression levels can be predicted from promoter DNA "
        "sequence using deep learning",
        "showed that steady-state mRNA abundance can be predicted from "
        "promoter DNA sequence and sequence-derived features using deep "
        "convolutional neural networks",
        log, "Related work: Agarwal predicts mRNA abundance")

    tracked_replace(
        p,
        "predicted steady-state protein abundance across human tissues from "
        "mRNA levels and sequence properties",
        "estimated protein abundance across human tissues from measured mRNA "
        "levels using gene-specific protein-to-mRNA ratios",
        log, "Related work: Wilhelm used protein-to-mRNA ratios, not sequence")

    tracked_replace(
        p,
        "have shown that evolutionary and structural information captured in "
        "learned sequence embeddings can predict a range of functional "
        "properties",
        "have shown that learned sequence representations encode structural "
        "information and support accurate three-dimensional structure "
        "prediction",
        log, "Related work: Lin et al. demonstrated structure prediction")

    tracked_replace(
        p,
        "can be predicted from protein-intrinsic features alone, without "
        "recourse to any expression data",
        "can be predicted from protein-intrinsic features without requiring "
        "expression measurements for the target protein",
        log, "Related work: soften 'no expression data' claim")

    tracked_replace(
        p,
        "Equally, none have framed the problem as a route to recovering "
        "information about proteins that lie beyond the reach of current "
        "detection technologies.",
        "Barzine et al. (2020) extended abundance prediction to proteins not "
        "assayed by mass spectrometry, using gene functional annotations "
        "alongside transcriptomic measurements; the direction of change, "
        "however, was not addressed. Whether functional annotations, "
        "interaction network properties and detectability features can "
        "together predict both the occurrence and the direction of "
        "tumor-associated differential expression therefore remains "
        "insufficiently explored.",
        log, "Related work: credit Barzine and narrow the novelty claim")


def restore_figures(src: Path, dst: Path, log):
    payload = {}
    for part, path in FIGURE_PARTS.items():
        if not path.exists():
            raise FileNotFoundError(f"{path} not found")
        payload[part] = path.read_bytes()
    with zipfile.ZipFile(src) as zin:
        missing = [p for p in payload if p not in zin.namelist()]
        if missing:
            raise ValueError(f"{missing} not present in {src.name}")
        with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                data = payload.get(item.filename) or zin.read(item.filename)
                zout.writestr(item, data)
    for part, path in FIGURE_PARTS.items():
        log.append((f"Figure restored at source resolution", part, path.name))


def write_changelog(path, src, out, log):
    lines = [
        f"# Related-work and figure-resolution changelog ({dt.date.today()})",
        "",
        f"Source docx: `{src.name}`  ",
        f"Output docx: `{out.name}` (text edits tracked, author \"{AUTHOR}\")",
        "",
        "| # | Change | Old | New |",
        "|---|---|---|---|",
    ]
    for i, (ctx, old, new) in enumerate(log, 1):
        o = (old or "(inserted)").replace("|", r"\|")
        n = new.replace("|", r"\|")
        lines.append(f"| {i} | {ctx} | {o[:160]} | {n[:160]} |")
    lines += [
        "",
        "## Verify before submission",
        "",
        "The corrected descriptions of McShane et al. (2016) and Wilhelm et "
        "al. (2014) were written from the papers' abstracts and secondary "
        "summaries, not from a full read. Check them against the originals "
        "(McShane, Cell 167:803-815; Wilhelm, Nature 509:582-587) before "
        "posting.",
        "",
        "## Not changed",
        "",
        "- Figure 1 has a legend but no embedded image in this document; it "
        "must be inserted before submission.",
        "- Image parts 7-9 (model-comparison and related charts) were above "
        "Word's downsampling threshold and are unchanged.",
        "- Seven reference entries remain uncited in the body text: Gygi, "
        "Hanahan, Hooker, Kalluri, Strobl, Szklarczyk and Zhang. Szklarczyk "
        "is the STRING citation and Methods describes STRING v11.5 without "
        "citing it.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--docx", default=str(DEFAULT_DOCX))
    args = ap.parse_args()

    src = Path(args.docx)
    if not src.exists():
        raise SystemExit(f"Manuscript not found: {src}")
    out = src.with_name(src.stem.replace("_citations_update", "")
                        + "_relatedwork_update.docx")
    staged = src.with_name(src.stem + "_relatedwork_staged.docx")

    log = []
    restore_figures(src, staged, log)
    try:
        doc = Document(str(staged))
        fix_related_work(doc, log)
        insert_reference_after(doc, "Barabasi,A.-L.", BARZINE, log)
        doc.save(str(out))
    finally:
        if staged.exists():
            staged.unlink()

    changelog = out.with_name("related_work_changelog.md")
    write_changelog(changelog, src, out, log)

    print(f"Wrote {out}")
    print(f"Wrote {changelog}")
    print(f"{len(log)} changes")
    for ctx, old, _ in log:
        print(f"  - {ctx}" + ("" if old else "  (insertion)"))


if __name__ == "__main__":
    main()
