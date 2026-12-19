#!/usr/bin/env python3
"""Normalise citation formatting and repair the reference list.

Three problems are fixed, all as tracked changes:

1. In-text citations that deviate from the house style
   `(Author et al., YEAR; Author and Author, YEAR)`:
     (Vasaikar 2019, Dou 2020, Gillette 2020)
     (Dietterich 1998, Nadeau & Bengio 2003)   [twice]

2. Dou et al. (2020) and Gillette et al. (2020) are cited in the text but
   absent from the reference list. They are inserted in alphabetical order.

3. A block of informal notes (PubMed/PMC/doi lines for Vasaikar, Dou and
   Gillette) was pasted after the Zhang entry. Vasaikar is already listed, so
   the whole block is removed.

The script also reports references that no longer appear anywhere in the body
text; it does not change them, because deciding whether to cite or drop a
reference is an author judgement.

Input defaults to the output of 18_update_manuscript_crossdataset.py so the
edits accumulate. The input docx is never modified.

Usage:
    venv/bin/python python/19_fix_manuscript_citations.py [--docx PATH]
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import importlib.util
import re
import sys
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

BASE = Path(__file__).resolve().parent.parent

# Reuse the tracked-change helpers from the cross-dataset pass.
_spec = importlib.util.spec_from_file_location(
    "_cdu", BASE / "python" / "18_update_manuscript_crossdataset.py")
_cdu = importlib.util.module_from_spec(_spec)
sys.modules["_cdu"] = _cdu
_spec.loader.exec_module(_cdu)

para_text = _cdu.para_text
tracked_replace = _cdu.tracked_replace
find_paragraph = _cdu.find_paragraph
_live_runs = _cdu._live_runs
_make_run = _cdu._make_run
_run_text = _cdu._run_text

AUTHOR = "ProtDynPredict citation fixes"
_cdu.AUTHOR = AUTHOR  # tracked edits are attributed to this pass

DEFAULT_DOCX = (BASE / "results" / "ucec" / "manuscript" /
                "ProtDynPredict_manuscript_revision.updated_edited2_"
                "biorxiv_preserve_flow_validation_update_crossdataset_update"
                ".docx")

# New entries, in the house style: Author,I. et al. (YEAR) Sentence-case
# title. Journal, volume, pages.  Each is inserted after the entry it follows
# alphabetically.
NEW_REFS = [
    ("Dietterich,T.G.",
     "Dou,Y. et al. (2020) Proteogenomic characterization of endometrial "
     "carcinoma. Cell, 180, 729-748."),
    ("Dou,Y.",
     "Gillette,M.A. et al. (2020) Proteogenomic characterization reveals "
     "therapeutic vulnerabilities in lung adenocarcinoma. Cell, 182, 200-225."),
]

# First and last paragraph of the pasted note block, matched on a prefix.
PASTED_BLOCK_START = "Vasaikar et al. 2019 — Proteogenomic Analysis"
PASTED_BLOCK_END = "doi:10.1016/j.cell.2020.06.013"


def _mark_paragraph_inserted(p_el):
    """Mark a paragraph mark as a tracked insertion."""
    ppr = p_el.find(qn("w:pPr"))
    if ppr is None:
        ppr = OxmlElement("w:pPr")
        p_el.insert(0, ppr)
    rpr = ppr.find(qn("w:rPr"))
    if rpr is None:
        rpr = OxmlElement("w:rPr")
        ppr.append(rpr)
    rpr.append(_ins_mark())


def _ins_mark():
    el = OxmlElement("w:ins")
    el.set(qn("w:id"), _cdu._next_id())
    el.set(qn("w:author"), AUTHOR)
    el.set(qn("w:date"),
           dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    return el


def _del_mark():
    el = OxmlElement("w:del")
    el.set(qn("w:id"), _cdu._next_id())
    el.set(qn("w:author"), AUTHOR)
    el.set(qn("w:date"),
           dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    return el


def insert_reference_after(doc, anchor_prefix, text, log):
    """Insert a new reference paragraph after the entry starting with
    `anchor_prefix`, as a tracked insertion."""
    anchors = [p for p in doc.paragraphs
               if para_text(p).startswith(anchor_prefix)]
    if len(anchors) != 1:
        raise ValueError(f"[reference insert] expected 1 paragraph starting "
                         f"{anchor_prefix!r}, found {len(anchors)}")
    anchor = anchors[0]
    runs = _live_runs(anchor)
    if not runs:
        raise ValueError(f"[reference insert] {anchor_prefix!r} has no runs")

    new_p = copy.deepcopy(anchor._p)
    for child in list(new_p):
        if child.tag not in (qn("w:pPr"),):
            new_p.remove(child)
    new_p.append(_cdu._wrap("w:ins", _make_run(runs[0], text)))
    _mark_paragraph_inserted(new_p)
    anchor._p.addnext(new_p)
    log.append(("Reference list: insert entry", "", text))


def delete_paragraph(paragraph, log, context):
    """Delete a whole paragraph as a tracked deletion."""
    p_el = paragraph._p
    text = para_text(paragraph)
    for r in _live_runs(paragraph):
        parent = r.getparent()
        idx = parent.index(r)
        # Convert visible text to deleted text.
        for t in r.findall(qn("w:t")):
            dt_el = OxmlElement("w:delText")
            dt_el.set(qn("xml:space"), "preserve")
            dt_el.text = t.text
            r.replace(t, dt_el)
        if parent.tag == qn("w:ins"):
            continue  # already inside an insertion; wrapping below suffices
        parent.remove(r)
        wrapper = _del_mark()
        wrapper.append(r)
        parent.insert(idx, wrapper)
    # Mark the paragraph mark itself as deleted so the empty line goes too.
    ppr = p_el.find(qn("w:pPr"))
    if ppr is None:
        ppr = OxmlElement("w:pPr")
        p_el.insert(0, ppr)
    rpr = ppr.find(qn("w:rPr"))
    if rpr is None:
        rpr = OxmlElement("w:rPr")
        ppr.append(rpr)
    rpr.append(_del_mark())
    log.append((context, text[:90] or "(blank line)", "(deleted)"))


def fix_in_text(doc, log):
    # "(Vasaikar " sits in its own run, so only the tail is replaced.
    p = find_paragraph(doc, "(Vasaikar 2019, Dou 2020, Gillette 2020)",
                       "Introduction: CPTAC citation")
    tracked_replace(
        p, "2019, Dou 2020, Gillette 2020",
        "et al., 2019; Dou et al., 2020; Gillette et al., 2020",
        log, "Introduction: house-style CPTAC citation")

    hits = [p for p in doc.paragraphs
            if "(Dietterich 1998, Nadeau & Bengio 2003)" in para_text(p)]
    if not hits:
        raise ValueError("[Dietterich citation] not found")
    for i, p in enumerate(hits, 1):
        tracked_replace(
            p, "(Dietterich 1998, Nadeau & Bengio 2003)",
            "(Dietterich, 1998; Nadeau and Bengio, 2003)",
            log, f"House-style statistical-test citation ({i} of {len(hits)})")


def remove_pasted_block(doc, log):
    ps = doc.paragraphs
    starts = [i for i, p in enumerate(ps)
              if para_text(p).lstrip().startswith(PASTED_BLOCK_START)]
    if len(starts) != 1:
        raise ValueError(f"[pasted block] expected 1 start, found {len(starts)}")
    start = starts[0]
    end = None
    for i in range(start, min(start + 15, len(ps))):
        if PASTED_BLOCK_END in para_text(ps[i]):
            end = i
            break
    if end is None:
        raise ValueError("[pasted block] end marker not found")
    for i in range(start, end + 1):
        delete_paragraph(ps[i], log, "Reference list: remove pasted notes")


def report_orphans(doc) -> list[str]:
    """Reference entries whose first author never appears in the body text."""
    ps = doc.paragraphs
    ref_i = next((i for i, p in enumerate(ps)
                  if para_text(p).strip() == "References"), None)
    fig_i = next((i for i, p in enumerate(ps)
                  if para_text(p).strip().startswith("Figure Legends")),
                 len(ps))
    if ref_i is None:
        return []
    body = " ".join(para_text(p) for p in ps[:ref_i])
    orphans = []
    for p in ps[ref_i + 1:fig_i]:
        t = para_text(p).strip()
        mt = re.match(r"^([A-Z][A-Za-z\-']+),", t)
        if not mt:
            continue
        surname = mt.group(1)
        if surname not in body:
            orphans.append(t[:80])
    return orphans


def write_changelog(path, src, out, log, orphans):
    lines = [
        f"# Citation and reference-list changelog ({dt.date.today()})",
        "",
        f"Source docx: `{src.name}`  ",
        f"Output docx: `{out.name}` (edits tracked, author \"{AUTHOR}\")",
        "",
        "| # | Change | Old | New |",
        "|---|---|---|---|",
    ]
    for i, (ctx, old, new) in enumerate(log, 1):
        o = (old or "(inserted)").replace("|", r"\|")
        n = new.replace("|", r"\|")
        lines.append(f"| {i} | {ctx} | {o} | {n} |")
    lines += ["", "## Uncited references (not changed)", ""]
    if orphans:
        lines.append("These entries are in the reference list but their first "
                     "author appears nowhere in the body text. Either cite "
                     "them or remove them before submission:")
        lines.append("")
        lines += [f"- {o}" for o in orphans]
    else:
        lines.append("None.")
    lines += [
        "",
        "## Still outstanding",
        "",
        "- Barzine et al. (2020), Proteomics, 20, e2000009 "
        "(doi:10.1002/pmic.202000009) is recommended for the related-work "
        "paragraph: it predicts abundance for proteins not assayed by MS, "
        "which bears on the novelty claim.",
        "- The descriptions of McShane et al. (2016) and Wilhelm et al. (2014) "
        "in the related-work paragraph still overstate what those papers "
        "established.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--docx", default=str(DEFAULT_DOCX))
    args = ap.parse_args()

    src = Path(args.docx)
    if not src.exists():
        raise SystemExit(f"Manuscript not found: {src}")
    out = src.with_name(src.stem.replace("_crossdataset_update", "")
                        + "_citations_update.docx")

    doc = Document(str(src))
    log = []
    fix_in_text(doc, log)
    remove_pasted_block(doc, log)
    for anchor, text in NEW_REFS:
        insert_reference_after(doc, anchor, text, log)
    orphans = report_orphans(doc)
    doc.save(str(out))

    changelog = out.with_name("citation_fixes_changelog.md")
    write_changelog(changelog, src, out, log, orphans)

    print(f"Wrote {out}")
    print(f"Wrote {changelog}")
    print(f"{len(log)} tracked edits, author {AUTHOR!r}")
    for ctx, old, _ in log:
        print(f"  - {ctx}" + ("" if old else "  (insertion)"))
    if orphans:
        print(f"\n{len(orphans)} uncited references (unchanged):")
        for o in orphans:
            print(f"  - {o}")


if __name__ == "__main__":
    main()
