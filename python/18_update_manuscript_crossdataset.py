#!/usr/bin/env python3
"""Propagate the corrected cross-dataset results into the bioRxiv manuscript.

Background
----------
R/03_go_similarity.R selects each cohort's own 150 most frequent GO terms and
names them positionally (GOslim_1..150), so the same column name denoted a
different GO term in each cohort: only 2 of 150 indices agree across
ucec/coad/luad. python/05_validate_cross.py intersected features by column
name, so every cross-dataset experiment trained on one cohort's GO terms and
tested on another's. Commit ed535c2 keys those columns on GO accession.

Re-running the pipeline after that fix changes the cross-dataset numbers:
    mean pairwise AUC 0.696 -> 0.742
    mean LOCO     AUC 0.698 -> 0.778
Source: results/cross_dataset/corrected/reports/cross_validation_report.md

Post-hoc sensitivity analyses (results/cross_dataset/alignment_audit/) then
showed that matching training-set size by repeated subsampling removes most of
the apparent multi-cancer advantage, so the manuscript's claim about
cancer-type diversity is restated as an association, not a benefit.

All edits are written as tracked changes under AUTHOR so they can be accepted
or rejected in Word. The input docx is never modified; a new file with suffix
`_crossdataset_update.docx` is written next to it, together with a changelog.

This script also restores Figure 2 at full resolution: the embedded copy is
the superseded October panel C/D, and a Word save downsampled every figure to
1430 px wide.

Usage:
    venv/bin/python python/18_update_manuscript_crossdataset.py [--docx PATH]
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import shutil
import zipfile
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

BASE = Path(__file__).resolve().parent.parent
AUTHOR = "ProtDynPredict cross-dataset update"

DEFAULT_DOCX = (BASE / "results" / "ucec" / "manuscript" /
                "ProtDynPredict_manuscript_revision.updated_edited2_"
                "biorxiv_preserve_flow_validation_update.docx")
FIGDIR = BASE / "results" / "ucec" / "manuscript_figures"
# Which embedded image part each manuscript figure occupies. Verified by
# rendering each part and by aspect ratio against the source PNGs: image1 is
# Figure 2 (within-dataset performance), image5 is Figure 4 (cross-dataset
# generalization). Both are rebuilt and currently stale in the document.
FIGURE_PARTS = {
    "word/media/image1.png": FIGDIR / "Figure_2.png",
    "word/media/image5.png": FIGDIR / "Figure_4.png",
}

# Corrected leave-one-cancer-out results, from the pipeline rerun.
TABLE4 = {
    ("LUAD+UCEC", "DE vs Unchanged"): ("0.710", "0.705", "0.294"),
    ("LUAD+UCEC", "Up vs Down"):      ("0.911", "0.765", "0.642"),
    ("COAD+UCEC", "DE vs Unchanged"): ("0.696", "0.755", "0.283"),
    ("COAD+UCEC", "Up vs Down"):      ("0.842", "0.723", "0.528"),
    ("COAD+LUAD", "DE vs Unchanged"): ("0.716", "0.769", "0.250"),
    ("COAD+LUAD", "Up vs Down"):      ("0.789", "0.635", "0.428"),
}

_rev_id = [9000]


def _next_id() -> str:
    _rev_id[0] += 1
    return str(_rev_id[0])


def _make_run(template_r, text, deleted=False):
    """Clone the formatting (rPr) of a template run and set new text."""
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
    el.set(qn("w:date"),
           dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    el.append(run)
    return el


def _run_text(r) -> str:
    """Visible text of a run (w:t only; w:delText is already struck out)."""
    return "".join(t.text or "" for t in r.findall(qn("w:t")))


def _live_runs(paragraph):
    """Every run whose text is still visible, including runs inside a pending
    w:ins. python-docx's Paragraph.runs returns only direct w:r children, so it
    silently skips text that an earlier tracked-changes pass inserted."""
    out = []
    for r in paragraph._p.iter(qn("w:r")):
        parent = r.getparent()
        if parent.tag == qn("w:del"):
            continue  # already deleted
        out.append(r)
    return out


def para_text(paragraph) -> str:
    return "".join(_run_text(r) for r in _live_runs(paragraph))


def tracked_replace(paragraph, old, new, log, context):
    """Replace `old` with `new` as a tracked deletion + insertion.

    Handles the case where the text lives inside someone else's pending
    insertion: that w:ins is split so the removed span becomes
    w:ins > w:del (inserted by them, deleted by us) and our replacement
    follows as a separate w:ins, preserving the original authorship.
    """
    for r in _live_runs(paragraph):
        text = _run_text(r)
        if old not in text:
            continue
        before, after = text.split(old, 1)
        parent = r.getparent()

        if parent.tag == qn("w:ins"):
            # Split the host insertion around the replaced span. The host may
            # hold several runs, so the siblings on either side of the target
            # run must be carried over verbatim, not discarded.
            host = parent
            grandparent = host.getparent()
            idx = grandparent.index(host)
            children = list(host)
            pos = children.index(r)

            def _shell(payload):
                """A copy of the host w:ins carrying only `payload`."""
                el = copy.deepcopy(host)
                for child in list(el):
                    el.remove(child)
                for child in payload:
                    el.append(child)
                return el

            head_payload = [copy.deepcopy(c) for c in children[:pos]]
            if before:
                head_payload.append(_make_run(r, before))
            head_payload.append(_wrap("w:del", _make_run(r, old, deleted=True)))

            tail_payload = []
            if after:
                tail_payload.append(_make_run(r, after))
            tail_payload += [copy.deepcopy(c) for c in children[pos + 1:]]

            nodes = [_shell(head_payload), _wrap("w:ins", _make_run(r, new))]
            if tail_payload:
                nodes.append(_shell(tail_payload))

            grandparent.remove(host)
            for k, node in enumerate(nodes):
                grandparent.insert(idx + k, node)
        else:
            idx = parent.index(r)
            nodes = []
            if before:
                nodes.append(_make_run(r, before))
            nodes.append(_wrap("w:del", _make_run(r, old, deleted=True)))
            nodes.append(_wrap("w:ins", _make_run(r, new)))
            if after:
                nodes.append(_make_run(r, after))
            parent.remove(r)
            for k, node in enumerate(nodes):
                parent.insert(idx + k, node)

        log.append((context, old, new))
        return
    raise ValueError(f"[{context}] not found in a single run: {old[:100]!r}")


def find_paragraph(doc, needle, context):
    hits = [p for p in doc.paragraphs if needle in para_text(p)]
    if len(hits) != 1:
        raise ValueError(f"[{context}] expected exactly 1 paragraph containing "
                         f"{needle[:60]!r}, found {len(hits)}")
    return hits[0]


def append_sentence(paragraph, text, log, context):
    """Append a tracked insertion to the end of a paragraph."""
    runs = _live_runs(paragraph)
    if not runs:
        raise ValueError(f"[{context}] paragraph has no runs to clone")
    last = runs[-1]
    ins = _wrap("w:ins", _make_run(last, text))
    paragraph._p.append(ins)
    log.append((context, "", text))


# ---------------------------------------------------------------------------
# Edits
# ---------------------------------------------------------------------------

def apply_edits(doc, log):
    # -- Abstract -----------------------------------------------------------
    p = find_paragraph(doc, "Cross-dataset evaluation across three CPTAC",
                       "Abstract: cross-dataset means")
    tracked_replace(p, "0.696 and 0.698", "0.742 and 0.778", log,
                    "Abstract: corrected pairwise and LOCO means")
    tracked_replace(
        p, "indicating modest but reproducible transferability",
        "with direction prediction transferring most strongly (best "
        "leave-one-cancer-out AUC = 0.911); matching training-set size by "
        "repeated subsampling removed most of the apparent multi-cancer "
        "advantage",
        log, "Abstract: qualify transferability claim")

    # -- Results 3.4: first paragraph ---------------------------------------
    p = find_paragraph(doc, "cancer-type-agnostic properties",
                       "Results 3.4: shared features and means")
    tracked_replace(p, "1,135 shared features",
                    "1,110 shared features aligned by Gene Ontology accession",
                    log, "Results 3.4: shared feature count")
    tracked_replace(p, "0.696 (range: 0.585-0.820", "0.742 (range: 0.653-0.891",
                    log, "Results 3.4: pairwise mean and range")
    tracked_replace(p, "0.698 (range: 0.578-0.777), representing only a minimal "
                       "difference relative to pairwise transfer",
                    "0.778 (range: 0.696-0.911)", log,
                    "Results 3.4: LOCO mean and range")

    # -- Results 3.4: strongest transfers -----------------------------------
    p = find_paragraph(doc, "The strongest cross-dataset AUCs were Stage 2",
                       "Results 3.4: strongest transfers")
    tracked_replace(p, "LUAD to COAD (AUC = 0.820), COAD+LUAD to UCEC "
                       "(AUC = 0.777), and LUAD to UCEC (AUC = 0.772)",
                    "LUAD+UCEC to COAD (AUC = 0.911), LUAD to COAD "
                    "(AUC = 0.891), and COAD+UCEC to LUAD (AUC = 0.842)",
                    log, "Results 3.4: strongest Stage 2 transfers")

    # -- Results 3.4: multi-cancer claim ------------------------------------
    p = find_paragraph(doc, "Second, training on two cancer types yielded",
                       "Results 3.4: multi-cancer claim")
    tracked_replace(
        p,
        "very similar performance to single-dataset transfer (mean LOCO AUC = "
        "0.698 versus mean pairwise AUC = 0.696), indicating that cancer-type "
        "diversity in the training set does not yet produce a strong "
        "generalization gain in the current three-dataset setting",
        "higher mean performance than single-dataset transfer (mean LOCO AUC = "
        "0.778 versus mean pairwise AUC = 0.742). This advantage was "
        "substantially attenuated when training-set size and class composition "
        "were matched by repeated subsampling (50 draws per comparison), under "
        "which pooled training exceeded the strongest individual donor in only "
        "one of six cohort-stage comparisons, so training-set size rather than "
        "cancer-type diversity appears to account for much of the difference",
        log, "Results 3.4: restate multi-cancer claim as size effect")
    tracked_replace(
        p,
        "with the strongest transfer observed for LUAD to COAD (AUC = 0.820) "
        "and COAD+LUAD to UCEC (AUC = 0.777), whereas Stage 1 transfer was "
        "weakest for UCEC to COAD (AUC = 0.585) and LUAD+UCEC to COAD "
        "(AUC = 0.578)",
        "with the strongest transfer observed for LUAD+UCEC to COAD "
        "(AUC = 0.911) and LUAD to COAD (AUC = 0.891), whereas Stage 1 "
        "transfer was weakest for UCEC to LUAD (AUC = 0.653) and LUAD to UCEC "
        "(AUC = 0.666)",
        log, "Results 3.4: strongest and weakest transfers")

    # -- Discussion ---------------------------------------------------------
    p = find_paragraph(doc, "The refreshed cross-dataset analysis yielded",
                       "Discussion: cross-dataset summary")
    tracked_replace(
        p, "very similar means for single-dataset and multi-cancer transfer "
           "(mean pairwise AUC = 0.696; mean LOCO AUC = 0.698)",
        "a higher mean for multi-cancer than for single-dataset transfer "
        "(mean pairwise AUC = 0.742; mean LOCO AUC = 0.778)",
        log, "Discussion: corrected means")
    tracked_replace(
        p, "including a best LOCO AUC of 0.777 for COAD+LUAD to UCEC and a "
           "best pairwise AUC of 0.820 for LUAD to COAD",
        "including a best LOCO AUC of 0.911 for LUAD+UCEC to COAD and a best "
        "pairwise AUC of 0.891 for LUAD to COAD",
        log, "Discussion: corrected best transfers")
    tracked_replace(
        p, "At the same time, the near-equality of pairwise and LOCO means "
           "indicates that the current three-dataset setting does not yet "
           "yield a strong generalization benefit from multi-cancer training "
           "alone.",
        "At the same time, the apparent multi-cancer advantage was "
        "substantially attenuated when training-set size and class composition "
        "were matched through repeated subsampling, suggesting that increased "
        "training-set size may account for much of it, with limited evidence "
        "for an independent contribution from cancer-type diversity. "
        "Predictive performance was further reduced for proteins absent from "
        "both donor training sets (mean Stage 1 AUC = 0.603, mean Stage 2 AUC "
        "= 0.710), highlighting the importance of protein coverage when "
        "interpreting cross-dataset generalization.",
        log, "Discussion: size-matched control and coverage limitation")

    # -- Methods: cross-dataset protocol ------------------------------------
    p = find_paragraph(doc, "Pairwise train-on-A, test-on-B experiments were "
                            "conducted across all ordered pairs",
                       "Methods: cross-dataset protocol")
    append_sentence(
        p,
        " GO-slim indicator columns are selected independently per cohort, so "
        "the same column position denotes a different GO term in each dataset; "
        "cross-dataset features are therefore matched on GO accession, "
        "yielding 1,110 shared features of which 125 are GO terms. Because "
        "tuned feature restrictions were available only for UCEC, the number "
        "of features differs by training configuration (136 when UCEC is a "
        "training cohort, 1,110 otherwise); a sensitivity analysis using a "
        "single consistent 136-feature panel throughout gave mean pairwise and "
        "leave-one-cancer-out AUCs of 0.731 and 0.765. Archived STRING "
        "interaction tables contain each pair twice; de-duplicating them "
        "changes betweenness by at most 1.3e-06 and is applied in the current "
        "pipeline, so a fresh run differs from the reported values at that "
        "magnitude. These comparisons were developed after inspecting the "
        "initial results and are reported as post-hoc sensitivity analyses.",
        log, "Methods: GO accession alignment, feature counts, de-duplication")

    # -- Reference: Agarwal & Shendure is Cell Reports 31:107663, not Cell --
    # The journal name, volume and pages sit in separately formatted runs
    # (italic title, bold volume), so each is replaced on its own.
    p = find_paragraph(doc, "Agarwal,V. and Shendure,J.", "Reference: Agarwal")
    tracked_replace(p, "Cell", "Cell Reports", log,
                    "Reference: Agarwal journal is Cell Reports")
    tracked_replace(p, "180", "31", log,
                    "Reference: Agarwal volume is 31")
    tracked_replace(p, ", 431-436.", ", 107663.", log,
                    "Reference: Agarwal article number is 107663")


def update_table4(doc, log):
    """Rewrite the leave-one-cancer-out table with corrected values."""
    target = None
    for t in doc.tables:
        header = [para_text(c.paragraphs[0]).strip() for c in t.rows[0].cells]
        if header[:3] == ["Training set", "Held-out", "Stage"]:
            target = t
            break
    if target is None:
        raise ValueError("[Table 4] leave-one-cancer-out table not found")

    for row in target.rows[1:]:
        cells = row.cells
        key = (cells[0].text.strip(), cells[2].text.strip())
        if key not in TABLE4:
            raise ValueError(f"[Table 4] unexpected row {key}")
        for cell, new in zip(cells[3:6], TABLE4[key]):
            old = para_text(cell.paragraphs[0]).strip()
            if old == new:
                continue
            tracked_replace(cell.paragraphs[0], old, new, log,
                            f"Table 4: {key[0]} {key[1]}")


def replace_figures(src: Path, dst: Path) -> list[str]:
    """Rewrite the docx with the stale figures restored at full resolution.

    The embedded Figure 2 is the superseded October panel C/D (single-stage
    permutation, observed AUC 0.685) and Figure 4 holds the pre-alignment
    cross-dataset values; both contradict the updated text. A Word save also
    downsampled every figure to 1430 px wide, so these two are restored at
    source resolution.
    """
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


def write_changelog(path: Path, src: Path, out: Path, log) -> None:
    lines = [
        f"# Cross-dataset update changelog ({dt.date.today()})",
        "",
        f"Source docx: `{src.name}`  ",
        f"Output docx: `{out.name}` (edits tracked, author \"{AUTHOR}\")  ",
        "Numbers from: `results/cross_dataset/corrected/reports/"
        "cross_validation_report.md` and "
        "`results/cross_dataset/alignment_audit/`",
        "",
        "Cause: GO-slim columns were matched across cohorts by position rather "
        "than by GO accession (only 2 of 150 indices agree), so cross-dataset "
        "experiments trained and tested on different GO terms. Fixed in "
        "commit ed535c2.",
        "",
        "| # | Location | Old | New |",
        "|---|---|---|---|",
    ]
    for i, (ctx, old, new) in enumerate(log, 1):
        o = (old or "(inserted)").replace("|", r"\|")
        n = new.replace("|", r"\|")
        lines.append(f"| {i} | {ctx} | {o} | {n} |")
    lines += [
        "",
        "## Also changed",
        "",
        "- Figure 2 image replaced with the rebuilt full-resolution panel; the "
        "embedded copy was the superseded October version whose panel C showed "
        "a single stage at AUC 0.685.",
        "- Figure 4 image replaced with the panel rebuilt from the corrected "
        "cross-dataset run.",
        "- Supplementary Table S3 regenerated from the corrected report "
        "(results/ucec/supplementary/Table_S3_cross_dataset_results.csv).",
        "",
        "## Not changed (needs author decision)",
        "",
        "- Figures 1 and 3-6 were downsampled to 1430 px wide by a Word save "
        "and should be re-inserted at full resolution before submission.",
        "- Related-work descriptions of McShane et al. (2016) and Wilhelm et "
        "al. (2014), and the suggested addition of Barzine et al. (2020).",
        "- Whether the consistent 136-feature configuration should become the "
        "principal cross-cancer analysis.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--docx", default=str(DEFAULT_DOCX))
    args = ap.parse_args()

    src = Path(args.docx)
    if not src.exists():
        raise SystemExit(f"Manuscript not found: {src}")
    out = src.with_name(src.stem + "_crossdataset_update.docx")
    staged = src.with_name(src.stem + "_crossdataset_staged.docx")

    # Swap Figure 2 first, then apply text edits to the rewritten file so the
    # image replacement and the tracked changes land in one output.
    replace_figures(src, staged)
    try:
        doc = Document(str(staged))
        log = []
        apply_edits(doc, log)
        update_table4(doc, log)
        doc.save(str(out))
    finally:
        if staged.exists():
            staged.unlink()

    changelog = out.with_name("crossdataset_update_changelog.md")
    write_changelog(changelog, src, out, log)

    print(f"Wrote {out}")
    print(f"Wrote {changelog}")
    print(f"{len(log)} tracked edits, author {AUTHOR!r}")
    for ctx, old, _ in log:
        print(f"  - {ctx}" + ("" if old else "  (insertion)"))


if __name__ == "__main__":
    main()
