#!/usr/bin/env python3
"""State the actual CPTAC data sources in the Methods.

Two Methods sentences describe data provenance that the code does not do.

1. Section 2.1 said: "Protein-level abundance matrices were retrieved using
   the cptac Python package, which provides access to harmonized mass
   spectrometry-based proteomics quantification. Where available, University
   of Michigan (umich) source data were used; otherwise, harmonized datasets
   were retrieved."

   The paragraph uses "harmonized" in two incompatible senses two sentences
   apart: descriptively, meaning reprocessed through a uniform pipeline, and
   then as the literal cptac API argument source='harmonized'. Read together
   they imply that umich data are NOT harmonized and that some cohorts fell
   through to a harmonized fallback. Neither is true.

   The fallback is dead code. In the installed cptac package,
   cptac.cancers.harmonized.Harmonized declares exactly two data files,
   somatic_mutation (PanCan_Union_Maf_Broad_WashU_v1.1.maf.gz) and
   ancestry_prediction (washu_mssm_consensus_ancestries.tsv.gz), and no
   proteomics load function for any cancer type, so
   get_proteomics(source='harmonized') at fetch_cptac_data.py:71 can never
   succeed. The third fallback, a bare get_proteomics(), cannot succeed
   either: with two proteomics sources registered (umich and bcm) and none
   named, Cancer.get_dataframe cannot resolve one and raises.

   UmichUcec, UmichCoad and UmichLuad all declare 'proteomics', so the first
   branch always succeeded. The package download cache confirms it directly:
   umich-ucec/, umich-coad/ and umich-luad/ each hold
   Report_abundance_groupby=protein_protNorm=MD_gu=2.tsv.gz, and there is no
   harmonized-*, broad-* or washu-* directory at all. bcm-ucec/ holds only
   transcriptomics, no BCM proteomics file, so UCEC proteomics could not have
   come from anywhere else.

   All three cohorts therefore share one quantification pipeline. That is the
   stronger claim and the one the cross-cancer analysis needs, because it
   removes pipeline differences as a confound for the pairwise and LOCO
   transfers. The sentence is rewritten to say so.

2. The Orthogonal validation paragraph did not name the transcriptomics
   source. 06_orthogonal_validation.py:166 tries, in order, bcm, broad,
   washu, umich, harmonized. Only bcm, broad and washu register
   'transcriptomics' for UCEC (umich has proteomics only; harmonized has
   neither), so bcm wins on the first attempt. The cache agrees: the sole
   transcriptomics file present is
   bcm-ucec/UCEC-gene_rsem_removed_circRNA_tumor_normal_UQ_log2(x+1)_BCM.txt.gz.
   The source and its processing are now stated.

3. Data Availability said the data were "accessed via the cptac Python
   package (v0.9)". The only cptac on this machine is 1.5.14
   (site-packages/cptac/version.py), which is the version that reproduced the
   results. The source= argument this code depends on belongs to the 1.x
   multi-source API, so v0.9 is not the version that produced these matrices.
   Corrected to v1.5.14.

A first run of this pass claimed that one quantification source "means the
cross-cancer comparisons are not confounded by differences in upstream
processing". That overreaches, and "upstream" was the wrong word: upstream of
the computational pipeline is sample preparation and acquisition, which do
differ across cohorts. A shared pipeline removes one source of confounding,
not all of them. Reworded to claim only what it supports, with the residual
differences named.

No numbers change. This pass is descriptive only.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import shutil
import sys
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

AUTHOR = "ProtDynPredict data source provenance"
_cdu.AUTHOR = AUTHOR

MANUSCRIPT = BASE / "results" / "ucec" / "manuscript"
DEFAULT_DOCX = (MANUSCRIPT /
                "ProtDynPredict_manuscript_revision.updated_edited2_"
                "biorxiv_preserve_flow_validation_update_v4_tracked.docx")

# The Methods 2.1 sentence straddles a run boundary that falls between
# "source data were " and "used; otherwise", so it cannot be replaced in one
# operation -- tracked_replace works within a single run. Split into two
# single-run edits whose concatenation reads correctly; verified below.
EDITS = [
    ("Quantitative proteomics data were obtained from CPTAC",
     "matrices were retrieved using the cptac Python package, which provides "
     "access to harmonized mass spectrometry-based proteomics quantification. "
     "Where available, University of Michigan (umich) source data were ",
     "matrices for all three cohorts were retrieved using the cptac Python "
     "package from the University of Michigan (umich) source, which supplies "
     "median-normalized protein-group abundances expressed as log2 ratios "
     "relative to a pooled reference channel. Use of a consistent "
     "quantification pipeline across cohorts reduced potential variability "
     "attributable to differences in computational processing, although "
     "differences in sample preparation, instrumentation, and batch "
     "structure may remain",
     "Methods 2.1: umich named as the sole proteomics source (part 1)"),

    ("Quantitative proteomics data were obtained from CPTAC",
     "used; otherwise, harmonized datasets were retrieved. Proteins",
     ". Proteins",
     "Methods 2.1: unreachable harmonized fallback removed (part 2)"),

    ("Biological coherence was assessed in two ways.",
     "local gene-level proteomics DE results were compared against matched "
     "CPTAC transcriptomics for the same UCEC tumor-versus-normal contrast.",
     "local gene-level proteomics DE results were compared against matched "
     "CPTAC UCEC transcriptomics for the same tumor-versus-normal contrast, "
     "taken from the Baylor College of Medicine (bcm) source as gene-level "
     "RSEM estimates with circular RNA removed, upper-quartile normalized, "
     "log2(x+1) transformed, and annotated against GENCODE v34.",
     "Methods: transcriptomics source (bcm) and its processing stated"),

    # ── Data Availability: the stated package version is not the one used ──
    ("CPTAC proteomics data were accessed via the cptac Python package",
     "accessed via the cptac Python package (v0.9).",
     "accessed via the cptac Python package (v1.5.14).",
     "Data Availability: cptac version corrected to the one installed"),
]

# Sentences that must read correctly once the two part-edits are joined.
EXPECT_PRESENT = [
    "Protein-level abundance matrices for all three cohorts were retrieved "
    "using the cptac Python package from the University of Michigan (umich) "
    "source, which supplies median-normalized protein-group abundances "
    "expressed as log2 ratios relative to a pooled reference channel. Use of "
    "a consistent quantification pipeline across cohorts reduced potential "
    "variability attributable to differences in computational processing, "
    "although differences in sample preparation, instrumentation, and batch "
    "structure may remain. Proteins with greater than 50% missing values "
    "across samples were excluded.",
    "Baylor College of Medicine (bcm) source as gene-level RSEM estimates",
    "cptac Python package (v1.5.14).",
]
EXPECT_ABSENT = [
    "otherwise, harmonized datasets were retrieved",
    "Where available, University of Michigan",
    "access to harmonized mass spectrometry-based",
    "cptac Python package (v0.9)",
    # The overreach codex caught: a shared computational pipeline removes one
    # source of confounding, not all of them.
    "not confounded by differences in upstream processing",
]


def apply_edits(doc, log):
    for anchor, old, new, note in EDITS:
        p = find_paragraph(doc, anchor, note)
        if old not in para_text(p):
            raise LookupError(f"[{note}] text not found:\n  {old[:120]}")
        tracked_replace(p, old, new, log, note)
        print(f"  [ok] {note}")


def verify(path):
    doc = Document(path)
    text = "\n".join(para_text(p) for p in doc.paragraphs)
    for s in EXPECT_PRESENT:
        if s not in text:
            raise AssertionError(f"expected text missing:\n  {s[:160]}")
    for s in EXPECT_ABSENT:
        if s in text:
            raise AssertionError(f"text should be gone:\n  {s[:160]}")
    print(f"  [ok] {len(EXPECT_PRESENT)} present, "
          f"{len(EXPECT_ABSENT)} absent -- {path.name}")


def write_changelog(path, src, out, clean, log):
    lines = [
        f"# CPTAC data source provenance ({dt.date.today()})",
        "",
        f"Source docx: `{src.name}`  ",
        f"Tracked master: `{out.name}` (author \"{AUTHOR}\")  ",
        (f"Clean copy: `{clean.name}`" if clean is not None else
         "Clean copy: not written -- the author's own revisions are still "
         "pending in this lineage; accept or reject them in Word."),
        "",
        "No reported number changes. Both edits are descriptive.",
        "",
        "## 1. \"Harmonized\" was used in two senses, and the fallback never ran",
        "",
        "Methods 2.1 read: \"the cptac Python package, which provides access "
        "to harmonized mass spectrometry-based proteomics quantification. "
        "Where available, University of Michigan (umich) source data were "
        "used; otherwise, harmonized datasets were retrieved.\" The first "
        "\"harmonized\" is descriptive (reprocessed through a uniform "
        "pipeline); the second is the literal cptac argument "
        "`source='harmonized'`. Together they imply umich data are not "
        "harmonized and that some cohort fell through to a fallback.",
        "",
        "Neither holds. In the installed cptac package "
        "`cptac.cancers.harmonized.Harmonized` declares only:",
        "",
        "```python",
        "self.data_files = {",
        "    \"somatic_mutation\"    : \"PanCan_Union_Maf_Broad_WashU_v1.1.maf.gz\",",
        "    \"ancestry_prediction\" : \"washu_mssm_consensus_ancestries.tsv.gz\"",
        "}",
        "```",
        "",
        "There is no proteomics load function on that source for any cancer "
        "type, so `get_proteomics(source='harmonized')` "
        "(`fetch_cptac_data.py:71`) cannot succeed. The third fallback, a "
        "bare `get_proteomics()`, cannot succeed either: with two proteomics "
        "sources registered for these cohorts (umich and bcm) and none named, "
        "`Cancer.get_dataframe` refuses to pick one.",
        "",
        "`UmichUcec`, `UmichCoad` and `UmichLuad` each declare "
        "`'proteomics'`, so the first branch always succeeded. The package "
        "download cache confirms it:",
        "",
        "| Cached directory | Contents |",
        "|---|---|",
        "| `umich-ucec/`, `umich-coad/`, `umich-luad/` | "
        "`Report_abundance_groupby=protein_protNorm=MD_gu=2.tsv.gz` |",
        "| `bcm-ucec/` | transcriptomics only; no BCM proteomics file |",
        "| `harmonized-*`, `broad-*`, `washu-*` | absent |",
        "",
        "All three cohorts share one quantification pipeline. The Methods "
        "now say so, which is the stronger statement: it removes upstream "
        "processing differences as a confound for the pairwise and "
        "leave-one-cancer-out transfers.",
        "",
        "## 2. The transcriptomics source was unnamed",
        "",
        "`06_orthogonal_validation.py:166` tries `bcm`, `broad`, `washu`, "
        "`umich`, `harmonized` in order. Only the first three register "
        "`'transcriptomics'` for UCEC (umich carries proteomics only; "
        "harmonized carries neither), so `bcm` wins on the first attempt. "
        "The only transcriptomics file in the cache is "
        "`bcm-ucec/UCEC-gene_rsem_removed_circRNA_tumor_normal_UQ_log2(x+1)"
        "_BCM.txt.gz`, which fixes the processing now stated in the Methods: "
        "gene-level RSEM, circular RNA removed, upper-quartile normalized, "
        "log2(x+1), GENCODE v34 annotation.",
        "",
        "This is the source behind the rho = 0.6255 concordance and the "
        "9,780 matched genes in Section 3.4.",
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
        "## Not fixed here",
        "",
        "- `fetch_cptac_data.py:68-73` still carries the two unreachable "
        "fallback branches. They change no result; left alone so this pass "
        "touches no analysis code.",
        "- `06_orthogonal_validation.py:166` still lists `'harmonized'` among "
        "the transcriptomics sources, which is likewise dead.",
        "- Word pagination. No renderer is available in this environment. "
        "Edit 1 lengthens the Methods 2.1 paragraph by roughly two lines and "
        "edit 3 lengthens the Orthogonal validation paragraph by about one, "
        "so page breaks after Methods 2.1 will shift. Render before "
        "submitting.",
        "",
        "## Outstanding",
        "",
        "- Accept or reject the tracked changes, then read Methods and "
        "Results through once end to end.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DOCX
    if not src.exists():
        raise SystemExit(f"source not found: {src}")
    # Two lineages.
    #
    # "_v4_tracked" is the script-29 output, untouched since it was written.
    # Accepting its revisions yields a clean copy, so both are produced.
    #
    # "_v4_clean" is that pass's clean copy AFTER the author edited it in Word.
    # It carries the author's own pending w:ins/w:del, which are their review
    # decisions and must not be accepted on their behalf, so only the tracked
    # file is written and the author accepts in Word.
    if "_v4_clean" in src.name:
        out = src.with_name(src.name.replace("_v4_clean",
                                            "_v6_on_author_edits_tracked"))
        make_clean = False
    else:
        out = src.with_name(src.name.replace("_v4_tracked", "_v6_tracked"))
        make_clean = True
    if out.name == src.name:
        raise SystemExit(f"cannot derive an output name from {src.name}")
    clean = out.with_name(out.name.replace("_tracked", "_clean"))
    shutil.copy(src, out)

    log = []
    print(f"Reading {src.name}")
    doc = Document(out)
    apply_edits(doc, log)
    doc.save(out)
    verify(out)

    if make_clean:
        accept_all_revisions(out, clean)
        verify(clean)
        print(f"  [ok] clean copy {clean.name}")
    else:
        clean = None
        print("  [--] no clean copy written: the author's own revisions are "
              "still pending here and are theirs to accept or reject")

    changelog = MANUSCRIPT / "data_source_provenance_changelog.md"
    write_changelog(changelog, src, out, clean, log)
    print(f"\nTracked: {out}\nClean:   {clean}\nChangelog: {changelog}")
    print(f"{len(log)} changes")


if __name__ == "__main__":
    main()
