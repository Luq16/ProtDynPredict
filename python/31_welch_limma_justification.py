#!/usr/bin/env python3
"""Replace the Welch's t-test apologia with the evidence already in hand.

Methods 2.1 paragraph 22 contradicted itself. Sentence 2 said:

    We chose Welch's t-test over moderated approaches (e.g., limma) because
    our objective was not optimal DE calling per se but rather label
    assignment for the ML task; we note that the intrinsic-feature signal
    should be robust to the DE calling method if it reflects genuine biology,
    though testing robustness to alternative methods (limma, DEqMS) remains
    a future direction.

Four sentences later, the same paragraph reports the completed limma
comparison: identical fold changes, r = 0.97 on adjusted p-values, no DE
versus unchanged switches, no direction reversals, 97.3% concordance. The
paragraph promises as future work something it then does. The seam is
visible in consolidated_pass_changelog.md line 15, where an earlier pass
inserted the limma result into this paragraph without removing the hedge
that preceded it.

The apologia is also self-undermining. "Our objective was not optimal DE
calling per se" concedes that label quality matters less here, when label
quality is the foundation of every downstream result; the paper's own
limitations about the ambiguous-class separation gap and threshold
sensitivity are precisely about label construction. The measured
concordance is a far better defence than the concession.

Three changes:

1. The apologia and the "future direction" clause are replaced with the
   statistical reason for the test -- Welch tolerates unequal variances and
   unequal group sizes, which is what tumor-versus-normal CPTAC data have.
   The empirical defence is left to the sentences already in the paragraph
   rather than restated, to avoid saying 97.3% twice.

2. The limma comparison is scoped to UCEC. It was run on 9,783 UCEC gene
   symbols only; "Results were robust to the choice of statistical test"
   otherwise reads as covering all three cohorts, and COAD and LUAD were
   never retested.

3. What the comparison does and does not establish is stated. It shows
   label assignment is insensitive to the test; it does not show predictive
   performance is, which would need the models retrained on limma labels.

DEqMS is dropped rather than kept as future work. R/fetch_real_data_deqms.R
exists but produced no output, and an unrun comparison belongs in the
Future Directions paragraph if anywhere, not in Methods.

Verified against the committed tables before editing:

    Supplementary_Table_Welch_vs_limma_summary.csv
      total compared              9783
      log2FC Pearson              1.0000
      -log10(adj p) Pearson       0.9662   -> 0.97 as reported
      overall concordance         9523 / 9783 (97.3%)
      DE <-> Unchanged              0
      direction (Up <-> Down)       0
      Ambiguous <-> Unchanged     256

    crosstab additionally shows 2 Ambiguous->Down and 2 Down->Ambiguous,
    so four proteins do cross the trained/excluded boundary. Neither
    reported claim covers that case, and both remain true.

No reported number changes.
"""

from __future__ import annotations

import csv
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

para_text = _cdu.para_text
tracked_replace = _cdu.tracked_replace
find_paragraph = _cdu.find_paragraph

AUTHOR = "ProtDynPredict Welch/limma justification"
_cdu.AUTHOR = AUTHOR

MANUSCRIPT = BASE / "results" / "ucec" / "manuscript"
SUMMARY = MANUSCRIPT / "Supplementary_Table_Welch_vs_limma_summary.csv"
CROSSTAB = MANUSCRIPT / "Supplementary_Table_Welch_vs_limma_crosstab.csv"
DEFAULT_DOCX = (MANUSCRIPT /
                "ProtDynPredict_manuscript_revision.updated_edited2_"
                "biorxiv_preserve_flow_validation_update_"
                "v6_on_author_edits_tracked.docx")

# What the manuscript asserts, checked against the summary table before any
# edit is applied. Keys are the table's own Metric strings.
ASSERTED = {
    "Total proteins compared": "9783",
    "log2FC Pearson correlation": "1.0000",
    "Overall classification concordance": "9523 / 9783 (97.3%)",
    "Proteins changing DE <-> Unchanged": "0",
    "Proteins changing direction (Up <-> Down)": "0",
}

EDITS = [
    ("For each cancer type, differential expression between tumor and normal",
     "We chose Welch\u2019s t-test over moderated approaches (e.g., limma) "
     "because our objective was not optimal DE calling per se but rather "
     "label assignment for the ML task; we note that the intrinsic-feature "
     "signal should be robust to the DE calling method if it reflects "
     "genuine biology, though testing robustness to alternative methods "
     "(limma, DEqMS) remains a future direction.",
     "This test accommodates unequal variances and unequal sample sizes "
     "between the tumor and normal groups.",
     "Methods 2.1: apologia and contradictory future-direction clause removed"),

    ("Results were robust to the choice of statistical test",
     "Results were robust to the choice of statistical test: a parallel "
     "analysis using limma's moderated t-test",
     # "a parallel analysis" must survive as the subject: the sentence
     # continues "... (Ritchie et al., 2015) yielded identical fold-changes".
     "To assess the sensitivity of label assignment to this choice, a "
     "parallel analysis in the UCEC cohort using limma's moderated t-test",
     "Methods 2.1: limma comparison scoped to UCEC"),

    ("with 97.3% overall concordance across all four categories",
     "with 97.3% overall concordance across all four categories "
     "(Supplementary Table S7).",
     "with 97.3% overall concordance across all four categories "
     "(Supplementary Table S7). This establishes that label assignment is "
     "insensitive to the choice of test; it does not establish the same for "
     "predictive performance, which would require retraining the models on "
     "limma-derived labels.",
     "Methods 2.1: scope of the robustness claim stated"),
]

EXPECT_PRESENT = [
    "using Welch\u2019s t-test on the log2-transformed abundance values. This "
    "test accommodates unequal variances and unequal sample sizes between the "
    "tumor and normal groups. Resulting p-values were corrected for multiple "
    "testing",
    "To assess the sensitivity of label assignment to this choice, a parallel "
    "analysis in the UCEC cohort using limma's moderated t-test with "
    "empirical Bayes variance shrinkage (Ritchie et al., 2015) yielded "
    "identical fold-changes",
    "it does not establish the same for predictive performance, which would "
    "require retraining the models on limma-derived labels.",
]
EXPECT_ABSENT = [
    "not optimal DE calling per se",
    "remains a future direction",
    "Results were robust to the choice of statistical test",
]

# "DEqMS" must leave the Methods paragraph but stay in Future Directions,
# where the fifth priority is testing whether the PREDICTIVE SIGNAL survives
# alternative DE callers. That is retraining, which was never done, so it is
# a genuine future direction -- unlike the label-concordance check, which
# was done and is what the Methods hedge wrongly deferred.
METHODS_ANCHOR = "differential expression between tumor and normal"
EXPECT_ABSENT_IN_METHODS = ["DEqMS"]
FUTURE_ANCHOR = "Six directions are immediate priorities."
EXPECT_PRESENT_IN_FUTURE = [
    "robust to alternative DE calling methods (limma, DEqMS, SAM)",
]


def check_asserted():
    """Confirm the paragraph's numbers before touching its prose."""
    rows = dict(r for r in csv.reader(SUMMARY.open()) if len(r) == 2)
    for metric, expected in ASSERTED.items():
        got = rows.get(metric)
        if got != expected:
            raise AssertionError(
                f"{metric}: manuscript asserts {expected!r}, table says {got!r}")
        print(f"  [ok] {metric} = {got}")
    # The crosstab holds a case neither claim names: DE <-> Ambiguous.
    ct = list(csv.DictReader(CROSSTAB.open()))
    cross = {r[ct[0] and "limma_class"]: r for r in ct}
    moved = int(cross["Ambiguous"]["Down"]) + int(cross["Down"]["Ambiguous"])
    print(f"  [--] {moved} proteins cross the DE/ambiguous boundary "
          f"(not covered by either claim, both still true)")


def apply_edits(doc, log):
    for anchor, old, new, note in EDITS:
        p = find_paragraph(doc, anchor, note)
        if old not in para_text(p):
            raise LookupError(f"[{note}] text not found:\n  {old[:140]}")
        tracked_replace(p, old, new, log, note)
        print(f"  [ok] {note}")


def verify(path):
    paras = [para_text(p) for p in Document(path).paragraphs]
    text = "\n".join(paras)
    for s in EXPECT_PRESENT:
        if s not in text:
            raise AssertionError(f"expected text missing:\n  {s[:160]}")
    for s in EXPECT_ABSENT:
        if s in text:
            raise AssertionError(f"text should be gone:\n  {s[:160]}")

    methods = [t for t in paras if METHODS_ANCHOR in t]
    if len(methods) != 1:
        raise AssertionError(f"methods paragraph: found {len(methods)}")
    for s in EXPECT_ABSENT_IN_METHODS:
        if s in methods[0]:
            raise AssertionError(f"should have left the Methods:\n  {s}")

    future = [t for t in paras if FUTURE_ANCHOR in t]
    if len(future) != 1:
        raise AssertionError(f"future directions paragraph: found {len(future)}")
    for s in EXPECT_PRESENT_IN_FUTURE:
        if s not in future[0]:
            raise AssertionError(f"should have stayed in Future Directions:\n  {s}")

    print(f"  [ok] {len(EXPECT_PRESENT)} present, {len(EXPECT_ABSENT)} absent, "
          f"DEqMS out of Methods and still in Future Directions")


def write_changelog(path, src, out, log):
    rows = dict(r for r in csv.reader(SUMMARY.open()) if len(r) == 2)
    lines = [
        f"# Welch's t-test justification ({dt.date.today()})",
        "",
        f"Source docx: `{src.name}`  ",
        f"Tracked master: `{out.name}` (author \"{AUTHOR}\")  ",
        "Clean copy: not written -- the author's own revisions are still "
        "pending in this lineage; accept or reject them in Word.",
        "",
        "No reported number changes.",
        "",
        "## The paragraph contradicted itself",
        "",
        "Methods 2.1 said testing against limma \"remains a future "
        "direction\" and then, four sentences later in the same paragraph, "
        "reported the completed limma comparison. The seam is recorded in "
        "`consolidated_pass_changelog.md` line 15: an earlier pass inserted "
        "the limma result here without removing the hedge in front of it.",
        "",
        "The removed clause was also self-undermining. \"Our objective was "
        "not optimal DE calling per se but rather label assignment for the "
        "ML task\" invites the obvious question -- if differential "
        "expression defines the ground truth, how can its quality matter "
        "less? Two of the paper's own limitations, the ambiguous-class "
        "separation gap and threshold sensitivity, are about exactly this. "
        "The measured concordance defends the choice better than the "
        "concession did.",
        "",
        "## Evidence checked before editing",
        "",
        "From `Supplementary_Table_Welch_vs_limma_summary.csv`:",
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for k in ("Total proteins compared", "log2FC Pearson correlation",
              "-log10(adj. p) Pearson correlation",
              "Overall classification concordance",
              "Proteins changing DE <-> Unchanged",
              "Proteins changing direction (Up <-> Down)",
              "Proteins changing Ambiguous <-> Unchanged"):
        lines.append(f"| {k} | {rows.get(k)} |")
    lines += [
        "",
        "Every figure the manuscript quotes reproduces: 97.3% is "
        "9,523/9,783, the p-value correlation 0.9662 rounds to the reported "
        "0.97, and both switch counts are zero.",
        "",
        "The crosstab holds one case neither claim names: 2 proteins move "
        "Ambiguous to Down and 2 move Down to Ambiguous. Four proteins "
        "therefore cross the boundary between trained-on and excluded. That "
        "is not a DE-versus-unchanged switch nor a direction reversal, so "
        "both reported claims stand as written.",
        "",
        "## Changes",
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
        "## Still broken: Supplementary Table S7 does not exist",
        "",
        "Paragraph 22 cites \"Supplementary Table S7\". "
        "`results/ucec/supplementary/` contains `Table_S1_*` through "
        "`Table_S6_*` and no S7. The Welch-versus-limma data live in the "
        "manuscript directory under three unnumbered names:",
        "",
        "- `Supplementary_Table_Welch_vs_limma_summary.csv`",
        "- `Supplementary_Table_Welch_vs_limma_crosstab.csv`",
        "- `Supplementary_Table_Welch_vs_limma_discordant.csv` (260 rows)",
        "",
        "S1-S6 are each cited once and each have a matching file; S7 is the "
        "only dangling citation. Not fixed here: deciding whether S7 is one "
        "table or three, and renumbering, is an authoring decision.",
        "",
        "## Outstanding",
        "",
        "- Accept or reject the tracked changes, then read Methods and "
        "Results through once end to end.",
        "- Word pagination. No renderer in this environment; these edits "
        "shorten paragraph 22 slightly.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DOCX
    if not src.exists():
        raise SystemExit(f"source not found: {src}")
    out = src.with_name(src.name.replace("_v6_on_author_edits_tracked",
                                        "_v7_on_author_edits_tracked"))
    if out.name == src.name:
        raise SystemExit(f"cannot derive an output name from {src.name}")

    print("Checking the numbers the paragraph asserts")
    check_asserted()

    shutil.copy(src, out)
    log = []
    print(f"Reading {src.name}")
    doc = Document(out)
    apply_edits(doc, log)
    doc.save(out)
    verify(out)
    print("  [--] no clean copy written: the author's own revisions are "
          "still pending here and are theirs to accept or reject")

    changelog = MANUSCRIPT / "welch_limma_justification_changelog.md"
    write_changelog(changelog, src, out, log)
    print(f"\nTracked: {out}\nChangelog: {changelog}\n{len(log)} changes")


if __name__ == "__main__":
    main()
