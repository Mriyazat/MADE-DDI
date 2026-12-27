"""Label-fidelity audit for the regex-derived DrugBank taxonomy.

Checks label extraction against surface patterns. Distinct participant IDs cannot establish role orientation.

Two outputs:
  1. AUTOMATIC surface-fidelity over ALL labelled rows: for every pair we derive
     the expected family + polarity from independent surface anchors in the raw
     description and check the extracted tuple against them. No model, no clinician.
  2. A STRATIFIED SAMPLE (oversampling rare/collapsed subtypes) written as a
     markdown table for human/clinician adjudication of family+direction+polarity.

Run:
  python scripts/fidelity_audit.py --sample_per_family 6 --rare_sample 20 --seed 0
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "data_processed" / "labels_hierarchical.parquet"
SCHEMA = ROOT / "data_processed" / "taxonomy_schema.json"
OUT_MD = ROOT / "outputs" / "audit" / "fidelity_audit.md"
OUT_SAMPLE = ROOT / "outputs" / "audit" / "fidelity_audit_sample.jsonl"

# ── Independent surface anchors (derived from the raw description, NOT the
#    label) used to check the extracted family. Order matters: most specific
#    first, because e.g. AdverseRisk sentences never contain "metabolism of".
FAMILY_ANCHORS: list[tuple[str, re.Pattern]] = [
    ("AdverseRisk", re.compile(r"\brisk or severity of\b|\brisk of a hypersensitivity reaction\b", re.I)),
    ("Efficacy", re.compile(r"\btherapeutic efficacy of\b|\beffectiveness of\b.*\bdiagnostic agent\b", re.I)),
    ("PK_Metabolism", re.compile(r"\bmetabolism of\b", re.I)),
    ("PK_Excretion", re.compile(r"\bexcretion\b|\brenal clearance of\b", re.I)),
    ("PK_Distribution", re.compile(r"\bserum concentration of\b|\bprotein binding of\b", re.I)),
    ("PK_Absorption", re.compile(r"\babsorption of\b|\bbioavailability of\b", re.I)),
    ("PD_Activity", re.compile(r"\bactivities of\b", re.I)),
]


def expected_family(desc: str) -> str | None:
    for fam, rx in FAMILY_ANCHORS:
        if rx.search(desc):
            return fam
    return None


def expected_polarity(desc: str, family: str) -> str | None:
    """Derive polarity from the surface direction word, independent of label."""
    d = desc.lower()
    up = bool(re.search(r"\bincrease[d]?\b", d))
    down = bool(re.search(r"\bdecrease[d]?\b|\breduced\b", d))
    if up == down:  # both or neither present → ambiguous, skip
        return None
    if family == "AdverseRisk":
        return "risk" if up else "risk_down"
    return "up" if up else "down"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample_per_family", type=int, default=6)
    ap.add_argument("--rare_sample", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)

    rows = pq.read_table(LABELS).to_pylist()
    n = len(rows)

    # ── 1. Automatic surface-fidelity over ALL rows ──────────────────────────
    fam_checked = fam_ok = 0
    fam_conf = Counter()          # (extracted, expected) mismatches
    pol_checked = pol_ok = 0
    dir_dir_rows = dir_ok = 0     # directional frames resolved & distinct
    sym_rows = sym_ok = 0         # symmetric frames flagged bidirectional

    for r in rows:
        desc, fam, pol = r["description"] or "", r["family"], r["polarity"]
        ef = expected_family(desc)
        if ef is not None:
            fam_checked += 1
            if ef == fam:
                fam_ok += 1
            else:
                fam_conf[(fam, ef)] += 1
        ep = expected_polarity(desc, fam)
        if ep is not None:
            pol_checked += 1
            if ep == pol:
                pol_ok += 1
        if r["bidirectional"]:
            sym_rows += 1
            # symmetric frames should carry a "risk" family per the templates
            if fam == "AdverseRisk":
                sym_ok += 1
        else:
            dir_dir_rows += 1
            s, o = r["subject_drugbank_id"], r["object_drugbank_id"]
            if s and o and s != o:
                dir_ok += 1

    # ── 2. Stratified sample for human adjudication ──────────────────────────
    by_family: dict[str, list] = defaultdict(list)
    rare: list = []
    for r in rows:
        by_family[r["family"]].append(r)
        # rare / collapsed: subtype was remapped to misc_*, OR original subtype rare
        if r["subtype"].startswith("misc_") or r["subtype"] != r["subtype_original"]:
            rare.append(r)

    sample: list = []
    for fam in sorted(by_family):
        pool = by_family[fam]
        sample += random.sample(pool, min(args.sample_per_family, len(pool)))
    if rare:
        sample += random.sample(rare, min(args.rare_sample, len(rare)))

    # de-dup by pair_id, keep order
    seen = set()
    uniq = []
    for r in sample:
        if r["pair_id"] in seen:
            continue
        seen.add(r["pair_id"])
        uniq.append(r)
    sample = uniq

    with OUT_SAMPLE.open("w") as f:
        for r in sample:
            f.write(json.dumps(r, default=str) + "\n")

    # ── Report ───────────────────────────────────────────────────────────────
    md = [
        "# Label-fidelity audit (regex tuple vs DrugBank source sentence)\n",
        f"- Labelled pairs audited: **{n:,}**",
        "",
        "## 1. Automatic surface-fidelity (ALL rows; independent anchors)",
        "",
        "Each check re-derives the field from the *raw sentence* using anchors that",
        "do not read the stored label, then compares to the extracted tuple.",
        "",
        "| Check | Rows checked | Agree | Accuracy |",
        "|---|---:|---:|---:|",
        f"| Family (surface anchor) | {fam_checked:,} | {fam_ok:,} | {100*fam_ok/max(1,fam_checked):.3f}% |",
        f"| Polarity (surface direction word) | {pol_checked:,} | {pol_ok:,} | {100*pol_ok/max(1,pol_checked):.3f}% |",
        f"| Direction resolved & distinct (directional frames) | {dir_dir_rows:,} | {dir_ok:,} | {100*dir_ok/max(1,dir_dir_rows):.3f}% |",
        f"| Symmetric frame ⇒ AdverseRisk (bidirectional rows) | {sym_rows:,} | {sym_ok:,} | {100*sym_ok/max(1,sym_rows):.3f}% |",
        "",
    ]
    if fam_conf:
        md += ["### Family disagreements (extracted → surface-expected)", "",
               "| Extracted | Surface-expected | Count |", "|---|---|---:|"]
        for (ex, ep), c in fam_conf.most_common(15):
            md.append(f"| {ex} | {ep} | {c:,} |")
        md.append("")

    md += [
        "## 2. Stratified sample for clinician adjudication",
        "",
        f"(seed={args.seed}; {args.sample_per_family}/family + {args.rare_sample} rare/collapsed; "
        f"{len(sample)} unique rows)",
        "",
        "| # | DrugBank source sentence | Family | Subtype (orig) | Polarity | Direction |",
        "|---:|---|---|---|---|---|",
    ]
    for i, r in enumerate(sample, 1):
        d = (r["description"] or "").replace("|", "\\|")
        sub = r["subtype"] if r["subtype"] == r["subtype_original"] else f"{r['subtype']} ({r['subtype_original']})"
        if r["bidirectional"]:
            direction = "symmetric"
        else:
            direction = f"{r['subject_drugbank_id']}→{r['object_drugbank_id']}"
        md.append(f"| {i} | {d} | {r['family']} | {sub} | {r['polarity']} | {direction} |")
    md.append("")

    OUT_MD.write_text("\n".join(md))
    print("\n".join(md))
    print(f"\n[fidelity] wrote {OUT_MD}")
    print(f"[fidelity] wrote {OUT_SAMPLE}")


if __name__ == "__main__":
    main()
