"""Refute the 'MADE is a k-NN over neighbour labels' hypothesis WITHOUT any new
GPU run, using existing AB/BA predictions + the neighbour blocks already in the
eval prompts.

Two provable arguments, each with an empirical number:

(A) DIRECTION  -- a hard mathematical ceiling.
    Retrieval is order-invariant: the k neighbours surfaced for the unordered
    pair {A,B} (and their stored labels) are identical whether the query is
    shown as (A,B) or (B,A). Any predictor whose direction output is a function
    of the neighbour labels alone (a k-NN-in-disguise) must therefore return the
    SAME direction tag for (A,B) and (B,A). But for a strictly directional pair
    the two correct tags are OPPOSITE (a_to_b vs b_to_a). Hence such a predictor
    is correct on at most ONE of the two orderings => <= 50% direction accuracy
    on directional pairs under mirrored evaluation, and it can NEVER get both
    orders right (perfect-flip rate = 0%). We measure MADE's numbers.

(B) SUBTYPE  -- a set-membership ceiling.
    A k-NN vote can only output a label that appears among the k neighbours.
    So its subtype recall is upper-bounded by how often the gold subtype is
    present in the k retrieved neighbours. We measure how often MADE predicts
    the correct subtype even though the gold subtype is ABSENT from all k
    neighbours -- each such case is a strict counterexample to k-NN copying.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
ARROW = "\u2192"
# neighbour line: "... <-> ... -> Family/subtype [dir pol]  sim=0.66"
_NB_LABEL = re.compile(ARROW + r"\s*([A-Za-z_]+)/([^\s]+)\s+\[")


def load_gold():
    t = pq.read_table(
        ROOT / "data_processed/labels_hierarchical.parquet",
        columns=["pair_id", "a_id", "b_id", "family", "subtype",
                 "bidirectional", "subject_drugbank_id", "object_drugbank_id"],
    ).to_pylist()
    g = {}
    for r in t:
        # gold direction relative to the canonical (a_id, b_id) ordering
        if r["bidirectional"]:
            d = "bidirectional"
        elif r["subject_drugbank_id"] and r["object_drugbank_id"]:
            if r["subject_drugbank_id"] == r["a_id"]:
                d = "a_to_b"
            elif r["subject_drugbank_id"] == r["b_id"]:
                d = "b_to_a"
            else:
                d = "n/a"
        else:
            d = "n/a"
        g[r["pair_id"]] = {"family": r["family"], "subtype": r["subtype"],
                           "dir_ab": d}
    return g


def flip(d):
    return {"a_to_b": "b_to_a", "b_to_a": "a_to_b"}.get(d, d)


def load_preds(path):
    ab, ba = {}, {}
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        pid = r.get("pair_id")
        fp = r.get("final_prediction") or {}
        rec = {"family": fp.get("family"), "subtype": fp.get("subtype"),
               "dir": fp.get("direction_tag"), "abstain": bool(fp.get("abstain", False))}
        o = (r.get("input_order") or "ab").lower()
        (ab if o == "ab" else ba).setdefault(pid, rec)
    return ab, ba


def neighbour_subtypes(prompts_path):
    """pair_id -> set of neighbour subtypes visible in its prompt."""
    out = {}
    for line in open(prompts_path):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        pid = r.get("pair_id")
        user = next((m["content"] for m in r["messages"] if m["role"] == "user"), "")
        subs = {m.group(2) for m in _NB_LABEL.finditer(user)}
        out[pid] = subs
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--preds", required=True)
    ap.add_argument("--prompts", required=True)
    args = ap.parse_args()

    gold = load_gold()
    ab, ba = load_preds(args.preds)
    nb = neighbour_subtypes(args.prompts)

    pids = [p for p in ab if p in gold]

    # ---- (A) DIRECTION ----
    directional = [p for p in pids if gold[p]["dir_ab"] in ("a_to_b", "b_to_a")]
    both = [p for p in directional if p in ba]
    ab_ok = sum(1 for p in both if not ab[p]["abstain"] and ab[p]["dir"] == gold[p]["dir_ab"])
    ba_ok = sum(1 for p in both if not ba[p]["abstain"] and ba[p]["dir"] == flip(gold[p]["dir_ab"]))
    flip_ok = sum(1 for p in both
                  if not ab[p]["abstain"] and not ba[p]["abstain"]
                  and ab[p]["dir"] == gold[p]["dir_ab"]
                  and ba[p]["dir"] == flip(gold[p]["dir_ab"]))
    nboth = max(1, len(both))

    # ---- (B) SUBTYPE ----
    have_nb = [p for p in pids if p in nb and nb[p]]
    correct_sub = [p for p in have_nb
                   if not ab[p]["abstain"] and ab[p]["subtype"] == gold[p]["subtype"]]
    gold_absent = [p for p in have_nb if gold[p]["subtype"] not in nb[p]]
    correct_and_absent = [p for p in correct_sub if gold[p]["subtype"] not in nb[p]]

    print(f"================  {args.split}  ================")
    print(f"[A] DIRECTION  (strictly directional pairs, n={len(both)})")
    print(f"    k-NN-copy ceiling (mirrored eval): <= 50%  direction acc; perfect-flip = 0%")
    print(f"    MADE  AB direction acc : {ab_ok/nboth:.3f}")
    print(f"    MADE  BA direction acc : {ba_ok/nboth:.3f}")
    print(f"    MADE  perfect-flip rate: {flip_ok/nboth:.3f}   (correct in BOTH orders)")
    print()
    print(f"[B] SUBTYPE  (pairs with >=1 neighbour, n={len(have_nb)})")
    print(f"    gold subtype ABSENT from all k neighbours: {len(gold_absent)}/{len(have_nb)}"
          f"  = {len(gold_absent)/max(1,len(have_nb)):.3f}")
    print(f"      (a k-NN vote is structurally UNABLE to predict the gold subtype for these)")
    print(f"    MADE correct-subtype predictions           : {len(correct_sub)}")
    print(f"    ...of which gold subtype was ABSENT from nb : {len(correct_and_absent)}"
          f"  ({len(correct_and_absent)/max(1,len(correct_sub)):.1%} of correct subtypes)")
    print(f"      (each is a strict counterexample to subtype-copying)")
    print()


if __name__ == "__main__":
    main()
