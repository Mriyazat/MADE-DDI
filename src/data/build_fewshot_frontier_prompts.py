"""Add k-shot in-context exemplars to the frontier-LLM prompt files.

Add worked demonstrations to the same evidence and retrieved examples.

Exemplars are drawn from a labelled *exemplar-source* prompt file (a warm/val
slice, never the cold test pairs), stratified across the 7 families so the demo
set is class-balanced. Each exemplar's assistant turn is the gold final_answer
JSON (family, subtype, direction_tag, polarity), matching the schema the model
is asked to emit.

Run (CPU, cheap; produces the few-shot prompts, then score with the frontier API):
  python -m src.data.build_fewshot_frontier_prompts \
      --query   outputs/eval_prompts/pair_cold_test_5000_stratified.with_neighbors.prompts.jsonl \
      --exemplars outputs/eval_prompts/drug_cold_val_5000_stratified.with_neighbors.prompts.jsonl \
      --k 6 \
      --output  outputs/eval_prompts/pair_cold_test_5000_stratified.fewshot6.prompts.jsonl

Then the existing frontier runner scores it unchanged:
  python -m src.inference.predict_with_frontier_llm \
      --prompts outputs/eval_prompts/pair_cold_test_5000_stratified.fewshot6.prompts.jsonl \
      --manifest outputs/eval_prompts/pair_cold_test_5000_stratified.manifest.jsonl \
      --output  outputs/eval_prompts/pred_gpt4o_fewshot6_pair_cold_500.jsonl \
      --provider openai --model gpt-4o --n_pairs 500 --stratified --temperature 0.0
"""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
LABELS = ROOT / "data_processed" / "labels_hierarchical.parquet"


def _direction_tag(row: dict) -> str:
    if row.get("bidirectional"):
        return "bidirectional"
    s, o, a, b = (row.get("subject_drugbank_id"), row.get("object_drugbank_id"),
                  row.get("a_id"), row.get("b_id"))
    if s == a and o == b:
        return "a_to_b"
    if s == b and o == a:
        return "b_to_a"
    return "n/a"


def _gold_answer(row: dict) -> str:
    fa = {
        "family": row["family"],
        "subtype": row["subtype"],
        "direction_tag": _direction_tag(row),
        "polarity": row.get("polarity"),
        "abstain": False,
    }
    return json.dumps({"final_answer": fa}, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", required=True, help="Test prompts to augment.")
    ap.add_argument("--exemplars", required=True,
                    help="Labelled prompt file to draw demonstrations from "
                         "(use a warm/val slice, never the cold test).")
    ap.add_argument("--k", type=int, default=6, help="Number of exemplars.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    random.seed(args.seed)

    labels = {r["pair_id"]: r for r in pq.read_table(LABELS).to_pylist()}

    # Pool of exemplar prompts, grouped by gold family for stratified sampling.
    by_family: dict[str, list] = defaultdict(list)
    with open(args.exemplars) as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            lab = labels.get(rec["pair_id"])
            if not lab:
                continue
            user = next((m["content"] for m in rec["messages"]
                         if m["role"] == "user"), None)
            if user is None:
                continue
            by_family[lab["family"]].append((user, _gold_answer(lab)))

    fams = sorted(by_family)
    if not fams:
        raise SystemExit("no labelled exemplars found")
    # Round-robin across families until we have K, so the demo set is balanced.
    demos: list[tuple[str, str]] = []
    fi = 0
    while len(demos) < args.k and any(by_family.values()):
        fam = fams[fi % len(fams)]
        if by_family[fam]:
            demos.append(by_family[fam].pop(random.randrange(len(by_family[fam]))))
        fi += 1
    print(f"[fewshot] built {len(demos)} exemplars across {len(fams)} families")

    demo_turns = []
    for u, a in demos:
        demo_turns.append({"role": "user", "content": u})
        demo_turns.append({"role": "assistant", "content": a})

    n = 0
    with open(args.query) as fin, open(args.output, "w") as fout:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            msgs = rec["messages"]
            system = [m for m in msgs if m["role"] == "system"]
            rest = [m for m in msgs if m["role"] != "system"]
            rec["messages"] = system + demo_turns + rest
            rec["fewshot_k"] = len(demos)
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print(f"[fewshot] wrote {n:,} k={len(demos)}-shot prompts -> {args.output}")


if __name__ == "__main__":
    main()
