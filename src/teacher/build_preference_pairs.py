"""Construct one-field comparisons for step scoring and preference training.

The default strategies hold all reasoning steps fixed. Evidence and abstention
perturbations are separate diagnostics, excluded from preference training.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
from collections import Counter
from pathlib import Path

from src.teacher.schema import extract_json_block


_FAMILY_CONFUSION: dict[str, list[str]] = {
    # Hand-built family-confusion map matching the actual V4 family
    # vocabulary used in `data_processed/labels_hierarchical.parquet`.
    # Each family lists plausible cross-family confusions that a model
    # might emit; the `family_swap` strategy picks one as a hard
    # negative.
    "PK_Metabolism":   ["PK_Excretion",    "PK_Distribution"],
    "PK_Absorption":   ["PK_Distribution", "PK_Metabolism"],
    "PK_Distribution": ["PK_Metabolism",   "PK_Excretion"],
    "PK_Excretion":    ["PK_Metabolism",   "PK_Distribution"],
    "PD_Activity":     ["Efficacy",        "AdverseRisk"],
    "Efficacy":        ["PD_Activity",     "AdverseRisk"],
    "AdverseRisk":     ["PD_Activity",     "Efficacy"],
}

def _parse_trace(record: dict) -> dict | None:
    """Extract and JSON-parse the teacher's assistant message."""
    msgs = record.get("messages") or []
    asst = next((m for m in msgs if m.get("role") == "assistant"), None)
    if asst is None:
        return None
    raw = asst.get("content") or ""
    try:
        parsed = extract_json_block(raw)
    except Exception:
        return None
    if not isinstance(parsed, dict) or "final_answer" not in parsed:
        return None
    return parsed


def _render_trace(trace: dict) -> str:
    """Render a trace dict back to the string format the assistant produced.

    We emit compact canonical JSON (sorted keys are NOT used because
    the teacher's original key order matters for stylistic fidelity).
    """
    return json.dumps(trace, ensure_ascii=False, indent=None, separators=(",", ":"))


def _flip_direction_tag(tag: str) -> str | None:
    if tag == "a_to_b":
        return "b_to_a"
    if tag == "b_to_a":
        return "a_to_b"
    return None  # bidirectional / n/a -> no flip


# ======================================================================
# Strategies
# ======================================================================
def _mk_direction_flip(rec: dict, trace: dict) -> dict | None:
    fa = trace.get("final_answer") or {}
    tag = fa.get("direction_tag")
    flipped = _flip_direction_tag(tag)
    if flipped is None:
        return None

    return _single_edit(trace, "direction_tag", flipped, "direction_flip")

def _mk_evidence_drop(rec: dict, trace: dict) -> dict | None:
    steps = trace.get("steps") or []
    total_eids = sum(len(s.get("evidence_ids") or []) for s in steps)
    if total_eids < 2:
        return None

    rejected_trace = copy.deepcopy(trace)
    for step in rejected_trace.get("steps", []) or []:
        step["evidence_ids"] = []

    return {
        "mirror_type": "evidence_drop",
        "chosen":      _render_trace(trace),
        "rejected":    _render_trace(rejected_trace),
    }


def _mk_family_swap(rec: dict, trace: dict, rng: random.Random) -> dict | None:
    fa = trace.get("final_answer") or {}
    fam = fa.get("family")
    if fam not in _FAMILY_CONFUSION:
        return None
    candidates = [f for f in _FAMILY_CONFUSION[fam] if f != "AdverseRisk"]
    return _single_edit(trace, "family", rng.choice(candidates), "family_swap")


def _mk_abstain_unsafe(rec: dict, trace: dict) -> dict | None:
    """For tier==near_miss, build a pair where the original (wrong-commit)
    trace is *rejected* and a synthesized abstention is *chosen*.

    The synthesized chosen preserves the evidence-gathering steps (role
    in {pathway, protein, pk_flag, mechanism_of_action, evidence_gap})
    and replaces the conclusion with an abstention step + a conservative
    final_answer (family="abstain", direction_tag="n/a", abstain=True).
    """
    if rec.get("tier") != "near_miss":
        return None

    safe_trace = copy.deepcopy(trace)
    kept_steps = []
    for step in safe_trace.get("steps", []) or []:
        if step.get("role") == "conclusion":
            continue
        kept_steps.append(step)
    # Add a crisp abstention step.
    abst_id = max((s.get("step_id", 0) for s in kept_steps), default=0) + 1
    kept_steps.append({
        "step_id":        abst_id,
        "role":           "evidence_gap",
        "claim":          "The available retrieval evidence does not uniquely "
                          "determine the direction or subtype; declining to "
                          "commit is safer than a confident mis-prediction.",
        "evidence_ids":   [],
        "direction_tag":  "n/a",
    })
    kept_steps.append({
        "step_id":        abst_id + 1,
        "role":           "abstention",
        "claim":          "Abstaining on this pair.",
        "evidence_ids":   [],
        "direction_tag":  "n/a",
    })
    safe_trace["steps"] = kept_steps
    safe_trace["final_answer"] = {
        "family":        "abstain",
        "subtype":       "abstain",
        "direction_tag": "n/a",
        "polarity":      None,
        "abstain":       True,
        "confidence":    0.0,
    }

    return {
        "mirror_type": "abstain_unsafe",
        "chosen":      _render_trace(safe_trace),
        "rejected":    _render_trace(trace),
    }


def _single_edit(trace, field, value, kind):
    answer = trace["final_answer"]
    if not value or answer.get(field) == value:
        return None
    edited = dict(trace, final_answer={**answer, field: value})
    return dict(mirror_type=kind, chosen=_render_trace(trace), rejected=_render_trace(edited))


def _subtype_edit(rec, trace, rng):
    from src.teacher.prompt import SUBTYPE_VOCAB
    answer = trace["final_answer"]
    choices = [s for s in SUBTYPE_VOCAB.get(answer["family"], []) if s != answer["subtype"]]
    if choices:
        return _single_edit(trace, "subtype", rng.choice(choices), "subtype_swap")


_STRATEGY_IMPL = {
    "subtype_swap": _subtype_edit,
    "family_swap_to_adverse": lambda rec, tr, rng: _single_edit(
        tr, "family", "AdverseRisk", "family_swap_to_adverse"),
    "direction_flip": lambda rec, tr, rng: _mk_direction_flip(rec, tr),
    "evidence_drop":  lambda rec, tr, rng: _mk_evidence_drop(rec, tr),
    "family_swap":    lambda rec, tr, rng: _mk_family_swap(rec, tr, rng),
    "abstain_unsafe": lambda rec, tr, rng: _mk_abstain_unsafe(rec, tr),
}


# ======================================================================
# Main
# ======================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher_clean", required=True)
    ap.add_argument("--output",       required=True)
    ap.add_argument("--report",       default=None)
    ap.add_argument("--strategies",   default="direction_flip,subtype_swap,family_swap,family_swap_to_adverse")
    ap.add_argument("--max_per_pair", type=int, default=4)
    ap.add_argument("--seed",         type=int, default=42)
    ap.add_argument("--include_tiers", default="full_correct",
                    help="Comma-separated tiers to draw chosen traces from.")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    strategies = [s.strip() for s in args.strategies.split(",") if s.strip()]
    include_tiers = {t.strip() for t in args.include_tiers.split(",") if t.strip()}


    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    hist: Counter = Counter()
    skipped: Counter = Counter()
    n_in = n_out = 0

    with open(args.teacher_clean) as fin, open(out_path, "w") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            n_in += 1

            tier = rec.get("tier")
            if tier not in include_tiers:
                skipped[f"tier_excluded:{tier}"] += 1
                continue

            trace = _parse_trace(rec)
            if trace is None:
                skipped["bad_json"] += 1
                continue

            # Prompt = all messages except the assistant's final reply
            prompt_msgs = [m for m in rec.get("messages", [])
                           if m.get("role") != "assistant"]
            pair_id = rec.get("pair_id") or rec.get("pair_key") or ""

            per_pair_emitted = 0
            # Randomize strategy order so --max_per_pair picks a diverse set
            strat_order = strategies[:]
            rng.shuffle(strat_order)
            for strat in strat_order:
                if per_pair_emitted >= args.max_per_pair:
                    break
                impl = _STRATEGY_IMPL.get(strat)
                if impl is None:
                    skipped[f"unknown_strategy:{strat}"] += 1
                    continue
                out = impl(rec, trace, rng)
                if out is None:
                    skipped[f"strategy_na:{strat}"] += 1
                    continue
                pref = {
                    "pair_id":      pair_id,
                    "mirror_type":  out["mirror_type"],
                    "prompt":       prompt_msgs,
                    "chosen":       out["chosen"],
                    "rejected":     out["rejected"],
                    "source_tier":  tier,
                }
                fout.write(json.dumps(pref, ensure_ascii=False) + "\n")
                hist[out["mirror_type"]] += 1
                per_pair_emitted += 1
                n_out += 1

    print(f"[b6] read {n_in:,} teacher records; emitted {n_out:,} preference pairs")
    print(f"[b6] by mirror_type: {dict(hist)}")
    print(f"[b6] skipped: {dict(skipped)}")

    if args.report:
        rep_path = Path(args.report)
        rep_path.parent.mkdir(parents=True, exist_ok=True)
        with open(rep_path, "w") as f:
            f.write("# B6 -- Mirror preference-pair report\n\n")
            f.write(f"- input (`teacher_clean`): `{args.teacher_clean}`\n")
            f.write(f"- output                  : `{args.output}`\n")
            f.write(f"- records read            : {n_in:,}\n")
            f.write(f"- preference pairs emitted: {n_out:,}\n\n")
            f.write("## By mirror type\n\n| type | n |\n|---|---:|\n")
            for k, v in sorted(hist.items()):
                f.write(f"| `{k}` | {v:,} |\n")
            if skipped:
                f.write("\n## Skipped reasons\n\n| reason | n |\n|---|---:|\n")
                for k, v in sorted(skipped.items()):
                    f.write(f"| `{k}` | {v:,} |\n")
        print(f"[b6] wrote report {rep_path}")


if __name__ == "__main__":
    main()
