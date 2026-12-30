"""Score both sides of a controlled comparison with a frozen step verifier."""
import argparse
import json
from pathlib import Path

from src.teacher.prm_verify import PrmScorer, SEP_TOKEN
from src.teacher.score_traces_prm import _build_medprm_inputs
from src.training.dpo_mirror import validate_edit
from src.training.paired import records


def score(row, scorer):
    expected = validate_edit(row)
    result = dict(row)
    for side in ("chosen", "rejected"):
        messages = [*row["prompt"], {"role": "assistant", "content": row[side]}]
        question, solution, _ = _build_medprm_inputs({"messages": messages}, SEP_TOKEN)
        values = scorer.score(question, solution)
        if len(values) != expected or not all(0 <= x <= 1 for x in values):
            raise ValueError(f"{row['pair_id']}: missing or invalid {side} step scores")
        result[side + "_steps"] = values
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base_model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    scorer = PrmScorer(args.base_model, args.adapter, device=args.device, max_len=4096)
    with args.output.open("x", encoding="utf-8") as out:
        for row in records(args.input):
            out.write(json.dumps(score(row, scorer), ensure_ascii=False) + "\n")
