"""Build a *neighbour-label-masked* variant of an eval-prompt file.

Keep the example pairs and scores, hiding their labels. This optional input transformation changes the prompt distribution.

Run (produces a *.masked_neighbors.prompts.jsonl next to the input):
  python -m src.data.mask_neighbor_labels \
      --input  outputs/eval_prompts/pair_cold_val_5000_stratified.with_neighbors.prompts.jsonl \
      --output outputs/eval_prompts/pair_cold_val_5000_stratified.masked_neighbors.prompts.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

# The arrow in a neighbour line is a literal "->" (U+2192). We replace everything
# from that arrow up to the trailing "sim=" token. [^\n] keeps it on one line.
_ARROW = "\u2192"
_NEIGHBOR_LABEL_RX = re.compile(_ARROW + r"[^\n]*?(\s+sim=)")
_HEADER_RX = re.compile(
    r"\[Top mechanistic-neighbor pairs and their labels[^\]]*\]")
_LABEL_REPL = _ARROW + " [neighbor label withheld]" + r"\1"
_HEADER_REPL = ("[Top mechanistic-neighbor pairs (LABELS WITHHELD) \u2014 use "
                "their drug-level evidence and similarity, not their stored labels]")


def mask_user_content(text: str) -> tuple[str, int]:
    """Return (masked_text, n_labels_masked)."""
    n = len(_NEIGHBOR_LABEL_RX.findall(text))
    masked = _NEIGHBOR_LABEL_RX.sub(_LABEL_REPL, text)
    masked = _HEADER_RX.sub(_HEADER_REPL, masked)
    return masked, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    inp, outp = Path(args.input), Path(args.output)
    outp.parent.mkdir(parents=True, exist_ok=True)

    n_rows = n_rows_masked = n_labels = 0
    with inp.open() as fin, outp.open("w") as fout:
        for line in fin:
            if not line.strip():
                continue
            rec = json.loads(line)
            n_rows += 1
            row_masked = 0
            for m in rec.get("messages", []):
                if m.get("role") == "user" and isinstance(m.get("content"), str):
                    m["content"], k = mask_user_content(m["content"])
                    row_masked += k
            if row_masked:
                n_rows_masked += 1
                n_labels += row_masked
            rec["neighbor_labels_masked"] = True
            fout.write(json.dumps(rec) + "\n")

    print(f"[mask] rows={n_rows:,}  rows_with_masked_neighbors={n_rows_masked:,}  "
          f"neighbor_labels_masked={n_labels:,}")
    print(f"[mask] wrote {outp}")


if __name__ == "__main__":
    main()
