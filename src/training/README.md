# Training MADE

The two stages call the [PyTorch objectives](../objectives.py). Run the commands from the repository root with the dependencies in [requirements-training.txt](../../requirements-training.txt). Supply your own input records, model paths and step verifier.

## Paired supervision

Each input record contains a canonical `pair_id`, `family`, `tier`, `sample_weight` and chat `messages` ending in an assistant JSON response. The assistant response contains `steps` and a `final_answer` with `family`, `subtype` and `direction_tag`.

Use the prepared pair weight $c_i w_i$. [Consensus](../teacher/merge_consensus.py) caps the tier and agreement weight at 2.5, [audit](../teacher/apply_reasoning_safety.py) multiplies it by the quality score, and [preparation](../data/prepare_phase_c.py) applies the 0.7 factor for initial records with at most one agreeing family vote. For targeted additions use `--low_consensus_penalty 1` during preparation. The trainer counts each pair once for family frequency and divides its weighted loss by the square root of that count.

```sh
python -m src.data.build_mirror_sft_corpus --input train.jsonl --output paired.jsonl
python -m src.training.sft_train --train_file paired.jsonl --output_dir adapters/sft
```

The loader keeps the full_correct and family_correct tiers. It groups AB and BA before batching. Each order contributes its mean assistant-token negative log likelihood. For a warm restart pass `--adapter_init` and a new output directory.

The direction penalty uses the logits immediately before the first token of the final direction value. The four values must have distinct first tokens. Their order is `a_to_b`, `b_to_a`, `bidirectional`, `n/a`. Only the first two probabilities exchange places before computing the forward KL. The default coefficient is 0.1.

| `--symmetry_mode` | Penalty |
|---|---|
| `direction` (default) | Aligned four-way KL |
| `direction_family` | Direction KL plus mean vocabulary KL over the family value |
| `whole_trace` | Direction KL plus mean vocabulary KL over the remaining response positions |
| `disabled` | No consistency penalty |

The two broader scopes compare equal-length spans in order. The default context limit is 4,096 tokens including the chat template and response. Check both orders before training. If a record exceeds the limit, shorten the prompt consistently for both orders or set `--max_length` to a supported larger context. The loader rejects truncated targets.

## Controlled preferences

Start from training records with verified answers. The default builder edits one final field and holds the explanation fixed. Score both responses with the same step verifier.

```sh
python -m src.teacher.build_preference_pairs --teacher_clean train.jsonl --output edits.jsonl
python -m src.teacher.score_preferences --input edits.jsonl --output scored.jsonl \
    --base_model "$PRM_BASE" --adapter "$PRM_ADAPTER"
python -m src.training.dpo_mirror --pref_file scored.jsonl \
    --sft_adapter adapters/sft --output_dir adapters/dpo
```

Each comparison contains a shared message list in `prompt`, two JSON strings in `chosen` and `rejected`, and acceptance probabilities in `chosen_steps` and `rejected_steps`. Include one probability per explanation step followed by the final answer probability. The reward is the minimum probability plus 0.05 times the final probability. The clipped chosen-minus-rejected reward difference weights each DPO loss before summation. Both policy and frozen reference start from the same SFT adapter. The default DPO scale is 0.1.
