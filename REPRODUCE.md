# Reproduction guide

## 1. Run the software checks

Use Python 3.11 in an isolated environment. The synthetic suite runs on CPU. PyTorch is required for the gradient tests.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m src.checks
python scripts/verify_results.py
```

The tests exercise the metrics, abstention policy, synthetic preference construction, the evaluation harness and loss functions. The aggregate script checks consistency between numerators, denominators, point estimates and intervals. Recomputing the intervals requires pair-level outputs.

## 2. Follow the paper equations

[src/objectives.py](src/objectives.py) implements the supervised and preference objectives described in the paper. It is a standalone reference written for this release. See [the gradient tests](tests/test_paper.py) for numerical examples.

- Supply both sequence negative log likelihoods per pair, masking the prompt and padding. Gather four direction scores at the structured direction field. Their order is first to second, second to first, bidirectional and unspecified. Swap the first two columns of the reversed scores before computing KL.
- Weight the pair by its audit score divided by the square root of the training frequency of its family. The supervised term covers both responses.
- For each preference, supply policy and frozen-reference log probabilities for the chosen and rejected responses. The reward is the weakest step probability plus 0.05 times the final probability. Pass unpadded step probabilities, grouping traces of the same length per batch. The clipped reward difference weights the individual preference loss.

The research runners in [src/training](src/training) include exploratory settings. In particular, the SFT runner includes a family-token penalty and the DPO runner can weight by the chosen score alone. Running their defaults does **not** reproduce the direction-only and score-difference equations. Use the reference functions above for those objectives. This release does not provide a turnkey reproduction of the GPU runs.

The paper used Qwen2.5-7B-Instruct, LoRA rank 64 with scale 128, a 4,096-token context, three supervised epochs, a direction penalty of 0.1 and preference beta of 0.1. For the optional research runners, install `requirements-training.txt` in a compatible accelerator environment. Provider SDKs and vLLM are optional and depend on the selected backend. Keep credentials outside the repository. Only use providers approved for your data.

## 3. Construct the benchmark locally

The parser targets the April 2026 DrugBank XML release. Place your authorized copy at `data_raw/drugbank_2026-04.xml`. Run from the repository root in a fresh workspace. These commands create or replace local processed files.

```sh
mkdir -p data_processed outputs/audit
python -m src.data.parse_drugbank
python -m src.data.build_taxonomy
python -m src.data.build_splits
python scripts/fidelity_audit.py
```

The final audit checks family phrases and polarity cues. Its check for distinct participant IDs cannot establish their orientation. It also creates a local sample containing source text. Keep the outputs private.

| Manifest name | Paper name | Test condition | Training pairs | Test pairs |
|---|---|---|---:|---:|
| random_full | Both-Seen | Pairs held out within families | 1,163,189 | 145,401 |
| drug_cold | Any-New | At least one test-group drug | 935,130 | 279,203 |
| pair_cold | Both-New | Both drugs in the test group | 935,130 | 15,034 |

The selected 24,996 trace-generation pairs come from the intersection of training sets. Retrieval searches the Both-Seen training collection with both query drugs excluded. For the drug-based splits, a retrieved example can contain another held-out drug. Additional pathway and protein resources are needed for the evidence pipeline. See [context construction](src/teacher/context_builder.py), [feature signatures](src/data/build_signatures.py) and [prompt formatting](src/teacher/prompt.py).

## 4. Recompute results from local predictions

The commands below require the original output layout or compatible regenerated files. They do not download missing data. Set `DDI_ROOT` to a directory containing `data_processed/` and `outputs/`. It defaults to this repository for the two scripts below.

```sh
python scripts/generalisation.py
python scripts/check_retrieval.py
```

The first reads the three manifests under `outputs/eval_prompts/`, model predictions in both orders, reranking runs and the multi-head baseline audit files under `outputs/audit/`. It uses 10,000 paired bootstrap draws within families. The second compares retrieved examples with their removal, then counts direction and subtype counterexamples using saved multi-pass results. The filenames are specified in the scripts. For a separate teacher-selection check, run:

```sh
python scripts/teacher_loto_sensitivity.py --teacher_dir outputs/teacher
```

This requires the three reranked candidate files matching `critic_phase4_train_targeted_*.reranked.jsonl`. A missing replacement counts as a change. This check does not retrain the student.

## 5. Interpret the measurements

- **Exact accuracy** uses one original-order prediction and requires a match on all three answer fields.
- **Direction agreement** uses pairs with a correct family prediction in both orders. The denominator can differ by model. Align the reversed direction before comparing.
- **Coverage** requires a nonempty set of eligible mechanism steps, each citing at least one input identifier. The legacy metrics library also contains exploratory measures. Use the definitions in the paper for comparisons.
- **Copying bounds** apply to deterministic label-only direction predictors and votes restricted to retrieved subtypes. They do not exclude approaches combining retrieved labels with query features. The 58.7% figure on Both-New uses all one-way pairs and voting over model responses. It is distinct from single-pass agreement.
