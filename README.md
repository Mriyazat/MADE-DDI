# MADE · Mechanism-Aware Distillation with Evidence

**Single-Token Consistency Training for Evidence-Grounded Drug–Drug Interaction Prediction**

[**Explore the interactive walkthrough →**](https://mriyazat.github.io/MADE-DDI/) · [Training](https://mriyazat.github.io/MADE-DDI/#training) · [Results](https://mriyazat.github.io/MADE-DDI/#results) · [Reproduction guide](REPRODUCE.md)

*Drug A slows the breakdown of Drug B.* Swap the records and the label changes from **first → second** to **second → first**. Drug B is still affected. The explanation can use different words.

MADE is a retrieval-augmented 7B language model distilled from teacher-generated explanations. It predicts the interaction family, subtype and direction, and cites facts from the input records. We supervise the full response in both orders and apply a consistency penalty only to the direction field.

## Key findings

| Experiment | What changed |
|---|---|
| [Where to enforce consistency](https://mriyazat.github.io/MADE-DDI/#training) | Direction agreement reached **87.1%** with a direction-only penalty, **82.3%** with family and direction, and **78.8%** with the whole trace. |
| [Controlled errors](https://mriyazat.github.io/MADE-DDI/#preference) | Omitting direction reversals cost **5.0 percentage points** of agreement. Omitting general family swaps cost **0.049** family macro-F1. |
| [Unfamiliar drugs](https://mriyazat.github.io/MADE-DDI/#results) | With both drugs absent from training pairs, MADE scored **38.9%** exact joint accuracy and the multi-head MLP scored **21.7%**. |
| [Limits of label copying](https://mriyazat.github.io/MADE-DDI/#copying) | On Both-New, MADE voted over its own responses and identified the correct direction in both orders for **58.7%** of one-way pairs. A deterministic vote over identical retrieved labels cannot do this. |

The first two experiments use validation data. Direction agreement counts only pairs with the correct family in both orders. [Check agreement against the reference](https://mriyazat.github.io/MADE-DDI/#check) to see why a consistent answer can still be wrong.

## Try it locally

From the repository root, with Python 3.11 or later, run these examples without installing any packages.

```sh
python3 -m src.checks
python3 scripts/verify_results.py
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open [localhost:8000](http://127.0.0.1:8000/). The first command demonstrates how two consistent predictions can both be wrong. The second checks arithmetic from the released counts. The website uses a schematic example and reported measurements. No drug records are sent to a model.

## How the method works

1. **Retrieve evidence.** Compare pathways, proteins, drug classes and molecular fingerprints. Exclude both query drugs from the retrieved pairs. The same retrieved labels accompany both input orders.
2. **Select training explanations.** Three teachers propose candidates. Select a complete explanation and answer using verification checks and reward scores. Agreement among teachers on each prediction field helps determine the selected trace’s training weight.
3. **Train on both orders.** Supervise both full responses. Apply the consistency penalty at the direction field after exchanging the two one-way labels.
4. **Compare controlled errors.** Keep the explanation fixed while changing one answer field. The [reference objective](src/objectives.py) weights comparisons by the clipped difference in trace rewards.
5. **Check each claim separately.** A citation can resolve to a real record even if the explanation misinterprets it. A consistent answer can disagree with the reference.

## Single-pass results

Exact joint accuracy requires the correct family, subtype and direction in the original order. Each column uses a family-stratified sample of 5,000 pairs. The multi-head MLP is a neural network using molecular fingerprints and pair features.

| System | Both-Seen | Any-New | Both-New |
|---|---:|---:|---:|
| Multi-head MLP | **67.3%** | 37.9% | 21.7% |
| MADE | 41.2% | **40.8%** | **38.9%** |

On Both-New, the difference was **17.2 percentage points** (paired 95% bootstrap interval 15.6–18.8). The systems differ in inputs and architecture. This comparison alone cannot isolate the effect of explanation supervision.

All splits exclude exact training pairs in both orders. Both-Seen randomly holds out pairs within families. All but 14 of its 145,401 test pairs contain two familiar drugs. Any-New requires at least one drug from the test group. Both-New requires two. They share training pairs, and the full Both-New test set is a subset of Any-New before sampling. See the [aggregate counts and intervals](docs/results.json).

## Code map

| Path | Purpose |
|---|---|
| [src/checks.py](src/checks.py) | Small, standalone order and coverage checks |
| [src/objectives.py](src/objectives.py) | Differentiable PyTorch reference for the paper equations |
| [src/data](src/data) | Record parsing, taxonomy, splits, training pairs and evaluation prompts |
| [src/teacher](src/teacher) | Evidence retrieval, candidate generation, step verification and controlled edits |
| [src/training](src/training) | Experimental training runners, including alternative penalty and weighting choices |
| [src/inference](src/inference) | Single-pass generation, reranking, voting and trace checks |
| [src/evaluation](src/evaluation) and [src/metrics](src/metrics) | Structural baselines and evaluation tools |
| [scripts](scripts) | Audits, bootstrap comparisons and tests of label copying |
| [tests](tests) | Synthetic tests, including end-to-end scoring and loss gradients |

## Release scope

This is a research code release. The [reproduction guide](REPRODUCE.md) distinguishes paper equations, experimental runners and checks requiring local model outputs. The repository includes aggregate measurements, synthetic examples and scripts to [build the taxonomy](src/data/build_taxonomy.py) and [construct splits](src/data/build_splits.py). The benchmark covers 1,453,987 DrugBank pairs across seven families and 147 subtypes. Licensed records, generated training traces, full split manifests, the retrieval index and trained weights are outside this repository. The MIT license applies to the code. Obtain data and models under their respective terms.

The benchmark measures agreement with DrugBank-derived references. Clinical experts checked sampled reference labels for fidelity to their descriptions. Generated explanations require independent clinical assessment. This project is for research use.
