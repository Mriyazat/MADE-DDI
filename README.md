# MADE · Mechanism-Aware Distillation with Evidence

**Single-Token Consistency Training for Evidence-Grounded Drug–Drug Interaction Prediction**

[**Explore the interactive walkthrough →**](https://www.made-ddi.com/) · [How it works](#how-it-works) · [Try it locally](#try-it-locally) · [Reproduction guide](REPRODUCE.md)

*Drug A slows the breakdown of Drug B.* Swap the records and the label changes from **first → second** to **second → first**. Drug B is still affected. The explanation can use different words.

MADE is a retrieval-augmented 7B language model distilled from teacher-generated explanations. It predicts the interaction family, subtype and direction, and cites facts from the input records.

## Key idea

For one-way effects, the direction label must flip when the drug records swap, while the explanation can vary in wording. We supervise both full responses and apply the consistency penalty only to the **direction token**. Because a model can consistently identify the wrong drug, we also train it to prefer the correct answer using pairs that differ in **one answer field** and share the same explanation.

## How it works

### 1 · Evidence for each drug

![DrugBank evidence for one drug, showing its properties, drug class, proteins and pathways](figures/fig_drugbank.png)

**Figure 1.** The red dot marks the query drug. Crosses mark proteins it blocks, and rings mark proteins that carry or metabolise it. Larger circles connect to more drugs.

### 2 · From records to prompts

![Lines connect drug record fields to the corresponding words in a sample prompt](figures/fig_data_to_text.png)

**Figure 2.** Coloured text comes from the drug record. Grey text is the shared template. MADE also retrieves up to five similar pairs, excluding both query drugs. Swapping the records leaves those examples unchanged.

### 3 · Training MADE

![Three teachers propose explanations, then MADE learns from both drug orders and controlled edits to the answer](figures/fig_method.png)

**Figure 3.** Three teachers propose explanations. Verification checks and reward scores select a complete explanation and answer. Teacher agreement helps determine its training weight.

We align the two one-way direction labels before comparing predictions across orders. For preference training, we change one answer field while keeping the explanation fixed. The [reference objective](src/objectives.py) weights comparisons by the difference in reward scores.

## Try it locally

From the repository root, with Python 3.11 or later, run these examples without installing any packages.

```sh
python3 -m src.checks
python3 -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Open [localhost:8000](http://127.0.0.1:8000/). The first command demonstrates how two consistent predictions can both be wrong. The second serves the walkthrough locally. The examples run in your browser without sending drug records to a model.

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
