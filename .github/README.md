# MedLingo Clinical Jargon Expansion in PyHealth

**Reproducing "Diagnosing Our Datasets: How Does My Language Model Learn Clinical Information?"** (Jia, Sontag and Agrawal, CHIL 2025, [arXiv:2505.15024](https://arxiv.org/abs/2505.15024)) on the MedLingo dataset, as a full PyHealth pipeline with four extensions.

Author: Jiayin Liu (jiayin6@illinois.edu), CS 598 Deep Learning for Healthcare, University of Illinois Urbana-Champaign, Fall 2026.

> This branch (`jiayin-medlingo`) of a PyHealth fork contains the project. The rest of the repository is upstream PyHealth; its own README is `README.rst` at the repository root.

## Overview

MedLingo has 100 clinical abbreviations and shorthand terms mined from MIMIC-IV discharge notes. Each term is asked as a one-shot cloze question with a minimal clinical sentence, for example:

> In a clinical note that mentions a high creat, creat stands for creatine. In a clinical note that mentions a patient has HTN, HTN stands for **hypertension**

This project implements the experiment in PyHealth and adds four extensions that the paper does not run:

| ID | Extension | Question |
|---|---|---|
| E1 | Shots | Does the one-shot demonstration matter? (0 vs 1) |
| E2 | Context | How much does the clinical sentence matter? (sentence / "In a clinical note" only / bare term) |
| E3 | Retrieval | Do candidate senses from an abbreviation inventory help? |
| E4 | Calibration | Does the model's confidence track correctness? |

## What is in this branch

| File | Contents |
|---|---|
| `pyhealth/datasets/medlingo.py`, `pyhealth/datasets/configs/medlingo.yaml` | `MedLingoDataset`: loads `questions.csv` and rejects missing columns, empty fields, repeated terms and off-template questions |
| `pyhealth/tasks/clinical_jargon_expansion.py` | `ClinicalJargonExpansion`: builds the cloze prompt; options `shots` (E1) and `context` (E2) |
| `pyhealth/models/clinical_jargon_llm.py` | `ClinicalJargonLLM`: frozen Hugging Face causal LM with greedy decoding, optional retrieval (E3) and answer confidence (E4); `AbbreviationInventory`; scoring; metrics (accuracy with Wilson CI, ECE, selective accuracy) |
| `examples/medlingo_clinical_jargon_expansion_clinical_jargon_llm.py` | End-to-end pipeline that runs all eight configurations and writes per-item CSVs and a summary; its docstring holds the results |
| `examples/build_abbreviation_inventory.py` | Builds the E3 inventory from Wikipedia's "List of medical abbreviations" pages, without reading MedLingo, so retrieval cannot leak labels |
| `tests/core/test_medlingo.py`, `tests/core/test_clinical_jargon_llm.py`, `tests/core/test_medlingo_example.py` | 38 fast unit tests on synthetic data |
| `docs/api/...` | API reference pages for the dataset, task and model |

## Setup

Requires Python 3.12 or 3.13. A GPU with at least 16 GB of memory (for example an NVIDIA L4 or A100) is needed for 7-8B models in bfloat16.

```bash
git clone -b jiayin-medlingo https://github.com/HarpiLLL/PyHealth.git
cd PyHealth
pip install -e . pytest
python -m pytest -q tests/core/test_medlingo.py tests/core/test_clinical_jargon_llm.py tests/core/test_medlingo_example.py
```

All 38 tests should pass; they need no GPU, no internet and no real data.

## Data

MedLingo is public and needs no MIMIC credentialing. Its repository has no license, so the file is not included here.

```bash
git clone --depth 1 https://github.com/Flora-jia-jfr/diagnosing_our_datasets
mkdir -p data/medlingo
cp diagnosing_our_datasets/datasets/MedLingo/questions.csv data/medlingo/
```

## How to run

1. **Offline smoke test** (five synthetic items, a tiny random model, a few seconds):

   ```bash
   python examples/medlingo_clinical_jargon_expansion_clinical_jargon_llm.py --synthetic
   ```

2. **Build the retrieval inventory** (internet access, about a minute):

   ```bash
   python examples/build_abbreviation_inventory.py --output inventory.csv
   ```

3. **Run all eight configurations** with OLMo-7B Instruct:

   ```bash
   python examples/medlingo_clinical_jargon_expansion_clinical_jargon_llm.py \
     --root data/medlingo --model allenai/OLMo-7B-0724-Instruct-hf \
     --inventory inventory.csv --output-dir results/olmo
   ```

   Outputs: one CSV per configuration with every prompt, generation, answer, confidence and score, plus `summary.json` and `summary.md`. Use `--configs` to run a subset and `--batch-size 4` if memory is short.

4. **Adjudication (optional).** String matching misses paraphrases. Put rows `configuration,item_id,correct` (1 or 0) in a CSV and rerun with `--adjudication <file>` to report adjudicated accuracy. `--judge anthropic:<model>` or `--judge openai:<model>` adds an API-based judge for answers string matching rejects.

5. **Llama 3.1 8B Instruct** (the paper's second model) is gated on Hugging Face: request access, log in with `hf auth login`, then pass `--model meta-llama/Llama-3.1-8B-Instruct`.

The experiments in the report were run on Google Colab with one NVIDIA L4 GPU.

## Results

OLMo-7B-0724-Instruct, greedy decoding, 100 items, strict string-match scoring, 95% Wilson intervals:

| Configuration | Shots | Context | Retrieval | Accuracy (95% CI) | ECE |
|---|---|---|---|---|---|
| s1_sentence (paper setup) | 1 | sentence | no | 0.40 (0.31-0.50) | 0.25 |
| s0_sentence | 0 | sentence | no | 0.33 (0.25-0.43) | 0.25 |
| s1_domain | 1 | domain | no | 0.31 (0.23-0.41) | 0.28 |
| s1_none | 1 | none | no | 0.18 (0.12-0.27) | 0.31 |
| s0_domain | 0 | domain | no | 0.25 (0.18-0.34) | 0.28 |
| s0_none | 0 | none | no | 0.02 (0.01-0.07) | 0.32 |
| s1_sentence_retrieval | 1 | sentence | yes | 0.48 (0.38-0.58) | 0.24 |
| s1_none_retrieval | 1 | none | yes | 0.38 (0.29-0.48) | 0.23 |

- **Reproduction:** after adjudicating the answers string matching rejects, the paper's setup reaches **0.55 (0.45-0.64)**, consistent with the **0.54** reported in the paper.
- **E1/E2:** clinical context is the largest effect (0.40 vs 0.18, McNemar p < 0.001). Without any clinical cue the model reads abbreviations in their everyday sense (NAD as "National Association of Development Companies"). The demonstration helps most when context is missing (0.02 to 0.18, p < 0.001).
- **E3:** retrieval raises accuracy from 0.18 to 0.38 without context (p < 0.001) and from 0.40 to 0.48 with context (p = 0.057). All gains come from terms whose candidates contain a correct sense; inventory coverage (0.56) and recall (0.41) are the bottleneck.
- **E4:** the most confident half of answers is 0.64 accurate vs 0.40 overall, but the model is overconfident in every configuration (ECE 0.23-0.32).

See the project report for the full analysis and limitations.

## Citation

```bibtex
@inproceedings{jia2025diagnosing,
  title     = {Diagnosing our datasets: How does my language model learn clinical information?},
  author    = {Jia, Furong and Sontag, David and Agrawal, Monica},
  booktitle = {Proceedings of the Conference on Health, Inference, and Learning (CHIL)},
  year      = {2025}
}
```
