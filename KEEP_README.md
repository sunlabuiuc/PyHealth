# KEEP: Ontology-Informed Clinical Code Embeddings in PyHealth

This project implements and evaluates **KEEP** (Knowledge-Enhanced Embedding of clinical codes) within PyHealth. It combines an ICD-10-CM medical ontology with diagnosis co-occurrence statistics from MIMIC-IV and evaluates the resulting embeddings on a 30-day hospital readmission prediction task.

> **Project status:** Research/reproduction implementation. The scripts and their roles below describe the current project workflow; command-line arguments and exact paths should be checked against the local script versions before publishing.

## Overview

The pipeline is:

1. Construct a diagnosis vocabulary and co-occurrence matrix from MIMIC-IV training patients.
2. Extract the relevant ICD-10-CM ontology subgraph.
3. Train Node2Vec on the ontology graph.
4. Align Node2Vec vectors with the diagnosis vocabulary.
5. Train standard GloVe, Node2Vec-initialized GloVe, and KEEP embeddings.
6. Export embeddings in a format compatible with PyHealth.
7. Evaluate embeddings using a Transformer for 30-day readmission prediction.

## Implementation and scripts

| File | Purpose |
| --- | --- |
| `pyhealth/models/keep.py` | Defines `KEEP`, `KEEPConfig`, the weighted GloVe-style co-occurrence objective, optional ontology-informed initialization, and configurable regularization (including cosine). Provides embedding export. |
| `tests/models/test_keep.py` | Unit tests for the KEEP model and related functionality. |
| `examples/keep_synthetic.py` | Small synthetic example for checking the KEEP implementation without MIMIC-IV. |
| `examples/keep_mimic_preprocessing.py` | Loads MIMIC-IV diagnosis records, filters ICD-10 codes, builds the diagnosis vocabulary and co-occurrence matrix, and extracts the corresponding ICD-10-CM ontology subgraph. Training-patient filtering is used to avoid evaluation-patient leakage. |
| `examples/keep_train_node2vec.py` | Trains Node2Vec embeddings on the extracted ontology graph. |
| `examples/keep_node2vec_benchmark.py` | Benchmarks Node2Vec training and helps assess runtime and resource requirements. |
| `examples/keep_prepare_embeddings.py` | Aligns Node2Vec vectors with the diagnosis vocabulary and creates an initialization matrix for GloVe/KEEP. |
| `examples/keep_train_glove.py` | Trains the embedding model on diagnosis co-occurrence counts. Configuration determines whether the run is standard GloVe (random initialization, no regularization), initialized GloVe (Node2Vec initialization, no regularization), or KEEP (Node2Vec initialization plus cosine regularization). Save each variant under a distinct filename. |
| `examples/keep_export_vectors.py` | Exports learned vectors in PyHealth's pretrained-embedding text format, using `10_` prefixes for ICD-10 codes. |
| `examples/keep_readmission.py` | Builds a MIMIC-IV 30-day readmission task, splits patients into train/validation/test groups, initializes a Transformer with the selected vectors, trains with early stopping, and reports validation AUROC/AUPRC. |

## Data requirements

- Access to **MIMIC-IV v3.1** (PhysioNet credentialing and data-use requirements apply).
- MIMIC-IV hospital tables, including `diagnoses_icd`, `procedures_icd`, `prescriptions`, `patients`, and `admissions`, as expected by the installed PyHealth dataset loader.
- ICD-10-CM ontology available through PyHealth's `InnerMap` interface.

**Do not commit MIMIC-IV source data, patient identifiers, or patient-level derived records to GitHub.** Check the relevant data-use terms before sharing any derived artifacts.

## Reproduction workflow

Run commands from the root of the PyHealth repository, using the same Python environment as the installed PyHealth package.

### 1. Verify the implementation

```bash
python -m pytest tests/models/test_keep.py
python examples/keep_synthetic.py
```

### 2. Create the patient split and preprocessing inputs

The readmission script constructs the patient-level split. In the current workflow, training patient IDs are saved and used to restrict the embedding preprocessing to training patients. Verify that the split is fixed before generating the co-occurrence data.

```bash
python examples/keep_readmission.py
python examples/keep_mimic_preprocessing.py
```

**Note:** The first command also trains/evaluates the Transformer in the current implementation. For a cleaner reproducibility workflow, consider separating split generation from model training.

### 3. Train ontology embeddings

```bash
python examples/keep_train_node2vec.py
python examples/keep_prepare_embeddings.py
```

The output initialization matrix must be aligned row-for-row with the diagnosis vocabulary used to build the co-occurrence matrix.

### 4. Train each embedding variant

```bash
python examples/keep_train_glove.py
```

The current script is configured manually for each experiment:

| Variant | Initial embeddings | Regularization | Example output |
| --- | --- | --- | --- |
| Standard GloVe | `None` | `none` | `glove_embeddings2.npy` |
| Initialized GloVe | `node2vec_initial2.npy` | `none` | `initialized_glove_embeddings2.npy` |
| KEEP | `node2vec_initial2.npy` | `cosine` | `keep_embeddings2.npy` |

Use **separate output filenames**; do not copy one trained embedding matrix to multiple baselines.

### 5. Export vectors and evaluate readmission

```bash
python examples/keep_export_vectors.py
python examples/keep_readmission.py
```

Configure the export script to select the appropriate embedding matrix, and configure the readmission script to use the corresponding vector text file and a unique checkpoint path. For the random-initialization baseline, do not load pretrained condition embeddings.

The downstream evaluation uses a patient-level **70% / 15% / 15%** train/validation/test split, a **30-day** readmission window, and a Transformer with **100-dimensional** embeddings. Select models using validation results; reserve the test split for final evaluation.

## Preliminary validation results

Results below are from the controlled **seed 42** runs. They are preliminary single-seed validation metrics, **not test-set results**.

| Embedding | Validation AUROC | Validation AUPRC |
| --- | ---: | ---: |
| Standard GloVe | 0.6710 | 0.5180 |
| Node2Vec-initialized GloVe | 0.6708 | 0.5197 |
| KEEP (cosine regularization) | 0.6708 | 0.5196 |

The random-initialization baseline for seed 42 and repeated-seed experiments are still pending. Differences between methods are small and should not be interpreted as statistically significant without additional runs.

## Outputs and version control

Intermediate files and checkpoints are currently written under `outputs/keep/`. Examples include co-occurrence matrices (`.npz`), vocabularies and embedding matrices (`.npy`), Node2Vec vectors, exported pretrained vectors (`.txt`), and Transformer checkpoints (`.pt`). These can be large and may be sensitive to the MIMIC-IV data-use restrictions.

A conservative `.gitignore` addition is:

```gitignore
# KEEP data and experiment artifacts
outputs/keep/
**/train_patient_ids.txt

# Python local artifacts
__pycache__/
.pytest_cache/
.venv/
```

Review the repository's existing `.gitignore` and use `git status` before staging files.

## Limitations and next steps

- Validate fidelity to the original KEEP paper's preprocessing, Node2Vec configuration, training duration, and regularization hyperparameters.
- Repeat the downstream evaluation with multiple fixed seeds.
- Compare against a seeded random-initialization baseline.
- Evaluate the final selected configuration once on the held-out test set.
- Improve command-line configuration, experiment logging, and documentation before opening the upstream PyHealth pull request.

## References

- Original KEEP implementation: https://github.com/G2Lab/keep
- PyHealth: https://github.com/sunlabuiuc/PyHealth
- MIMIC-IV: https://physionet.org/content/mimiciv/
