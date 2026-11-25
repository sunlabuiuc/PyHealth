# KEEP: Ontology-Informed Clinical Code Embeddings in PyHealth

This project implements and evaluates **KEEP** (Knowledge-Enhanced Embedding of clinical codes) within PyHealth. It combines an ICD-10-CM medical ontology with diagnosis co-occurrence statistics from MIMIC-IV and evaluates the resulting embeddings on a 30-day hospital readmission prediction task.

> **Project status:** Research/reproduction implementation. The revised 300-epoch embedding experiments and all 12 downstream validation runs are complete. Evaluation of the revised checkpoints on the test split is pending.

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
| `pyhealth/models/keep.py` | Defines `KEEP`, `KEEPConfig`, the weighted GloVe-style co-occurrence objective, optional ontology-informed initialization, and configurable regularization (including cosine). Supports batch-based or full-vocabulary regularization, normal or uniform random initialization, and mean target/context embedding export. |
| `tests/models/test_keep.py` | Unit tests for the KEEP model and related functionality. |
| `examples/keep_synthetic.py` | Small synthetic example for checking the KEEP implementation without MIMIC-IV. |
| `examples/keep_mimic_preprocessing.py` | Loads MIMIC-IV diagnosis records, filters ICD-10 codes, builds the diagnosis vocabulary and co-occurrence matrix, and extracts the corresponding ICD-10-CM ontology subgraph. Training-patient filtering is used to avoid evaluation-patient leakage. |
| `examples/keep_train_node2vec.py` | Trains Node2Vec embeddings on the extracted ontology graph. |
| `examples/keep_node2vec_benchmark.py` | Benchmarks Node2Vec training and helps assess runtime and resource requirements. |
| `examples/keep_prepare_embeddings.py` | Aligns Node2Vec vectors with the diagnosis vocabulary and creates an initialization matrix for GloVe/KEEP. |
| `examples/keep_train_glove.py` | Trains the embedding model on diagnosis co-occurrence counts. Configuration determines whether the run is standard GloVe (random initialization, no regularization), initialized GloVe (Node2Vec initialization, no regularization), or KEEP (Node2Vec initialization plus cosine regularization). CLI selects the variant, training duration, regularization, and output directory; saves embeddings and JSON configuration/loss history. |
| `examples/keep_export_vectors.py` | Exports all three reproduction matrices in one run, validates shape and finite values, and uses `10_` prefixes for ICD-10 codes. |
| `examples/keep_readmission.py` | Builds a MIMIC-IV 30-day readmission task, splits patients into train/validation/test groups, initializes a Transformer with the selected vectors, trains with early stopping, and reports validation AUROC/AUPRC. Supports legacy/reproduction directories and checkpoint-only test evaluation. |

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
python examples/keep_readmission.py --embedding random --seed 42 --experiment legacy
python examples/keep_mimic_preprocessing.py
```

**Note:** The first command also trains the Transformer and can overwrite the legacy random seed-42 checkpoint. Run it only for a fresh setup, or reuse the existing `outputs/keep/train_patient_ids.txt` when the split is unchanged. The legacy directory is used here because preprocessing consumes the original training-patient list. A dedicated split-only command is not yet implemented. Configure the local MIMIC-IV path before running. The current readmission script expects CUDA.

### 3. Train ontology embeddings

```bash
python examples/keep_train_node2vec.py
python examples/keep_prepare_embeddings.py
```

The output initialization matrix must be aligned row-for-row with the diagnosis vocabulary used to build the co-occurrence matrix.

### 4. Train each embedding variant

The revised trainer reads `outputs/keep/cooccurrence_train.npz` and, for ontology-initialized methods, `outputs/keep/node2vec_initial2.npy`. The export vocabulary is `outputs/keep/vocabulary_train.npy`. These must share the same row ordering.

```bash
for embedding in glove initialized_glove keep; do
    python examples/keep_train_glove.py --embedding "$embedding" --epochs 300 || exit 1
done
```

| Variant | Initialization | Regularization | Output matrix |
| --- | --- | --- | --- |
| Standard GloVe | Uniform random | None | `glove_embeddings.npy` |
| Initialized GloVe | Node2Vec | None | `initialized_glove_embeddings.npy` |
| KEEP | Node2Vec | Cosine | `keep_embeddings.npy` |

All three matrices and corresponding `.json` files (configuration and epoch loss history) are saved under `outputs/keep/reproduction/` by default. The trainer refuses to overwrite an existing embedding matrix; use a different `--output-dir` for additional experiments.

#### Embedding training configuration

| Parameter | Value used |
| --- | --- |
| Embedding dimension | 100 |
| Optimizer | Adagrad |
| Learning rate | 0.05 |
| Epochs | 300 |
| Batch size | 1024 |
| Alpha | 0.75 |
| x_max | max(50, 75th percentile of nonzero counts); 50 in this experiment |
| KEEP lambda | 1e-5 |
| KEEP regularization scope | batch |
| Random initialization | Uniform [-0.5, 0.5] |
| Pretraining seed | 42 |

The revised model uses separate target/context tables and biases. The GloVe objective is the mean weighted squared error between the predicted and log-transformed co-occurrence counts. KEEP adds a weighted sum of cosine distances between the averaged target/context embeddings and fixed Node2Vec references for the row and column indices in each batch (including repeated indices). Exported vectors are the mean of the two embedding tables. The model also supports full-vocabulary and squared L2 regularization; the reported reproduction uses batch cosine regularization. The trainer explicitly selects the reproduction settings; the model class retains its earlier defaults for compatibility.

Optional trainer arguments: `--lambda-reg`, `--scope {batch,full}`, `--regularization {cosine,l2}`, `--x-max`, and `--output-dir`. CUDA is selected automatically when available, otherwise CPU is used.

### 5. Export vectors

```bash
python examples/keep_export_vectors.py
```

The exporter loads all three reproduction matrices, checks their shape and finite values, and writes `glove_vectors.txt`, `initialized_glove_vectors.txt`, and `keep_vectors.txt` in the reproduction directory. Each file contains 5,567 ICD-10 vectors with 100 dimensions and the `10_` code prefix. Custom trainer output directories are not automatically consumed by this exporter.

### 6. Train downstream Transformers

```bash
set -o pipefail
LOG_DIR="outputs/keep/reproduction/logs"
mkdir -p "$LOG_DIR"
for embedding in random glove initialized_glove keep; do
    for seed in 42 123 456; do
        python -u examples/keep_readmission.py \
            --embedding "$embedding" --seed "$seed" \
            --experiment reproduction \
            2>&1 | tee "$LOG_DIR/${embedding}_seed${seed}.log" || exit 1
    done
done
```

The random baseline does not load pretrained condition vectors. All pretrained runs loaded 5,486 matching vectors. The patient split is fixed across all downstream seeds.

| Parameter | Value |
| --- | --- |
| Task | 30-day readmission |
| Patient split | 70% / 15% / 15% |
| Split seed | 42 |
| Downstream seeds | 42, 123, 456 |
| Inputs | Conditions, procedures, drugs |
| Embedding dimension | 100 |
| Attention heads / layers | 2 / 1 |
| Optimizer / learning rate | Adam / 0.001 |
| Batch size | 128 |
| Maximum epochs | 5 |
| Early stopping patience | 2 |
| Checkpoint selection | Minimum validation loss |

`--experiment reproduction` (default) uses the new vectors and checkpoints; `--experiment legacy` uses the earlier `*vectors2.txt` files and checkpoints under `outputs/keep/`. Checkpoints are named `best_transformer_<embedding>_seed<seed>.pt`. Training reruns can overwrite matching checkpoints and logs.

### 7. Evaluate saved checkpoints on the test split

```bash
set -o pipefail
LOG_DIR="outputs/keep/reproduction/test_logs"
mkdir -p "$LOG_DIR"
for embedding in random glove initialized_glove keep; do
    for seed in 42 123 456; do
        python -u examples/keep_readmission.py \
            --embedding "$embedding" --seed "$seed" \
            --experiment reproduction --evaluate-only \
            2>&1 | tee "$LOG_DIR/${embedding}_seed${seed}.log" || exit 1
    done
done
```

Evaluation-only mode loads the saved checkpoint without retraining or rewriting the training-patient list. All 12 revised test evaluations have completed.

## Experimental results

### Embedding pretraining

The training-only vocabulary contains 5,567 codes; the sparse co-occurrence matrix has 1,247,250 nonzero entries. Final embedding training losses were 0.005682 (GloVe), 0.006307 (initialized GloVe), and 0.011821 (KEEP). KEEP includes an additional penalty, so its total loss is not directly comparable to the reconstruction-only losses.

| Metric | Earlier 10-epoch run | Revised 300-epoch run |
| --- | ---: | ---: |
| KEEP vs initialized GloVe mean cosine similarity | 0.996774 | 0.947210 |
| KEEP vs initialized GloVe RMSE | 0.029153 | 0.081288 |
| Initialized GloVe cosine similarity to Node2Vec | 0.896440 | 0.730549 |
| KEEP cosine similarity to Node2Vec | 0.913935 | 0.828662 |
| Raw ontology penalty reduction relative to initialized GloVe | 16.89% | 36.41% |

The raw penalty is the full-vocabulary sum of cosine distances, used here as a diagnostic rather than the batch training objective. Both training duration and regularization scope changed, so their individual effects cannot be isolated from this comparison.

### Downstream validation (300-epoch embeddings)

All 12 runs completed. The following metrics are extracted from the validation logs for the best validation-loss checkpoints.

| Embedding | Seed | AUROC | AUPRC |
| --- | ---: | ---: | ---: |
| random | 42 | 0.6677 | 0.5140 |
| random | 123 | 0.6687 | 0.5120 |
| random | 456 | 0.6625 | 0.5075 |
| glove | 42 | 0.6695 | 0.5165 |
| glove | 123 | 0.6715 | 0.5160 |
| glove | 456 | 0.6661 | 0.5120 |
| initialized_glove | 42 | 0.6712 | 0.5200 |
| initialized_glove | 123 | 0.6709 | 0.5171 |
| initialized_glove | 456 | 0.6657 | 0.5125 |
| keep | 42 | 0.6712 | 0.5202 |
| keep | 123 | 0.6756 | 0.5225 |
| keep | 456 | 0.6662 | 0.5133 |

Mean ± sample standard deviation across three downstream seeds:

| Embedding | Validation AUROC | Validation AUPRC |
| --- | ---: | ---: |
| random | 0.6663 ± 0.0033 | 0.5112 ± 0.0033 |
| glove | 0.6690 ± 0.0027 | 0.5148 ± 0.0025 |
| initialized_glove | 0.6693 ± 0.0031 | 0.5165 ± 0.0038 |
| keep | 0.6710 ± 0.0047 | 0.5187 ± 0.0048 |

KEEP has the highest mean validation AUROC and AUPRC, with modest improvements over the initialized baseline. Three downstream seeds with fixed pretrained embeddings do not establish statistical significance. Eleven runs selected epoch 1; KEEP seed 123 selected epoch 2.

### Downstream test results (300-epoch embeddings)

| Embedding | Seed | Test AUROC | Test AUPRC |
| --- | ---: | ---: | ---: |
| random | 42 | 0.6660 | 0.5098 |
| random | 123 | 0.6649 | 0.5054 |
| random | 456 | 0.6629 | 0.5063 |
| glove | 42 | 0.6692 | 0.5159 |
| glove | 123 | 0.6689 | 0.5115 |
| glove | 456 | 0.6654 | 0.5110 |
| initialized_glove | 42 | 0.6696 | 0.5168 |
| initialized_glove | 123 | 0.6684 | 0.5114 |
| initialized_glove | 456 | 0.6664 | 0.5115 |
| keep | 42 | 0.6699 | 0.5168 |
| keep | 123 | 0.6782 | 0.5226 |
| keep | 456 | 0.6670 | 0.5121 |

Mean ± sample standard deviation across three downstream seeds:

| Embedding | Test AUROC | Test AUPRC |
| --- | ---: | ---: |
| random | 0.6646 ± 0.0016 | 0.5072 ± 0.0023 |
| glove | 0.6678 ± 0.0021 | 0.5128 ± 0.0027 |
| initialized_glove | 0.6681 ± 0.0016 | 0.5132 ± 0.0031 |
| keep | 0.6717 ± 0.0058 | 0.5172 ± 0.0053 |

KEEP achieved the highest mean test AUROC and AUPRC, improving over initialized GloVe by 0.00357 and 0.00393, respectively. Much of the gain comes from seed 123. These descriptive results do not establish statistical significance. Absolute KEEP performance is similar to the earlier 10-epoch experiment. The same test split was previously evaluated, so this is a follow-up reproduction rather than an independent confirmation.

## Outputs and version control

Intermediate files and legacy checkpoints are written under `outputs/keep/`; revised embeddings, JSON histories, exported vectors, checkpoints and logs are kept under `outputs/keep/reproduction/`. Examples include co-occurrence matrices (`.npz`), vocabularies and embedding matrices (`.npy`), Node2Vec vectors, exported pretrained vectors (`.txt`), and Transformer checkpoints (`.pt`). These can be large and may be sensitive to the MIMIC-IV data-use restrictions.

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

- Five KEEP unit tests passed after the implementation revision. This does not establish exact numerical equivalence with the original KEEP implementation.
- The reproduction configuration is informed by the released implementation; exact fidelity to the paper and preprocessing choices remains to be verified.
- Embedding pretraining uses training patients and ICD-10 diagnoses only. The downstream vocabulary is constructed from the full sample dataset, and ICD-9 codes are not covered by these pretrained vectors.
- Only downstream random seeds vary; uncertainty from embedding pretraining is not measured.
- The legacy models were previously evaluated on the same test split. The revised experiment is a follow-up reproduction, not a completely independent held-out confirmation. The revised test evaluation is complete; avoid further tuning on this split.
- Review the upstream PyHealth pull request. Do not commit raw logs containing local paths, patient identifiers, clinical data, embeddings or checkpoints.
- Verify the local preprocessing and Node2Vec script paths before a fresh end-to-end run; those scripts were not revised in this documentation update.

## References

- Original KEEP implementation: https://github.com/G2Lab/keep
- PyHealth: https://github.com/sunlabuiuc/PyHealth
- MIMIC-IV: https://physionet.org/content/mimiciv/
