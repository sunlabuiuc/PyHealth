KEEP: Ontology-Informed Clinical Code Embeddings in PyHealth
============================================================

This project implements and evaluates **KEEP** (Knowledge-Enhanced Embedding of clinical codes) within PyHealth. It combines an ICD-10-CM medical ontology with diagnosis co-occurrence statistics from MIMIC-IV and evaluates the resulting embeddings on a 30-day hospital readmission prediction task.

   **Project status:** Research/reproduction implementation. Full-data reproduction and data-sparsity ablation are complete: 36 downstream training runs and 36 test evaluations. Seven KEEP unit tests pass.

Public API
----------

KEEP is an unsupervised embedding pretrainer that inherits from ``torch.nn.Module``, rather than a dataset-based ``BaseModel``. It accepts sparse co-occurrence triplets and exports code embeddings for downstream models.

.. code:: python

   from pyhealth.models import KEEP, KEEPConfig, fit_keep

The seven local unit tests cover 103 of 113 executable statements (91%); CI coverage must be confirmed after relocating the tests.

Overview
--------

The pipeline is:

1. Construct a diagnosis vocabulary and co-occurrence matrix from MIMIC-IV training patients.
2. Extract the relevant ICD-10-CM ontology subgraph.
3. Train Node2Vec on the ontology graph.
4. Align Node2Vec vectors with the diagnosis vocabulary.
5. Train standard GloVe, Node2Vec-initialized GloVe, and KEEP embeddings.
6. Export embeddings in a format compatible with PyHealth.
7. Evaluate embeddings using a Transformer for 30-day readmission prediction.

Implementation and scripts
--------------------------

+---------------------------------------------+--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| File                                        | Purpose                                                                                                                                                                                                                                                                                                                                                                                                                                    |
+=============================================+============================================================================================================================================================================================================================================================================================================================================================================================================================================+
| ``pyhealth/models/keep.py``                 | Defines ``KEEP``, ``KEEPConfig``, the weighted GloVe-style co-occurrence objective, optional ontology-informed initialization, and configurable regularization (including cosine). Supports batch-based or full-vocabulary regularization, normal or uniform random initialization, and mean target/context embedding export.                                                                                                              |
+---------------------------------------------+--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``tests/core/test_keep.py``                 | Unit tests for the KEEP model and related functionality.                                                                                                                                                                                                                                                                                                                                                                                   |
+---------------------------------------------+--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``examples/keep_synthetic.py``              | Small synthetic example for checking the KEEP implementation without MIMIC-IV.                                                                                                                                                                                                                                                                                                                                                             |
+---------------------------------------------+--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``examples/keep_mimic_preprocessing.py``    | Loads MIMIC-IV diagnosis records, filters ICD-10 codes, builds the diagnosis vocabulary and co-occurrence matrix, and extracts the corresponding ICD-10-CM ontology subgraph. Training-patient filtering is used to avoid evaluation-patient leakage.                                                                                                                                                                                      |
+---------------------------------------------+--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``examples/keep_train_node2vec.py``         | Trains Node2Vec embeddings on the extracted ontology graph.                                                                                                                                                                                                                                                                                                                                                                                |
+---------------------------------------------+--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``examples/keep_prepare_embeddings.py``     | Aligns Node2Vec vectors with the diagnosis vocabulary and creates an initialization matrix for GloVe/KEEP.                                                                                                                                                                                                                                                                                                                                 |
+---------------------------------------------+--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``examples/keep_train_glove.py``            | Trains the embedding model on diagnosis co-occurrence counts. Configuration determines whether the run is standard GloVe (random initialization, no regularization), initialized GloVe (Node2Vec initialization, no regularization), or KEEP (Node2Vec initialization plus cosine regularization). CLI selects the variant, training duration, regularization, and output directory; saves embeddings and JSON configuration/loss history. |
+---------------------------------------------+--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``examples/keep_export_vectors.py``         | Exports all three reproduction matrices in one run, validates shape and finite values, and uses ``10_`` prefixes for ICD-10 codes.                                                                                                                                                                                                                                                                                                         |
+---------------------------------------------+--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``examples/keep_readmission.py``            | Builds a MIMIC-IV 30-day readmission task, splits patients into train/validation/test groups, initializes a Transformer with the selected vectors, trains with early stopping, and reports validation AUROC/AUPRC. Supports legacy/reproduction directories and checkpoint-only test evaluation.                                                                                                                                           |
+---------------------------------------------+--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``examples/keep_sparsity_preprocessing.py`` | Builds nested patient-level co-occurrence subsets with a fixed vocabulary and verifies the full matrix against the reference.                                                                                                                                                                                                                                                                                                              |
+---------------------------------------------+--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``examples/keep_intrinsic_eval.py``         | Computes ontology-distance and co-occurrence Spearman correlations.                                                                                                                                                                                                                                                                                                                                                                        |
+---------------------------------------------+--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``examples/keep_summarize.py``              | Summarizes validation/test logs by data fraction and method.                                                                                                                                                                                                                                                                                                                                                                               |
+---------------------------------------------+--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+
| ``examples/keep_results/``                  | Sanitized run-level metrics and reproducible plots.                                                                                                                                                                                                                                                                                                                                                                                        |
+---------------------------------------------+--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------+

Data requirements
-----------------

-  Access to **MIMIC-IV v3.1** (PhysioNet credentialing and data-use requirements apply).
-  MIMIC-IV hospital tables, including ``diagnoses_icd``, ``procedures_icd``, ``prescriptions``, ``patients``, and ``admissions``, as expected by the installed PyHealth dataset loader.
-  ICD-10-CM ontology available through PyHealth's ``InnerMap`` interface.

**Do not commit MIMIC-IV source data, patient identifiers, or patient-level derived records to GitHub.** Check the relevant data-use terms before sharing any derived artifacts.

Reproduction workflow
---------------------

Run commands from the root of the PyHealth repository, using the same Python environment as the installed PyHealth package.

.. _1-verify-the-implementation:

1. Verify the implementation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   python -m pytest tests/core/test_keep.py
   python examples/keep_synthetic.py

.. _2-create-the-patient-split-and-preprocessing-inputs:

2. Create the patient split and preprocessing inputs
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The readmission script constructs the patient-level split. In the current workflow, training patient IDs are saved and used to restrict the embedding preprocessing to training patients. Verify that the split is fixed before generating the co-occurrence data.

.. code:: bash

   python examples/keep_readmission.py --embedding random --seed 42 --experiment legacy
   python examples/keep_mimic_preprocessing.py

**Note:** The first command also trains the Transformer and can overwrite the legacy random seed-42 checkpoint. Run it only for a fresh setup, or reuse the existing ``outputs/keep/train_patient_ids.txt`` when the split is unchanged. The legacy directory is used here because preprocessing consumes the original training-patient list. A dedicated split-only command is not yet implemented. Configure the local MIMIC-IV path before running. The merged readmission script selects CUDA, then Apple MPS, then CPU; the reported experiments used CUDA. Non-CUDA execution has not been independently validated here.

.. _3-train-ontology-embeddings:

3. Train ontology embeddings
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   python examples/keep_train_node2vec.py
   python examples/keep_prepare_embeddings.py

The output initialization matrix must be aligned row-for-row with the diagnosis vocabulary used to build the co-occurrence matrix.

.. _4-train-each-embedding-variant:

4. Train each embedding variant
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The revised trainer reads ``outputs/keep/cooccurrence_train.npz`` and, for ontology-initialized methods, ``outputs/keep/node2vec_initial2.npy``. The export vocabulary is ``outputs/keep/vocabulary_train.npy``. These must share the same row ordering.

.. code:: bash

   for embedding in glove initialized_glove keep; do
       python examples/keep_train_glove.py --embedding "$embedding" --epochs 300 || exit 1
   done

+-------------------+----------------+----------------+--------------------------------------+
| Variant           | Initialization | Regularization | Output matrix                        |
+===================+================+================+======================================+
| Standard GloVe    | Uniform random | None           | ``glove_embeddings.npy``             |
+-------------------+----------------+----------------+--------------------------------------+
| Initialized GloVe | Node2Vec       | None           | ``initialized_glove_embeddings.npy`` |
+-------------------+----------------+----------------+--------------------------------------+
| KEEP              | Node2Vec       | Cosine         | ``keep_embeddings.npy``              |
+-------------------+----------------+----------------+--------------------------------------+

All three matrices and corresponding ``.json`` files (configuration and epoch loss history) are saved under ``outputs/keep/reproduction/`` by default. The trainer refuses to overwrite an existing embedding matrix; use a different ``--output-dir`` for additional experiments.

Embedding training configuration
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

+---------------------------+-------------------------------------------------------------------+
| Parameter                 | Value used                                                        |
+===========================+===================================================================+
| Embedding dimension       | 100                                                               |
+---------------------------+-------------------------------------------------------------------+
| Optimizer                 | Adagrad                                                           |
+---------------------------+-------------------------------------------------------------------+
| Learning rate             | 0.05                                                              |
+---------------------------+-------------------------------------------------------------------+
| Epochs                    | 300                                                               |
+---------------------------+-------------------------------------------------------------------+
| Batch size                | 1024                                                              |
+---------------------------+-------------------------------------------------------------------+
| Alpha                     | 0.75                                                              |
+---------------------------+-------------------------------------------------------------------+
| x_max                     | max(50, 75th percentile of nonzero counts); 50 in this experiment |
+---------------------------+-------------------------------------------------------------------+
| KEEP lambda               | 1e-5                                                              |
+---------------------------+-------------------------------------------------------------------+
| KEEP regularization scope | batch                                                             |
+---------------------------+-------------------------------------------------------------------+
| Random initialization     | Uniform [-0.5, 0.5]                                               |
+---------------------------+-------------------------------------------------------------------+
| Pretraining seed          | 42                                                                |
+---------------------------+-------------------------------------------------------------------+

The revised model uses separate target/context tables and biases. The GloVe objective is the mean weighted squared error between the predicted and log-transformed co-occurrence counts. KEEP adds a weighted sum of cosine distances between the averaged target/context embeddings and fixed Node2Vec references for the row and column indices in each batch (including repeated indices). Exported vectors are the mean of the two embedding tables. The model also supports full-vocabulary and squared L2 regularization; the reported reproduction uses batch cosine regularization. The trainer explicitly selects the reproduction settings; the model class retains its earlier defaults for compatibility.

Optional trainer arguments: ``--lambda-reg``, ``--scope {batch,full}``, ``--regularization {cosine,l2}``, ``--x-max``, ``--matrix`` (alias ``--cooc-path``), and ``--output-dir``. CUDA is selected automatically when available, otherwise CPU is used.

.. _5-export-vectors:

5. Export vectors
~~~~~~~~~~~~~~~~~

.. code:: bash

   python examples/keep_export_vectors.py

The exporter loads all three reproduction matrices, checks their shape and finite values, and writes ``glove_vectors.txt``, ``initialized_glove_vectors.txt``, and ``keep_vectors.txt`` in the reproduction directory. Each file contains 5,567 ICD-10 vectors with 100 dimensions and the ``10_`` code prefix. Use ``--output-dir`` (alias ``--dir``) to export from a custom directory and ``--methods glove keep`` to export only those variants.

.. _6-train-downstream-transformers:

6. Train downstream Transformers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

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

The random baseline does not load pretrained condition vectors. All pretrained runs loaded 5,486 matching vectors. The patient split is fixed across all downstream seeds.

========================= =============================
Parameter                 Value
========================= =============================
Task                      30-day readmission
Patient split             70% / 15% / 15%
Split seed                42
Downstream seeds          42, 123, 456
Inputs                    Conditions, procedures, drugs
Embedding dimension       100
Attention heads / layers  2 / 1
Optimizer / learning rate Adam / 0.001
Batch size                128
Maximum epochs            5
Early stopping patience   2
Checkpoint selection      Minimum validation loss
========================= =============================

``--experiment reproduction`` (default) uses the new vectors and checkpoints; ``--experiment legacy`` uses the earlier ``*vectors2.txt`` files and checkpoints under ``outputs/keep/``. Checkpoints are named ``best_transformer_<embedding>_seed<seed>.pt``. Training reruns can overwrite matching checkpoints and logs. Use ``--output-dir`` (alias ``--vector-dir``) to select a custom directory for vectors and checkpoints; custom runs do not rewrite the patient-ID file.

.. _7-evaluate-saved-checkpoints-on-the-test-split:

7. Evaluate saved checkpoints on the test split
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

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

Evaluation-only mode loads the saved checkpoint without retraining or rewriting the training-patient list. All 12 revised test evaluations have completed.

Experimental results
--------------------

Embedding pretraining
~~~~~~~~~~~~~~~~~~~~~

The training-only vocabulary contains 5,567 codes; the sparse co-occurrence matrix has 1,247,250 nonzero entries. Final embedding training losses were 0.005682 (GloVe), 0.006307 (initialized GloVe), and 0.011821 (KEEP). KEEP includes an additional penalty, so its total loss is not directly comparable to the reconstruction-only losses.

+--------------------------------------------------------------+----------------------+-----------------------+
| Metric                                                       | Earlier 10-epoch run | Revised 300-epoch run |
+==============================================================+======================+=======================+
| KEEP vs initialized GloVe mean cosine similarity             | 0.996774             | 0.947210              |
+--------------------------------------------------------------+----------------------+-----------------------+
| KEEP vs initialized GloVe RMSE                               | 0.029153             | 0.081288              |
+--------------------------------------------------------------+----------------------+-----------------------+
| Initialized GloVe cosine similarity to Node2Vec              | 0.896440             | 0.730549              |
+--------------------------------------------------------------+----------------------+-----------------------+
| KEEP cosine similarity to Node2Vec                           | 0.913935             | 0.828662              |
+--------------------------------------------------------------+----------------------+-----------------------+
| Raw ontology penalty reduction relative to initialized GloVe | 16.89%               | 36.41%                |
+--------------------------------------------------------------+----------------------+-----------------------+

The raw penalty is the full-vocabulary sum of cosine distances, used here as a diagnostic rather than the batch training objective. Both training duration and regularization scope changed, so their individual effects cannot be isolated from this comparison.

Downstream validation (300-epoch embeddings)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All 12 runs completed. The following metrics are extracted from the validation logs for the best validation-loss checkpoints.

================= ==== ====== ======
Embedding         Seed AUROC  AUPRC
================= ==== ====== ======
random            42   0.6677 0.5140
random            123  0.6687 0.5120
random            456  0.6625 0.5075
glove             42   0.6695 0.5165
glove             123  0.6715 0.5160
glove             456  0.6661 0.5120
initialized_glove 42   0.6712 0.5200
initialized_glove 123  0.6709 0.5171
initialized_glove 456  0.6657 0.5125
keep              42   0.6712 0.5202
keep              123  0.6756 0.5225
keep              456  0.6662 0.5133
================= ==== ====== ======

Mean ± sample standard deviation across three downstream seeds:

================= ================ ================
Embedding         Validation AUROC Validation AUPRC
================= ================ ================
random            0.6663 ± 0.0033  0.5112 ± 0.0033
glove             0.6690 ± 0.0027  0.5148 ± 0.0025
initialized_glove 0.6693 ± 0.0031  0.5165 ± 0.0038
keep              0.6710 ± 0.0047  0.5187 ± 0.0048
================= ================ ================

KEEP has the highest mean validation AUROC and AUPRC, with modest improvements over the initialized baseline. Three downstream seeds with fixed pretrained embeddings do not establish statistical significance. Eleven runs selected epoch 1; KEEP seed 123 selected epoch 2.

Downstream test results (300-epoch embeddings)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

================= ==== ========== ==========
Embedding         Seed Test AUROC Test AUPRC
================= ==== ========== ==========
random            42   0.6660     0.5098
random            123  0.6649     0.5054
random            456  0.6629     0.5063
glove             42   0.6692     0.5159
glove             123  0.6689     0.5115
glove             456  0.6654     0.5110
initialized_glove 42   0.6696     0.5168
initialized_glove 123  0.6684     0.5114
initialized_glove 456  0.6664     0.5115
keep              42   0.6699     0.5168
keep              123  0.6782     0.5226
keep              456  0.6670     0.5121
================= ==== ========== ==========

Mean ± sample standard deviation across three downstream seeds:

================= =============== ===============
Embedding         Test AUROC      Test AUPRC
================= =============== ===============
random            0.6646 ± 0.0016 0.5072 ± 0.0023
glove             0.6678 ± 0.0021 0.5128 ± 0.0027
initialized_glove 0.6681 ± 0.0016 0.5132 ± 0.0031
keep              0.6717 ± 0.0058 0.5172 ± 0.0053
================= =============== ===============

KEEP achieved the highest mean test AUROC and AUPRC, improving over initialized GloVe by 0.00357 and 0.00393, respectively. Much of the gain comes from seed 123. These descriptive results do not establish statistical significance. Absolute KEEP performance is similar to the earlier 10-epoch experiment. The same test split was previously evaluated, so this is a follow-up reproduction rather than an independent confirmation.

Intrinsic evaluation
--------------------

.. code:: bash

   python examples/keep_intrinsic_eval.py

The script samples 20,000 candidate code pairs per method, skips self-pairs, and reports negative Spearman correlation between ontology shortest-path distance and embedding cosine similarity (connected pairs only), and Spearman correlation between log1p co-occurrence counts and cosine similarity.

================= ==================== =========================
Embedding         Ontology correlation Co-occurrence correlation
================= ==================== =========================
GloVe             -0.075               0.010
Initialized GloVe 0.250                0.122
KEEP              0.521                0.153
================= ==================== =========================

These are exploratory diagnostics from the existing script. Its random generator advances between methods, so the sampled pairs are not identical; the co-occurrence statistic includes zero-count pairs. The results suggest improved ontology alignment, not independent clinical validity.

Data-sparsity ablation
----------------------

We test whether KEEP retains a greater advantage when empirical embedding pretraining data are scarce. A single seeded permutation (42) of all 50,935 training patient IDs defines nested 50%, 25%, 10%, and 5% subsets before diagnosis eligibility filtering. The full vocabulary (5,567 codes), ontology subgraph, Node2Vec initialization, downstream patient split and downstream training cohort are held fixed. The full co-occurrence matrix is reconstructed and checked for exact equality before generating subsets. Only GloVe and KEEP are compared in the reduced-data experiments.

+----------+---------------------------+-----------------------------+-----------------+
| Fraction | Sampled training patients | Active codes (nonzero rows) | Matrix nonzeros |
+==========+===========================+=============================+=================+
| 100%     | 50,935                    | —                           | 1,247,250       |
+----------+---------------------------+-----------------------------+-----------------+
| 50%      | 25,467                    | 4,416                       | 843,014         |
+----------+---------------------------+-----------------------------+-----------------+
| 25%      | 12,733                    | 3,400                       | 524,800         |
+----------+---------------------------+-----------------------------+-----------------+
| 10%      | 5,093                     | 2,341                       | 291,528         |
+----------+---------------------------+-----------------------------+-----------------+
| 5%       | 2,546                     | 1,736                       | 180,808         |
+----------+---------------------------+-----------------------------+-----------------+

Reproduce the ablation
~~~~~~~~~~~~~~~~~~~~~~

Run after the full-data preprocessing and ontology initialization. Existing subset matrices and embedding matrices are protected against overwriting; use a fresh setup for regeneration. The following commands train 24 downstream models and evaluate the saved checkpoints (300 embedding epochs, fixed x_max=50).

.. code:: bash

   set -o pipefail
   python examples/keep_sparsity_preprocessing.py --seed 42 || exit 1
   for fraction in 50pct 25pct 10pct 05pct; do
       DIR="outputs/keep/sparsity/$fraction"
       mkdir -p "$DIR/logs" "$DIR/test_logs"
       for embedding in glove keep; do
           python -u examples/keep_train_glove.py --embedding "$embedding" \
               --epochs 300 --x-max 50 --matrix "$DIR/cooccurrence_train.npz" \
               --output-dir "$DIR" || exit 1
       done
       python examples/keep_export_vectors.py --output-dir "$DIR" --methods glove keep || exit 1
       for embedding in glove keep; do
           for seed in 42 123 456; do
               python -u examples/keep_readmission.py --embedding "$embedding" \
                   --seed "$seed" --output-dir "$DIR" \
                   2>&1 | tee "$DIR/logs/${embedding}_seed${seed}.log" || exit 1
               python -u examples/keep_readmission.py --embedding "$embedding" \
                   --seed "$seed" --output-dir "$DIR" --evaluate-only \
                   2>&1 | tee "$DIR/test_logs/${embedding}_seed${seed}.log" || exit 1
           done
       done
   done
   python examples/keep_summarize.py
   python examples/keep_summarize.py --test

The summary script defaults to the primary ``50pct``/``05pct`` layout and can also read the partner's ``p050``/``p005`` layout (``--layout p``). Do not combine runs from different subsampling protocols.

Validation results
~~~~~~~~~~~~~~~~~~

Mean ± sample SD across three downstream seeds. The 100% row reuses the reproduction baseline.

======== =============== =============== =============== ===============
Fraction GloVe AUROC     KEEP AUROC      GloVe AUPRC     KEEP AUPRC
======== =============== =============== =============== ===============
100%     0.6690 ± 0.0027 0.6710 ± 0.0047 0.5148 ± 0.0025 0.5187 ± 0.0048
50%      0.6688 ± 0.0024 0.6690 ± 0.0031 0.5147 ± 0.0024 0.5163 ± 0.0032
25%      0.6688 ± 0.0023 0.6710 ± 0.0056 0.5143 ± 0.0026 0.5188 ± 0.0056
10%      0.6685 ± 0.0028 0.6710 ± 0.0055 0.5142 ± 0.0025 0.5185 ± 0.0054
5%       0.6687 ± 0.0030 0.6710 ± 0.0058 0.5143 ± 0.0032 0.5186 ± 0.0062
======== =============== =============== =============== ===============

Test results
~~~~~~~~~~~~

Mean ± sample SD across three downstream seeds. The 100% row reuses the reproduction baseline.

======== =============== =============== =============== ===============
Fraction GloVe AUROC     KEEP AUROC      GloVe AUPRC     KEEP AUPRC
======== =============== =============== =============== ===============
100%     0.6678 ± 0.0021 0.6717 ± 0.0058 0.5128 ± 0.0027 0.5172 ± 0.0053
50%      0.6682 ± 0.0018 0.6680 ± 0.0012 0.5126 ± 0.0024 0.5129 ± 0.0028
25%      0.6677 ± 0.0023 0.6716 ± 0.0066 0.5120 ± 0.0026 0.5170 ± 0.0060
10%      0.6678 ± 0.0016 0.6712 ± 0.0063 0.5112 ± 0.0019 0.5163 ± 0.0059
5%       0.6671 ± 0.0018 0.6711 ± 0.0063 0.5103 ± 0.0020 0.5157 ± 0.0051
======== =============== =============== =============== ===============

.. figure:: ../../../examples/keep_results/sparsity_auroc.png
   :alt: Test AUROC
   :width: 85%

   Test AUROC.

.. figure:: ../../../examples/keep_results/sparsity_auprc.png
   :alt: Test AUPRC
   :width: 85%

   Test AUPRC.

.. figure:: ../../../examples/keep_results/sparsity_improvement.png
   :alt: Paired mean test improvement
   :width: 85%

   Paired mean test improvement.

For test AUROC, the KEEP–GloVe mean gap changes from +0.0039 at 100% to +0.0041 at 5%; KEEP retains 99.92% of its full-data score. For test AUPRC, the KEEP–GloVe mean gap changes from +0.0044 at 100% to +0.0054 at 5%; KEEP retains 99.72% of its full-data score. Both methods retain substantial performance. The evidence for an increasing KEEP advantage is mixed rather than monotonic; the hypothesis is only partially supported. The downstream embeddings are fine-tuned using the full downstream cohort, so this is not a low-data downstream training experiment. Fixed vocabulary/ontology construction uses the full training cohort, pretraining and subset seeds are fixed, and smaller matrices result in fewer optimizer updates per epoch. Three downstream seeds do not establish significance or uncertainty across patient subsets.

Recreate figures from sanitized metrics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code:: bash

   python examples/keep_results/plot_results.py

The CSVs contain only experiment labels, downstream seeds and aggregate performance metrics (no patient-level data). Figures show mean ± sample SD, not confidence intervals.

Comparison with the original paper
----------------------------------

The original KEEP paper reports MIMIC-IV 30-day readmission AUPRC of 0.113 for GloVe and 0.122 for KEEP. Our full-data reproduction likewise shows a directional improvement (0.5128 to 0.5172), but absolute scores are not directly comparable because the exact preprocessing, cohort and downstream setup have not been matched. This is a PyHealth reproduction of the approach rather than an exact numerical replication.

Outputs and version control
---------------------------

Intermediate files and legacy checkpoints are written under ``outputs/keep/``; revised embeddings, JSON histories, exported vectors, checkpoints and logs are kept under ``outputs/keep/reproduction/`` or ``outputs/keep/sparsity/``. Examples include co-occurrence matrices (``.npz``), vocabularies and embedding matrices (``.npy``), Node2Vec vectors, exported pretrained vectors (``.txt``), and Transformer checkpoints (``.pt``). These can be large and may be sensitive to the MIMIC-IV data-use restrictions.

A conservative ``.gitignore`` addition is:

.. code:: gitignore

   # KEEP data and experiment artifacts
   outputs/keep/
   **/train_patient_ids.txt

   # Python local artifacts
   __pycache__/
   .pytest_cache/
   .venv/

Review the repository's existing ``.gitignore`` and use ``git status`` before staging files.

Limitations and next steps
--------------------------

-  Seven KEEP unit tests passed after the implementation revision. This does not establish exact numerical equivalence with the original KEEP implementation.
-  The reproduction configuration is informed by the released implementation; exact fidelity to the paper and preprocessing choices remains to be verified.
-  Embedding pretraining uses training patients and ICD-10 diagnoses only. The downstream vocabulary is constructed from the full sample dataset, and ICD-9 codes are not covered by these pretrained vectors.
-  Only downstream random seeds vary; uncertainty from embedding pretraining is not measured.
-  The legacy models were previously evaluated on the same test split. The revised experiment is a follow-up reproduction, not a completely independent held-out confirmation. The revised test evaluation is complete; avoid further tuning on this split.
-  Review the upstream PyHealth pull request. Do not commit raw logs containing local paths, patient identifiers, clinical data, embeddings or checkpoints.
-  Verify the local preprocessing and Node2Vec script paths before a fresh end-to-end run; those scripts were not revised in this documentation update.

References
----------

-  Original KEEP paper: https://arxiv.org/abs/2510.05049
-  Original KEEP implementation: https://github.com/G2Lab/keep
-  PyHealth: https://github.com/sunlabuiuc/PyHealth
-  MIMIC-IV: https://physionet.org/content/mimiciv/


API reference
-------------

.. autoclass:: pyhealth.models.KEEPConfig
   :members:

.. autoclass:: pyhealth.models.KEEP
   :members:

.. autofunction:: pyhealth.models.fit_keep
