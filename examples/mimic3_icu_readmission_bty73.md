# BTY-73: ICU readmission comparison arms (partial benchmark)

Reference: Barbieri et al. (2020), [Benchmarking Deep Learning Architectures
for Predicting Readmission to the ICU and Describing
Patients-at-Risk](https://doi.org/10.1038/s41598-020-58053-z).
[Official code](https://github.com/sebbarb/time_aware_attention).

## CPU smoke tests (no download)

From the PyHealth repository, in an installed Python 3.12/3.13 environment:

    python examples/mimic3_icu_readmission_static_logistic.py
    python examples/mimic3_icu_readmission_time_concat_attention.py

Both use deterministic fictional MIMIC-III CSV files, created in a
temporary directory and removed after use. The existing ICUReadmissionMIMIC3
task creates 80 stay-level examples from 40 fictional patients. Both use a
90/10 patient split; no patient is in both partitions. The static model uses
scikit-learn; the attention model uses the PyHealth Trainer and in smoke mode
trains for one epoch. These metrics only demonstrate execution.

## Authorized local data

    python examples/mimic3_icu_readmission_static_logistic.py \
      --data-root /approved/mimic3 --cache-dir /approved/private-cache
    python examples/mimic3_icu_readmission_time_concat_attention.py \
      --data-root /approved/mimic3 --cache-dir /approved/private-cache

The dataset must be obtained using [PhysioNet's access
requirements](https://physionet.org/content/mimiciii/1.4/). Use only a private,
approved cache location (the processed cache may contain protected records).
No patient-level predictions or caches should be committed. The attention
example requires the patient, admission, ICU stay, diagnoses, procedures,
prescriptions, and chart events tables. It can require substantial CPU time
and local storage on full MIMIC-III. Only aggregate metrics and counts are
printed at the end.

## Method and differences from the reference

- The task implementation is preserved: predictions at ICU discharge,
  with conservative event-availability and mortality rules, and 29 static
  features. The paper uses other clinical categories and cohort rules.
- The static-only logistic regression control uses L2 regularization and
  excludes temporal streams. The official logistic regression includes
  last OASIS-binned vital signs and urine output. Those values are not
  exposed by the existing task. This control is not that full arm.
- TimeConcatAttention implements separate code embedding, absolute elapsed
  time concatenation, context-vector attention, and scalar scores for dp
  and cp. The classifier fuses both scores with static features. Default
  embedding width follows the published implementation. Masked and empty
  streams are handled explicitly. Attention weights are not causal evidence.
- Timing scales are learned on training patients only and stored with the
  model. Vocabulary and positive-class weight use train-only processor
  fitting. Real mode uses fixed 80 epochs, 128 batch size, 0.5 dropout,
  Adam at 0.001 and a 90/10 patient split. The exact original patient IDs,
  original chart binning, rare-code merging, sequence length cutoffs,
  and bootstrap protocol have not been reproduced.
- AP/AUROC/F1 are calculated on the held-out patient partition. The fixed
  0.5 threshold avoids using test labels for threshold selection. This
  differs from the reference's test-threshold-maximized F1.
- No real clinical dataset results, comparisons to published numbers,
  confidence intervals, or additional ODE/MCE arms are claimed.

This work adds the attention-with-concatenated-time architecture and a
runnable adapted benchmark/control, not all remaining BTY-73 deliverables.
