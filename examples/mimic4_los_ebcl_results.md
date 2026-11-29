# EBCL Context-Length Ablation Study

## Overview

This ablation study investigates the effect of pretraining
context length on downstream binary ICU length-of-stay (LOS)
prediction using Event-Based Contrastive Learning (EBCL).

Two experiments are presented:

1. A runnable synthetic experiment using the current
   PyHealth EBCL implementation.
2. A clinical experiment conducted using MIMIC-IV and
   an earlier EBCL implementation developed within
   the PyHealth framework.

## 1. Synthetic Ablation Experiment

### Reproduction Instructions

From the PyHealth repository root, run:

```bash
python -m examples.mimic4_los_ebcl
```

The example runs on CPU and does not require access to MIMIC-IV.

The original clinical reproduction pipeline, including
preprocessing, training scripts, and experimental results,
is maintained in the
[Team72 EBCL repository](https://github.com/kaizoku24/CSE6250-EBCL-Team72).

Access to the repository may require permission.

### Experimental Setup

The synthetic dataset contains paired pre-event (PRE) and
post-event (POST) continuous observations generated with
a statistical relationship to the binary outcome labels.

| Parameter | Value |
|---|---:|
| Training patients | 64 |
| Test patients | 32 |
| Number of variable identifiers | 370 |
| Pretraining context lengths | 32, 128, 512 |
| Downstream context length | 512 |
| Embedding dimension | 32 |
| Projection dimension | 32 |
| Transformer layers | 2 |
| Attention heads | 4 |
| Feedforward dimension | 128 |
| Dropout | 0.5 |
| Pretraining batch size | 16 |
| Fine-tuning batch size | 8 |
| Pretraining epochs | 5 |
| Fine-tuning epochs | 5 |
| Learning rate | 0.0003 |
| Optimizer | Adam |
| Random seed | 42 |

### Ablation Configurations

| Configuration | Pretraining Context | Downstream Context |
|---|---:|---:|
| Supervised baseline | None | 512 |
| EBCL-32 | 32 | 512 |
| EBCL-128 | 128 | 512 |
| EBCL-512 | 512 | 512 |

All configurations use the same training and test cohorts.
Only the pretraining context length varies among the
contrastively pretrained configurations.

Pretrained encoder and PRE projection weights are transferred
to the downstream model before supervised fine-tuning.

### Results

| Model | Test AUROC | Test AUPRC | Test Accuracy |
|---|---:|---:|---:|
| Supervised | 0.6562 | 0.7232 | 0.5625 |
| EBCL-32 | 0.6602 | 0.7272 | 0.6250 |
| EBCL-128 | 0.6641 | 0.7266 | 0.6250 |
| EBCL-512 | 0.6484 | 0.7195 | 0.5625 |

#### Contrastive Pretraining Loss

| Context Length | Initial Epoch Loss | Final Epoch Loss |
|---|---:|---:|
| 32 | 2.7510 | 2.5635 |
| 128 | 2.7461 | 2.5164 |
| 512 | 2.7467 | 2.5138 |

### Discussion

All three EBCL configurations demonstrate decreasing
contrastive pretraining loss, with longer contexts achieving
lower final pretraining loss.

EBCL-128 achieves the highest test AUROC, while EBCL-32
achieves the highest test AUPRC. Both outperform the
supervised baseline across all three evaluation metrics.
However, EBCL-512 does not improve upon the baseline.

Increasing pretraining context length therefore does not
consistently improve downstream predictive performance
in this synthetic experiment.

### Limitations

The synthetic experiment is intended to demonstrate the
functionality of the PyHealth EBCL implementation rather
than establish clinical effectiveness.

The experiment uses a small synthetic dataset, simplified
observation patterns, limited training epochs, and a single
random seed. Supervised training loss remains close to
0.693, suggesting limited downstream learning.

Experimental settings were adjusted during development
after observing test results. Consequently, these results
should be interpreted as exploratory rather than an
independent performance evaluation.

No statistical significance or clinical superiority is claimed.

## 2. Clinical MIMIC-IV Ablation Experiment

### Dataset and Experimental Setup

The clinical experiment uses MIMIC-IV version 3.1, with
invasive mechanical ventilation onset as the index event.

The downstream task predicts whether the remaining ICU
length of stay following mechanical ventilation onset
exceeds 72 hours.

- Label 1: Remaining ICU LOS exceeds 72 hours.
- Label 0: Remaining ICU LOS is at most 72 hours.

Paired PRE and POST observations are used during contrastive
pretraining. Only PRE observations are used during downstream
supervised training and evaluation.

Patients are assigned to training, validation, and testing
sets using an approximately 80/10/10 patient-level split.

| Parameter | Value |
|---|---:|
| Dataset | MIMIC-IV v3.1 |
| Index event | Mechanical ventilation onset |
| Downstream task | Remaining ICU LOS > 72 hours |
| Train/validation/test split | 80/10/10 |
| Clinical variables | 370 |
| Pretraining context lengths | 32, 128, 512 |
| Downstream context length | 512 |
| Pretraining batch size | 16 |
| Fine-tuning batch size | 8 |
| Pretraining epochs | 10 |
| Fine-tuning epochs | 10 |
| Learning rate | 0.0003 |
| Optimizer | Adam |
| Random seed | 42 |

### Ablation Configurations

| Configuration | Pretraining Context | Downstream Context |
|---|---:|---:|
| Supervised Transformer | None | 512 |
| EBCL-32 | 32 | 512 |
| EBCL-128 | 128 | 512 |
| EBCL-512 | 512 | 512 |

The supervised Transformer is trained without contrastive
pretraining and serves as the baseline.

The three EBCL configurations vary the maximum number of
observations available on each side of the index event
during contrastive pretraining.

The downstream context length and patient cohorts are
held constant across configurations.

### Results

| Model | Validation AUROC | Test AUROC | Test AUPRC | Test Accuracy |
|---|---:|---:|---:|---:|
| Supervised Transformer | 0.7960 | 0.8017 | 0.8086 | 0.7284 |
| EBCL-32 | 0.8019 | 0.8039 | 0.8074 | 0.7322 |
| EBCL-128 | 0.8024 | 0.8040 | 0.8071 | 0.7331 |
| EBCL-512 | 0.7985 | 0.8050 | 0.8114 | 0.7360 |

#### Contrastive Pretraining Performance

| Context Length | Best Validation Loss | Validation Retrieval Accuracy |
|---|---:|---:|
| 32 | 1.4813 | 0.4660 |
| 128 | 0.9346 | 0.6768 |
| 512 | 0.6823 | 0.7870 |

#### Computational Cost

| Model | Pretraining (min) | Supervised Training (min) | Total (min) |
|---|---:|---:|---:|
| Supervised Transformer | N/A | 123.03 | 123.03 |
| EBCL-32 | 9.22 | 157.29 | 166.51 |
| EBCL-128 | 24.48 | 116.84 | 141.32 |
| EBCL-512 | 270.56 | 110.93 | 381.50 |


### Comparison with the Original Paper

The original EBCL paper reports improved downstream
prediction performance following contrastive pretraining
for the MIMIC-IV mechanical ventilation 3-day LOS task.

| Test Metric | Original Paper | Our Reproduction |
|---|---:|---:|
| Supervised AUROC | 0.8055 | 0.8017 |
| EBCL AUROC | 0.8136 | 0.8050 |
| AUROC Improvement (pp) | +0.810 | +0.326 |
| Supervised AUPRC | 0.7962 | 0.8086 |
| EBCL AUPRC | 0.8096 | 0.8114 |
| AUPRC Improvement (pp) | +1.340 | +0.280 |

Our EBCL-512 reproduction demonstrates improvements in
both test AUROC and AUPRC relative to the supervised
baseline, consistent with the direction of improvement
reported in the original paper. However, the magnitude
of improvement is smaller in our reproduction.

Our reproduction uses a single random seed. Therefore,
this comparison demonstrates directional consistency
rather than statistical equivalence.

Reference: [Event-Based Contrastive Learning for Medical Time Series](https://arxiv.org/abs/2312.10308).

### Discussion

All three EBCL configurations improve test AUROC and
accuracy relative to the supervised Transformer baseline.
However, only EBCL-512 improves test AUPRC.

Increasing pretraining context length improves contrastive
retrieval accuracy and reduces validation pretraining loss.

EBCL-512 achieves the highest test AUROC, AUPRC, and
accuracy, improving test AUROC by approximately 0.33
percentage points over the supervised baseline.

EBCL-128 achieves the highest validation AUROC and a
test AUROC within approximately 0.10 percentage points
of EBCL-512 while requiring approximately 91% less
pretraining time.

These results suggest that shorter pretraining contexts
may provide a favorable trade-off between downstream
predictive performance and computational cost.

### Reproduction Instructions

The clinical reproduction pipeline consists of:

1. MIMIC-IV data preprocessing and cohort construction.
2. Construction of paired PRE and POST observation sequences.
3. Supervised Transformer baseline training.
4. EBCL contrastive pretraining at context lengths of
   32, 128, and 512.
5. Supervised fine-tuning using a fixed downstream context
   length of 512.
6. Model evaluation and comparative results generation.

Access to MIMIC-IV v3.1 is available through PhysioNet:

https://physionet.org/content/mimiciv/3.1/

Clinical reproduction requires authorized access to
MIMIC-IV and execution of the team's preprocessing and
experimental pipeline.

### Limitations

The clinical results were obtained using an earlier
version of EBCL developed within the PyHealth framework.

The current EBCL implementation submitted to PyHealth
includes changes to the downstream classification
architecture. The clinical results therefore reflect
the earlier implementation, while the synthetic
experiment evaluates the current implementation.

Results are based on a single random seed, and statistical
significance has not been established.

Raw and processed patient-level data are not distributed.

## Conclusion

The synthetic experiment demonstrates the functionality
of the current PyHealth EBCL implementation, including
contrastive pretraining, weight transfer, supervised
fine-tuning, and downstream evaluation.

The clinical experiment demonstrates the application of
EBCL within the PyHealth framework to MIMIC-IV and
evaluates the relationship between pretraining context
length, downstream predictive performance, and
computational cost.

The clinical results suggest that increasing pretraining
context length improves contrastive learning performance,
but the corresponding downstream improvements are modest
relative to the additional computational cost.