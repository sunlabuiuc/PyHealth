# Melanoma classification and word explanations with CLIP

Anish Cheraku (cheraku2) and Dev A. Patel (devap3)

This example reproduces the melanoma branch of [Agarwal, Semenov and Lotter
(2023)](https://proceedings.mlr.press/v225/agarwal23a.html). It follows
[the authors' implementation at 83e69a8](https://github.com/lotterlab/task_word_explainability/blob/83e69a8/fit_words.py).
It omits CBIS-DDSM and the human reader experiment. The purpose is model
inspection in a research setting. No clinical decisions should rely on these scores.

## Quick start

From the repository root in a Python 3.12 or 3.13 virtual environment, run

```bash
python -m pip install -e . pytest
python examples/isic2020_melanoma_clip_word_probe.py --output toy-results
python -m pytest -q tests/core/test_isic2020_embeddings.py tests/core/test_clip_word_probe.py
```

The default creates a temporary ISIC layout with 32 simulated patients and 96
toy images. It uses **simulated vectors** instead of running an encoder on
those images. It exercises the actual loader, task, model and analysis without
a download. With seed 17 our toy baseline got AUROC 0.766 and accuracy 66.7%.
These numbers only check execution.

## Reproduction with SIIM-ISIC 2020

Use the training JPEGs and CSVs from the [official ISIC downloads](https://challenge.isic-archive.com/data/#2020).
Place the following under a local directory called isic2020.

- ISIC_2020_Training_GroundTruth_v2.csv in the original row order
- ISIC_2020_Training_Duplicates.csv
- train/ISIC_*.jpg from ISIC_2020_Training_JPEG.zip

The full JPEG archive is about 24.7 GB. Only the 1,752 images selected by
the cohort function are necessary. The dataset warns about missing files if
using a subset. The example checks that all selected IDs and labels match.
The optional CLIP install and first model load need internet access.

```bash
python -m pip install "git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6"
python examples/isic2020_melanoma_clip_word_probe.py --root isic2020 --cache features.npz --output isic-results
```

The example saves vectors on the first run and validates image order, vocabulary
and dimensions on reuse. Choose a new cache path if the encoder, preprocessing
or source JPEGs change. Keep caches, split manifests and prototype identifiers
local. Each output directory receives splits.csv and metrics.json. The JSON
includes all word coefficients, top five training image IDs per word, metrics
and the largest absolute probability difference from scikit-learn.

## Design

1. Split 2,056 patients in the labeled training metadata before subsampling.
   The authors did not release their assignments. Using Python random.Random
   with sorted patient IDs, seed 106 was the first seed from zero with 95
   malignant test images. Selection used counts only. Within each partition
   sample two benign images per positive, excluding the second listed benign
   duplicates. Keep all 584 positives to match the published counts. This
   leaves 1,467 training images (489 malignant, 857 patients) and 285 test
   images (95 malignant, 180 patients). SubjectSplit enforces patient separation.
2. Run frozen OpenAI CLIP ViT-B/32 with its resize and center crop on CPU.
   The 512-dimensional image and text vectors have no extra L2 normalization
   in the baseline. ISIC2020Embeddings joins image IDs to the cached vectors.
   CLIPWordProbe fits a bias-free logistic regression with C = 1, 1,000
   maximum iterations and random state 0. It copies the coefficients into
   PyTorch and checks probabilities against scikit-learn within 0.00001.
3. Approximate the classifier vector by least squares on the 14 word vectors
   without an intercept. Report the cosine of that projection with the
   classifier. For each word regress its training image dot products on the
   other words' dot products with an intercept. The largest residuals identify
   prototypes. Adding “marker” repeats the paper's shortcut analysis and
   does not refit the classifier.
4. Vary regularization on the raw vectors and compare unit-length image and
   word embeddings at fixed C. Repeat the baseline on four GroupShuffleSplit
   partitions (seeds 0 to 3, 20% test patients) of the fixed sampled cohort.
   The repeated splits retain patient separation but class proportions vary.
   For a separate check, exclude the three duplicate positive images.

## Observed results

The table reports our CPU run with Python 3.13, torch 2.15.0, scikit-learn
1.10.0 and PyHealth 2.1.0. Accuracy uses probability 0.5. Spearman rho
compares all 14 signed coefficients by rank with the primary baseline.

| Setting | Test images | AUROC | Accuracy | Cosine | Rho |
| --- | ---: | ---: | ---: | ---: | ---: |
| Published melanoma results | 285 | 0.831 | 76.5% | 0.100 | n/a |
| Primary, C = 1 | 285 | 0.887 | 80.0% | 0.109 | 1.000 |
| Unit length, C = 1 | 285 | 0.849 | 76.1% | 0.160 | -0.147 |
| Raw, C = 0.1 | 285 | 0.885 | 79.6% | 0.118 | 0.398 |
| Raw, C = 10 | 285 | 0.855 | 79.3% | 0.090 | 0.745 |
| New split 0 | 345 | 0.859 | 77.7% | 0.129 | 0.798 |
| New split 1 | 377 | 0.853 | 78.5% | 0.117 | 0.732 |
| New split 2 | 355 | 0.859 | 78.0% | 0.140 | 0.429 |
| New split 3 | 341 | 0.891 | 84.2% | 0.123 | 0.899 |
| Drop duplicate positives | 285 | 0.888 | 80.0% | 0.109 | 0.982 |

The primary test AUROC had a 95% DeLong interval of 0.851 to 0.924.
Accuracy was 228/285 with a 95% adjusted-Wald interval of 75.0% to 84.2%.
These image-level intervals ignore within-patient dependence and can be
too narrow. Different patient and benign samples limit direct comparison
with the paper. The altered class balance also limits generalization.

“Coarse” was the strongest positive word in all five baseline partitions.
The primary weights for “coarse” and “smooth” were +0.151 and -0.092.
“Round” had a small positive weight (+0.014), unlike the paper. Unit
normalization increased cosine but reduced AUROC. Both normalization and
stronger regularization made “low contrast” the strongest positive word.
Normalization also changes the effective scale of regularization.

The top tenth for “marker” contained 62/147 malignant images (42.2%)
versus 427/1,320 (32.3%) in the remainder. The paper reported 45% and
32%. Our marker coefficient was 0.010 versus their 0.11. A high score
can correspond to hair or ruler ticks. This association alone cannot
establish a causal effect on predictions.

## Attribution

International Skin Imaging Collaboration. [SIIM-ISIC 2020 Challenge Dataset
(2020)](https://doi.org/10.34970/2020-ds01). [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
Rotemberg et al., [A patient-centric dataset of images and metadata for
identifying melanomas using clinical context](https://doi.org/10.1038/s41597-021-00815-z).
The example derives feature vectors and aggregate statistics locally. No
medical images or model weights are distributed with this code.
