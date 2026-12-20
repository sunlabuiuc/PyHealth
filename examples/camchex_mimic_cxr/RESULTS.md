# CaMCheX image-only reproduction on MIMIC-CXR-JPG: setup and results

Paper: Sloan, Simpson and Mirmehdi, "Clinically-aligned Multi-modal Chest
X-ray Classification", ML4H 2025 (PMLR 297).
<https://proceedings.mlr.press/v297/sloan26a.html>

## What we reproduce

The paper's claim that classifying a whole study from all of its views beats
classifying from a single image (Table 3: single-view 0.346 mAP / 0.837
AUROC vs multi-view 0.392 / 0.859 on the 26 CXR-LT 2023 labels). We
reproduce the image branch only: no clinical indications, vital signs,
noisy-student pretraining, ML-Decoder head or asymmetric loss.

## Setup

| | Paper | This reproduction |
|---|---|---|
| Data | MIMIC-CXR + CXR-LT labels, plus CheXpert, ChestX-ray14 and VinDr for pretraining | MIMIC-CXR-JPG v2.1.0 only; all official validate/test patients and a seeded random sample of train patients (`make_subset.py`) |
| Labels | 26 CXR-LT 2023 labels | 14 CheXpert labels supplied with MIMIC-CXR-JPG; blank = negative; uncertain (−1) = negative (U-Zeros), or positive (U-Ones) in the ablation |
| Unit | Study, at most 4 images (random subset per epoch) | Study, at most 4 images (frontal first, then lateral; fixed order) |
| Views | Frontal and lateral, separate encoders | PA/AP = frontal, LATERAL/LL = lateral, other views dropped |
| Encoder | ConvNeXt, noisy-student pretrained | ConvNeXt-Tiny, ImageNet weights |
| Fusion and head | Transformer + ML-Decoder | Transformer + linear head on a [CLS] token |
| Loss | Weighted asymmetric loss | Binary cross-entropy |
| Training | AdamW 3e-5, cosine schedule, EMA, batch 16, 1024 px | Adam (PyHealth Trainer) 1e-4, weight decay 1e-4, batch 16, 224 px unless noted, 5 epochs |
| Model selection | Not stated | Lowest validation loss |
| Test set | CXR-LT 2023 test | Official MIMIC-CXR test patients, restricted to studies with both a frontal and a lateral image after the 4-image cap |
| Metrics | Macro mAP, macro AUROC; mean of 3 seeds | Same, over labels with both classes in the test set; mean ± SD of 3 seeds |

Because the labels, training data and model differ, our scores are **not
comparable with the paper's numbers**. Only the direction of the
single-view vs multi-view difference can be compared.

## Experiments

1. **Main comparison (reproduction).** Single-view (the study's first
   retained image, frontal when available), multi-view, and multi-view
   trained with view dropout 0.3, all on the same paired test studies.
2. **Missing lateral view (extension).** Each paired test study is scored
   twice: with all its retained views, and with its frontal views only.
   Δ = frontal-only minus all views. View dropout during training (randomly
   hiding images, always keeping one) is our extension; the paper does not
   test it.
3. **Uncertain-label policy (ablation).** Multi-view trained and scored with
   uncertain findings counted as positive (U-Ones) instead of negative
   (U-Zeros). The paper does not state its policy for MIMIC-CXR labels.
   Caveat: the policy also changes the test labels, so this compares two
   label definitions end to end, not two models on identical targets.

Commands: see `README.md` in this folder. Each run writes one JSON file;
`summarize.py` fills the section below from those files.

## Results

<!-- results:start -->
Mean ± sample SD over seeds. Scores are macro averages over the labels with both classes in the paired test set. Δ is frontal-only minus all views on the same studies.

**mimic-cxr-jpg; U-Zeros labels; convnext_tiny (ImageNet); 224px; 5 epochs; batch 16; lr 0.0001; max 4 images; view dropout 0.3 (dropout model only)**

Seeds: 0. Train studies used: 6432 (1965 patients). Paired test studies (frontal + lateral): 1199 (237 patients).

| Model | mAP (all views) | AUROC (all views) | mAP (frontal only) | AUROC (frontal only) | Δ mAP | Δ AUROC | Labels |
|---|---|---|---|---|---|---|---|
| single_view | 0.241 | 0.666 | 0.241 | 0.666 | 0.000 | 0.000 | 14/14 |
| multi_view | 0.212 | 0.637 | 0.204 | 0.624 | -0.008 | -0.013 | 14/14 |
| multi_view_dropout | 0.211 | 0.626 | 0.207 | 0.612 | -0.004 | -0.014 | 14/14 |
<!-- results:end -->

## Supplementary experiment: public Indiana University chest X-rays

A second run of the main comparison on the public Indiana University (IU)
collection (Demner-Fushman et al., JAMIA 2016; NLM Open-i), which needs no
credentialing. `convert_iu_xray.py` rewrites it into the MIMIC-CXR-JPG
layout, so the same task, models and evaluation run unchanged. It differs
from the MIMIC-CXR setup above as follows:

| | MIMIC-CXR setup above | IU collection |
|---|---|---|
| Size | Patient subset of MIMIC-CXR-JPG (377k images in full) | About 4,000 reports and 8,000 images (exact counts in `dataset_source.json`) |
| Labels | CheXpert labeler output | Radiologist-assigned MeSH terms mapped to CheXpert findings with the fixed table in `convert_iu_xray.py`; Enlarged Cardiomediastinum and Pleural Other are never positive; `normal` = No Finding; `No Indexing` reports dropped |
| Uncertain labels | Yes (U-Zeros / U-Ones) | None, so the U-Ones ablation does not apply |
| Patients | Several studies per patient | One study per patient |
| Split | Official | Seeded random patient split, 70/10/20 |

The data source, label mapping, dropped reports and per-split label counts
of a converted copy are in its `dataset_source.json`. These results test
whether the single- vs multi-view difference also appears on a second,
smaller public dataset with different labels. They are not a reproduction of
the paper's MIMIC-CXR numbers.

With the default seed-0 split, several findings are rare in the IU test set
(6 to 10 positive studies each for Consolidation, Pneumothorax, Edema and
Pneumonia), so their scores, and therefore the macro averages, are noisy.

<!-- results:iu:start -->
Mean ± sample SD over seeds. Scores are macro averages over the labels with both classes in the paired test set. Δ is frontal-only minus all views on the same studies.

**iu-cxr (Open-i, Indiana University); U-Zeros labels; convnext_tiny (ImageNet); 224px; 5 epochs; batch 16; lr 0.0001; max 4 images; view dropout 0.3 (dropout model only)**

Seeds: 0, 1, 2. Train studies used: 2631 (2631 patients). Paired test studies (frontal + lateral): 666 (666 patients).

| Model | mAP (all views) | AUROC (all views) | mAP (frontal only) | AUROC (frontal only) | Δ mAP | Δ AUROC | Labels |
|---|---|---|---|---|---|---|---|
| single_view | 0.261 ± 0.028 | 0.791 ± 0.023 | 0.261 ± 0.028 | 0.791 ± 0.023 | 0.000 ± 0.000 | 0.000 ± 0.000 | 12/14 |
| multi_view | 0.245 ± 0.005 | 0.749 ± 0.005 | 0.244 ± 0.008 | 0.739 ± 0.010 | -0.001 ± 0.003 | -0.009 ± 0.006 | 12/14 |
| multi_view_dropout | 0.232 ± 0.005 | 0.738 ± 0.011 | 0.233 ± 0.013 | 0.728 ± 0.015 | 0.001 ± 0.008 | -0.010 ± 0.010 | 12/14 |
<!-- results:iu:end -->

## Compute and data

- **IU collection:** free Google Colab, one NVIDIA T4 GPU. About 26 minutes per
  seed for all three models (including about 4 minutes of image preprocessing),
  so about 80 minutes for seeds 0, 1 and 2. Default settings, no `EXTRA` flags,
  converted with `convert_iu_xray.py --seed 0`.
- **MIMIC-CXR-JPG:** run by Zihan Li, the team member with credentialed access,
  on one NVIDIA RTX 5090 (32 GB) under WSL2, Python 3.12. Subset from
  `make_subset.py --train-patients 2000 --seed 0` (2000 train, 500 validate and
  293 test patients). The table counts fewer patients (1965 train, 488 validate,
  289 test) because the task drops patients with no labelled study that has a
  usable view. Default settings, no `EXTRA` flags. Only `SEEDS=0 TIERS=main` was
  run before the deadline, so these MIMIC numbers are from a single seed and the
  U-Ones ablation was not run. About 15 minutes for the run (about 7 minutes of
  image preprocessing, 8 minutes for the three models).
