# SAMIL reproduction and ablations

The dataset adapter reads the image manifest, diagnosis labels and official
study lists. The task groups frames into one sample per study and collates
variable-length RGB bags. SAMIL encodes frames, multiplies view and diagnostic
attention distributions and predicts one of three study-level severity classes.
Supervised training adds a KL loss to the view branch. This follows Huang,
Wessler and Hughes. [Original paper](https://proceedings.mlr.press/v219/huang23a.html)

## Original benchmark and public release

| TMED-2 test split | 2023 paper balanced accuracy | 2025 release EMA balanced accuracy |
| --- | ---: | ---: |
| 1 | 75.41% | 71.30% |
| 2 | 73.78% | 69.86% |
| 3 | 79.42% | 79.26% |
| Mean | 76.20% | 73.47% |

The 2025 scores were recomputed from each released set of 120 test predictions
using macro recall over the three severity classes. The authors retrained the
released weights after losing the original checkpoints. Loading the same EMA
weights into both implementations gave a maximum absolute logit difference of
1.91e-6 across three synthetic bags and all three checkpoints. Fresh inference
on the clinical images requires the licensed TMED-2 release. The example can
evaluate the released checkpoint once those images are available.
[Authors' code and checkpoint release](https://github.com/tufts-ml/SAMIL)

## Run the full pipeline on CPU

```sh
python -m examples.tmed2_aortic_stenosis_samil --compare-pooling --compare-native-mlp --seeds 7 17 29 --epochs 10 --patience 4 --batch-size 8 --trials 5 --cpu-threads 3 --output synthetic-results.json
```

The script generates artificial PNG frames and split metadata for 72 training,
24 validation and 48 test studies. It trains the models through the same
dataset and task APIs as the licensed-data path. SAMIL is compared with uniform
pooling, single attention, dual attention without supervision, and PyHealth's
MLP on mean spatial-cell features. Fit uses Adam at 0.003. Checkpoints maximize
validation balanced accuracy. All models use full training bags, then score the
same test studies and the same five deterministic draws per frame cap.

| Model | Full bags | Cap 4 | Cap 2 | Cap 1 |
| --- | ---: | ---: | ---: | ---: |
| Supervised SAMIL | 100.0% | 92.8% | 71.1% | 49.9% |
| Uniform pooling | 100.0% | 92.1% | 71.1% | 50.1% |
| Single attention | 100.0% | 93.2% | 71.1% | 49.7% |
| Dual attention without supervision | 100.0% | 91.9% | 72.9% | 50.8% |
| PyHealth MLP | 72.9% | 66.5% | 54.3% | 50.8% |

Scores are mean study-level balanced accuracy across the three seeds, with
capped conditions also averaged over frame draws. The two informative frames
carry an engineered class cue. Subsampling makes that cue less available, and
the four pooling variants respond similarly to the number of frames.

## Public-data extensions

Run the CAMUS commands from the repository root. The downloader stores the
published license terms, patient splits, phase images, and ejection-fraction
values locally. Review the license terms before using the data. Add
`--sequences` to also download the half sequences for the frame-budget
experiments. [Official CAMUS release](https://www.creatis.insa-lyon.fr/Challenge/camus/databases.html)

```sh
python -m pip install nibabel
python -m examples.fetch_camus ./camus-data --sequences
python -m examples.samil_view_supervision --camus ./camus-data --seed 7 --output camus-view.json
python -m examples.camus_ef_samil --prepare ./camus-data --cache camus-nested.npz
python -m examples.camus_ef_samil --cache camus-nested.npz --fold official --output camus-budget.json
python -m examples.camus_phase_ablation --cache camus-nested.npz --fold official --output camus-phase.json
```

Use `--fold 1` through `--fold 5` to run the development evaluations. If you
only run the view-supervision experiment, omit `--sequences` and the three
commands that use the sequence cache.

On the existing PyHealth COVID-BLUES dataset, SAMIL was trained on patient bags
grouped by lung scan position. Changing Adam's learning rate from 0.0003 to
0.003 gave mean balanced accuracy of 45.6% and 48.8% over three held-out
folds (63 patients). This separate endpoint is recorded PCR status.
[COVID-BLUES examples and dataset](https://github.com/NinaWie/COVID-BLUES)

The CAMUS extension classifies the published ejection-fraction field at 50%.
It uses five development folds (450 patients) and repeats the project's 50-patient
official test evaluation. With four published phase endpoint frames, the ordered
difference head alone attained 0.792 development / 0.788 official test AUROC.
Adding the SAMIL image branch gave 0.786 / 0.791. The image-only setup scored
0.452 / 0.508. The gap shows how strongly the result depends on the supplied
phase representation in this experiment.
The phase endpoints come from the dataset, and performance describes this
specific ejection-fraction benchmark. [CAMUS paper](https://doi.org/10.1109/TMI.2019.2900516)
