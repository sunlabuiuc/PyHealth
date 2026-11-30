# Mock NCH / CHAT data

Synthetic stand-ins for the NSRR NCH Sleep DataBank and CHAT sleep studies, for running
`NCHSleepDataset`, `CHATDataset` and `SleepApneaDetection` without data access.

From the PyHealth repo root, with PyHealth installed (`pip install -e .`):

```
python examples/sleep_apnea/make_mock_apnea_data.py --force                                            # out/  (20 min studies)
python examples/sleep_apnea/make_mock_apnea_data.py --minutes 6 --out examples/sleep_apnea/tiny --force # tiny/ (6 min studies, ~64 MB)
```

Output is deterministic for a given `--seed` (default 598). Each dataset has 8 patients with
the edge cases below; `--patients N` adds plain patients (one study each) up to N per dataset.
The ablation scripts use `--patients 20 --minutes 10 --out examples/sleep_apnea/out_ablation`,
so a patient split can also hold out a validation part, and write it themselves if it is
missing. The output folders are gitignored; regenerate them locally rather than committing them.

## Layout

| Path | Matches |
|---|---|
| `raw/nchsdb/sleep_data/<pat>_<study>.edf` + `.tsv` (onset, duration, description) | NCH download |
| `raw/nchsdb/health_data/SLEEP_STUDY.csv`, `DEMOGRAPHIC.csv` | NCH health data (subset of columns) |
| `raw/chat/polysomnography/edfs/{baseline,followup}/chat-<visit>-<id>.edf` | CHAT download |
| `raw/chat/polysomnography/annotations-events-nsrr/<visit>/chat-<visit>-<id>-nsrr.xml` | NSRR XML annotations |
| `raw/chat/polysomnography/edfs/baseline/chat-baseline-<id>-nsrr.tsv` | the TSV apnea-missing-modality reads (baseline only) |
| `raw/chat/datasets/chat-{baseline,followup}-dataset-mock.csv` | CHAT subject tables (subset of columns) |

`manifest.json` lists the events placed in every study and its AHI.

## Loading it

```python
from pyhealth.datasets import CHATDataset, NCHSleepDataset
from pyhealth.tasks import SleepApneaDetection

if __name__ == "__main__":  # needed on Windows: PyHealth starts worker processes
    nch = NCHSleepDataset(root="examples/sleep_apnea/out/raw/nchsdb")
    nch.stats()   # 8 patients, 10 studies
    samples = nch.set_task(SleepApneaDetection(min_ahi=3))
    print(samples[0]["signal"].shape)  # (7, 1920): 30 s at 64 Hz, 7 channels

    chat = CHATDataset(root="examples/sleep_apnea/out/raw/chat")
    chat.stats()  # 8 patients, 10 studies (8 baseline + 2 follow-up)
```

## Edge cases included on purpose
- NCH patients 10012 and 10071 each have two studies, and CHAT 300001 and 300002 a
  follow-up visit (XML annotations only), so splits must be by patient.
- NCH 10063 is recorded at 400 Hz and CHAT 300003 at 256 Hz, so resampling is exercised.
- NCH 10104 and CHAT 300007 have no events (AHI 0): `min_ahi=3` leaves them out.
- NCH 10117 has no `Capno` channel and CHAT 300008 no `Cap` channel: the task skips them,
  or fills the CO2 modality with zeros with `fill_missing=True`.
  `require_modalities` leaves such studies out of every setting instead, so modality
  subsets are compared on the same complete studies (what the ablation scripts do).
- Every study uses one sampling rate for all channels. Real NSRR EDFs often mix rates
  (for example, SpO2 at a lower rate); mne resamples those to the highest rate on reading.

Window counts, labels and event seconds from `SleepApneaDetection` were checked against a port
of the original `preprocessing.py` on this data and agree for every study.


## ApneaTransformer quickstart

From the repository root, install this checkout with Python 3.12 or 3.13.

```sh
python -m pip install -e .
```

Import the public model and pass it a `SampleDataset` produced by
`SleepApneaDetection`.

```python
from pyhealth.models import ApneaTransformer

model = ApneaTransformer(dataset=samples)
```

The model reads the number of channels and samples per channel from the first
window of the dataset, so samples produced with
`SleepApneaDetection(modalities=["ecg", "spo2"])` (3 channels) need no extra
settings. Pass `num_channels` and `signal_length` to fix them explicitly.

The model standardizes each channel before the patch projection, because the
task keeps channels in their own units (EEG in µV, SpO2 near 97%, R-R intervals
near 0.6 s). The mean and standard deviation of each channel are computed from
the dataset the model is built from, so build it from the training split; they
are saved in the checkpoint with the weights. `max_normalization_windows`
(default 10,000) caps how many evenly spaced windows are read for this, and
`normalize_input=False` turns it off.

Run the model tests and the two CPU synthetic overfitting demonstrations
from the repository root. These commands use synthetic signals and do not
require CHAT data or the mock EDF files above.

```sh
python -m unittest discover -t tests -s tests/core -p test_apnea_transformer.py -v
python -m examples.sleep_apnea.overfit_apnea_transformer --num-channels 7 --seed 42
python -m examples.sleep_apnea.overfit_apnea_transformer --num-channels 3 --seed 42
```

The demonstrations evaluate on the same windows used for training to check
that the model can fit the synthetic signal.

## Training and ablations

For a single script that loads the data, builds the task, trains `ApneaTransformer` on each
modality set and tests it with each modality missing, run
`nsrr_nch_sleep_apnea_detection_apnea_transformer.py` or
`nsrr_chat_sleep_apnea_detection_apnea_transformer.py` from the repo root, for example
`python examples/sleep_apnea/nsrr_nch_sleep_apnea_detection_apnea_transformer.py` (results on
the mock data are in their docstrings). Both call `modality_ablation.py`, which builds on the
helpers of `apnea_common.py`. The scripts below split those steps up and add more corruption
types.

`train_eval.py` trains a model and scores it on the test patients; `run_ablations.py` then scores
the same model on corrupted test windows (see `pyhealth.tasks.sleep_apnea_ablations`). Both default
to the `tiny/` mock CHAT data and are run from the repo root:

```
python examples/sleep_apnea/train_eval.py --out examples/sleep_apnea/runs/chat_all
python examples/sleep_apnea/run_ablations.py --run examples/sleep_apnea/runs/chat_all
```

- The split is by patient. The run folder's `run.json` records the dataset, task settings, split
  seed and model, so `run_ablations.py` rebuilds exactly the same test patients.
- The model is given as `--model module:ClassName` (with `--model-kwargs` as JSON). The default,
  `pyhealth.models:ApneaTransformer`, standardizes each channel and reads the channel count from
  the data, so any `--modalities` subset works. `pyhealth.models:SparcNet` also runs, but does not
  normalize its input.
- On real NSRR data, pass `--cache-dir` to a folder covered by the data use agreement. PyHealth
  caches every task window (about 50 MB per study); without it, the cache goes under your home
  folder. The setting is saved in `run.json`, so `run_ablations.py` reuses it.
- `--train-ablation SPEC` (repeatable) corrupts training batches too, e.g.
  `--train-ablation mask:spo2+ecg:0.2` to train for wearable dropouts.
- The default ablation grid drops each modality, keeps only SpO2 and ECG (`wearable`), blanks
  10/25/50% of SpO2 and ECG, adds noise to each modality at 10/0/-10 dB SNR, and shuffles each
  modality in time. `--condition` replaces it, with specs joined by `;` to combine them, e.g.
  `--condition "drop:eeg+eog;noise:spo2:0"`.
- Dropped and masked channels are filled with each channel's training mean (`--fill mean`, the
  default in both scripts), taken from the model's stored normalization when it has one. A missing
  channel then looks average to the model, as an imputed value would. `--fill zero` writes 0 in
  the channel's units instead, which for SpO2 (near 97%) is far outside the recorded range, so
  "drop" results would mostly measure that jump rather than the lost information.
- Corruption is seeded by condition and repeat, so reruns reproduce the same numbers. Random
  conditions are repeated `--repeats` times (default 3); `ablations_summary.csv` has the mean,
  the spread, and the change from clean for each.
- Numbers on the mock data only show that the pipeline runs: with 8 patients the test part has
  about 20 windows, and the validation part can have a single class, in which case AUROC is
  undefined and the last epoch's weights are kept.
- The task keeps channels in their units (µV, %, seconds); `ApneaTransformer` standardizes them
  with statistics from the training windows. Other models should normalize their input.
