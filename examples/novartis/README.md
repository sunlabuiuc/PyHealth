# Novartis breast-cancer progression exploration

[Open the notebook](novartis_pyhealth_exploration.ipynb) to map the Novartis
competition's baseline and longitudinal tables to a PyHealth `BaseDataset`,
define a survival `BaseTask`, and compare `DeepCoxPH`, `DeepHit` and `SurvivalMDN`
with an XGBoost Cox reference. Author: Giovanni Dall'Olio (`dalloliogm`).
Adapted from the [original Kaggle notebook](https://www.kaggle.com/code/dalloliogm/novartis-pyhealth-exploration).

The adapter follows this competition's CSV schema. It demonstrates the reusable
custom-dataset and task interfaces; it does not add a general CDISC SDTM importer
or register a new built-in PyHealth dataset.

This example contains code and documentation only. Notebook outputs and execution
counts are cleared, and no data, predictions, checkpoints or precomputed scores
are included. The code targets PyHealth 2.2.0 and Python 3.12 or 3.13.

## Obtain the data yourself through Kaggle

1. Sign in to Kaggle and open the
   [Novartis competition](https://www.kaggle.com/competitions/novartis-breastcancer).
2. Read and accept the [official rules](https://www.kaggle.com/competitions/novartis-breastcancer/rules)
   yourself. Section B(5) restricts access and use to competition participation and
   Kaggle.com forums and prohibits redistribution to nonparticipants. PyHealth's
   MIT license does not grant rights to the competition data.
3. Use the competition's [Data tab](https://www.kaggle.com/competitions/novartis-breastcancer/data)
   to access the files. There is no data mirror or automatic downloader here.

**On Kaggle:** import this `.ipynb` into a private Kaggle notebook, attach the
official competition input through the Data panel, and enable Internet for the
dependency installation below. The setup cell checks both standard mounts:
`/kaggle/input/novartis-breastcancer` and
`/kaggle/input/competitions/novartis-breastcancer`. If your mount differs, set
`NOVARTIS_DATA_DIR` explicitly in the notebook. Do not upload the input as a
separate public dataset.

**Locally, for competition participation:** download the files yourself from
Kaggle, extract to private storage outside your Git checkout, and preserve the
directory layout. The notebook requires:

```text
<private extracted folder>/
    train.csv
    train/
        VS.csv
        ECOG.csv
        ECG.csv
        QS1.csv
        QS2.csv
```

The official download contains additional files; leave them in place. This
exploration uses only the training cohort. The official data description says
the training cohort is real observational-registry data. The six downloadable
test patients are synthetic placeholders for a hidden test with both registry
and clinical-trial patients. Those placeholders do not create an exception to
the competition data terms.

Set the environment variable before launching Jupyter, or set it in the notebook
as shown in its setup section:

```bash
export NOVARTIS_DATA_DIR=/absolute/path/to/private/novartis-breastcancer
```

## Run the exploration

Use a fresh Python 3.12 or 3.13 kernel. Run the dependency installation once:

```python
%pip install "pyhealth[xgboost]==2.2.0" matplotlib
```

Restart the kernel if dependencies were already imported, then run the notebook
from top to bottom. A full run compares five model configurations and two blends
over two repetitions of five folds; it can take tens of minutes on a CPU.
Reduce `n_repeats` for a shorter first run.

The sample transformations and caches are written beneath a session-specific
private temporary directory in `/tmp`, outside `/kaggle/working`. Trainer file
logging is disabled. Run the notebook's final cleanup cell when finished,
including after an interrupted run, and restart the kernel to release in-memory
data. Cleanup removes only the session's derived files, not your original
download. Use private storage for any additional exports you add.

Before committing or sharing a copy outside Kaggle, use **Restart Kernel and
Clear All Outputs**, save, and inspect the diff. Do not include patient rows,
processed tables, caches, predictions or model artifacts in the PR or a public
dataset. The local `.gitignore` is an additional guard, not a substitute for
keeping downloads outside the repository. During the competition, make shared
competition code available to all participants and link it on the competition
forum (rules C(5)(d) and C(6)(a)). Ask the organizers before repurposing actual
competition data outside the allowed uses.

This is a registry-only cross-validation exploration, not a submission pipeline.
It does not estimate the trial half of the two-domain leaderboard metric. The
label-free static-column filter uses the full training cohort; move it inside
each training fold for a stricter inductive benchmark. Scores from overlapping
folds and hand-selected hyperparameters should be interpreted descriptively.
Offline packaging and hidden-test inference are not demonstrated.

## Check the repository copy

The data-free checks use the Python standard library and require no Kaggle
credentials or competition files. From the repository root:

```bash
python -m unittest discover -s tests/core -p test_novartis_notebook.py -v
```

They check that the notebook has no saved outputs or attachments, that its code
cells compile, and that data-path selection requires the expected files and
honors an explicit path rather than silently falling back.

For a manual run after obtaining authorized access, the expected outputs are
aggregate event summaries, patient split sizes, per-fold metrics, paired model
comparisons and a plot. Do not use a successful toy-data check as evidence of
performance on the real cohort or the hidden test. Clear these outputs again
before sharing the notebook.
