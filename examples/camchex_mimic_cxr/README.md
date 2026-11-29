# Running the CaMCheX MIMIC-CXR experiments

This is the step-by-step guide for running the real-data experiments of our
image-only CaMCheX reproduction (Sloan, Simpson and Mirmehdi, ML4H 2025,
<https://proceedings.mlr.press/v297/sloan26a.html>). You need credentialed
PhysioNet access to **MIMIC-CXR-JPG v2.1.0**, with that dataset's data use
agreement signed.

What you will do: download three small CSV files, download the images of a
patient subset, run one script, and send back a few small JSON files.

| File | Purpose |
|---|---|
| `make_subset.py` | Picks a reproducible patient subset and lists only the images to download |
| `run_all.sh` | Runs every experiment and seed, one JSON file per run, resumable |
| `convert_iu_xray.py` | Converts the public Indiana University collection for the supplementary experiment (see the last section) |
| `summarize.py` | Turns the JSON files into the tables in `RESULTS.md` (the team does this) |
| `RESULTS.md` | Experimental setup and results |

## Data rules (please read)

- Only people credentialed for MIMIC-CXR-JPG may see the data. Do not share
  images, CSV files, the subset folder or the cache with anyone, including
  teammates without access.
- Do not paste data rows, images or file listings into ChatGPT, Claude or
  any other online AI tool. PhysioNet forbids sending credentialed data to
  such services.
- Keep the data folder and the cache in private storage. On Google Colab or
  Drive, use a private folder, never a shared one, and delete the data when
  done. Check that your compute setup is allowed by the data use agreement.
- **The only files to share are the `*.json` files that `run_all.sh` writes.**
  They contain settings, patient/study counts and aggregate scores, nothing
  per patient.

## 1. Get the code and install

Python 3.12 or 3.13 is required (Colab's default Python works).

```bash
git clone https://github.com/sunlabuiuc/PyHealth.git PyHealth
cd PyHealth
pip install -e .
```

On Windows, run everything inside WSL. If `run_all.sh` fails with
`$'\r': command not found`, the checkout has Windows line endings: run
`sed -i 's/\r$//' examples/camchex_mimic_cxr/run_all.sh` once. New checkouts
get LF endings automatically from this folder's `.gitattributes`.

Until this example is merged upstream, clone
`https://github.com/dylanrivas505/PyHealth.git` instead and run
`git checkout camchex-mimic-cxr` before installing.

Check that the code works before downloading anything (about a minute, no
real data):

```bash
python -m examples.mimic4_cxr_study_classification_camchex --synthetic
```

It should end with a table of three models. Those numbers are meaningless.

## 2. Download the three CSV files (small)

```bash
mkdir -p ~/mimic-cxr-csv && cd ~/mimic-cxr-csv
for f in metadata chexpert split; do
  wget -N -c --user <physionet-username> --ask-password \
    "https://physionet.org/files/mimic-cxr-jpg/2.1.0/mimic-cxr-2.0.0-$f.csv.gz"
done
cd -
```

## 3. Choose the subset

From the PyHealth folder:

```bash
python examples/camchex_mimic_cxr/make_subset.py \
  --source ~/mimic-cxr-csv --out ~/mimic-cxr-subset \
  --train-patients 2000 --seed 0
```

This keeps every patient of the official validate and test splits, plus 2000
random train patients (seed 0, so everyone gets the same subset). It prints
how many images to download. If that is too many for your disk or time, use
a smaller `--train-patients` (e.g. 1000) and tell the team the number you used.

## 4. Download only those images

```bash
wget -i ~/mimic-cxr-subset/image_urls.txt -x -nH --cut-dirs=3 -c \
  -P ~/mimic-cxr-subset --user <physionet-username> --ask-password
```

This can take a while. `-c` resumes after an interruption: just run the same
command again. Afterwards `~/mimic-cxr-subset/files/p10/...` holds the images.

## 5. Check the timing

```bash
ROOT=~/mimic-cxr-subset CACHE=~/camchex-cache QUICK=1 SEEDS=0 TIERS=main \
  bash examples/camchex_mimic_cxr/run_all.sh
```

This runs each model for 20 training steps only and prints how long each run
took. The very first run also builds PyHealth's processed cache: it reads and
resizes every image once, which can take a long time and needs free disk
space under `CACHE`. Later runs with the same settings reuse it (the `uones`
experiments build a second cache once, because their labels differ). From the
printed times, estimate the full runs (step 6). Full runs use 5 epochs over
all training studies.

If a run is too slow or runs out of GPU memory, add settings with `EXTRA`,
and tell the team which ones you used:

- out of GPU memory: `EXTRA="--batch-size 8"`
- too slow: `EXTRA="--image-size 160"` or `EXTRA="--max-train 3000"`
  (both can be combined in one string)

Do not report the numbers from this quick check.

## 6. Run the experiments

```bash
ROOT=~/mimic-cxr-subset CACHE=~/camchex-cache \
  bash examples/camchex_mimic_cxr/run_all.sh
```

Add the same `EXTRA="..."` as in step 5 if you needed one. By default this runs:

1. `main`: single-view, multi-view and multi-view with view dropout
   (seeds 0, 1, 2);
2. `uones`: multi-view with uncertain labels counted as positive
   (seeds 0, 1, 2).

If time is short, run in this order and stop when you must; every finished
run is saved:

```bash
SEEDS=0 TIERS=main ...      # most important: the main comparison, one seed
SEEDS=0 TIERS=uones ...     # the label-policy ablation, one seed
SEEDS="1 2" ...             # more seeds for both
```

If Colab disconnects, run the same command again: finished runs are skipped.

## 7. Send back the results

Send the team the `*.json` files from `camchex_results/` (not the `quick/`
folder, logs, data or cache), plus:

- the `--train-patients` value and any `EXTRA` settings you used;
- the GPU type (e.g. "Colab T4") and roughly how long the runs took;
- anything that went wrong.

The team then runs:

```bash
python examples/camchex_mimic_cxr/summarize.py camchex_results/*.json \
  --write examples/camchex_mimic_cxr/RESULTS.md
```

## Google Colab

Use a GPU runtime (Runtime → Change runtime type → T4 GPU). In a cell:

```python
!git clone https://github.com/sunlabuiuc/PyHealth.git PyHealth
%cd PyHealth
!pip install -q -e .
```

(Before the merge, use the fork and branch named in step 1.)

Then run the commands of steps 2–6 in cells, each prefixed with `!` (for
`wget --ask-password`, use Colab's Terminal, or first run
`import os, getpass; os.environ["PHYSIONET_PASSWORD"] = getpass.getpass()`
in a cell and replace `--ask-password` with
`--password "$PHYSIONET_PASSWORD"`). Colab's disk under `/content` is erased
when the session ends; that is fine for privacy but means re-downloading in a
new session. Copy the JSON files out (e.g. download them) before the session
ends.

## Supplementary experiment: public Indiana University data (no credentialing)

The Indiana University (IU) chest X-ray collection is public, so anyone on
the team can run this, with no PhysioNet access. It is much smaller than
MIMIC-CXR (about 4,000 studies), so it runs quickly. `RESULTS.md` explains
how its labels and split differ from MIMIC-CXR. Cite Demner-Fushman et al.,
"Preparing a collection of radiology examinations for distribution and
retrieval", JAMIA 2016, and check the dataset's terms on the download page.

1. Download the Kaggle release
   <https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university>
   (needs a free Kaggle account) and unzip it. It contains
   `indiana_projections.csv`, `indiana_reports.csv` and the PNG images.
   On Colab, use the Kaggle command line instead of uploading: on kaggle.com
   go to Settings → API → Create New Token, which downloads `kaggle.json`,
   then in a cell:

   ```python
   from google.colab import files; files.upload()   # choose kaggle.json
   !mkdir -p ~/.kaggle && mv kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
   !pip install -q kaggle
   !kaggle datasets download -d raddar/chest-xrays-indiana-university -p /content/iu_kaggle --unzip
   ```

2. Convert it to the MIMIC-CXR-JPG layout (takes a minute or two):

   ```bash
   python examples/camchex_mimic_cxr/convert_iu_xray.py \
     --source /content/iu_kaggle --out /content/iu-cxr --seed 0
   ```

   It prints the patients, images and paired studies per split. If it
   reports missing columns, the download has a different format: send the
   error message (it holds only column names) to the team.

3. Check the timing, then run. Use `TIERS=main`: IU has no uncertain labels,
   so the U-Ones runs would only repeat the main runs.

   ```bash
   export ROOT=/content/iu-cxr CACHE=/content/iu-cache OUT=$PWD/iu_results TIERS=main
   QUICK=1 SEEDS=0 bash examples/camchex_mimic_cxr/run_all.sh
   bash examples/camchex_mimic_cxr/run_all.sh
   ```

4. Every run's JSON records the dataset, so IU and MIMIC-CXR results are
   never averaged together. To fill the IU section of `RESULTS.md`:

   ```bash
   python examples/camchex_mimic_cxr/summarize.py iu_results/*.json \
     --write examples/camchex_mimic_cxr/RESULTS.md --section iu
   ```
