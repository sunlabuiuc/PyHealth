# Train LabTOP on HiRID

Follow [Running the HiRID example](../../docs/api/models/pyhealth.models.labtop.rst#running-the-hirid-example) for the commands to extract the HiRID 1.1.1 archives, run training and held-out inference, and save the console output to a log.

If the raw parquet files and reference tables are already extracted, the training entry point is available from the PyHealth repository root:

```bash
python -m examples.hirid_lab_value_prediction_labtop /path/to/hirid --lab-only --epochs 15
```

Evaluation shows a running count of completed prompts. With redirected output
(or `tee`), each completed prompt gets a progress line. Add `--print-samples`
to also log each decoded input prompt, item, unit, expected completion, ground
truth, generated text, and parsed prediction as a numbered JSON record.

The final `uncertainty` report gives a pooled Spearman correlation and sample
count. For each parsed completion, the logged `uncertainty_score` is the mean full-vocabulary entropy
(in nats) at the generated steps covering the numeric text. Each error is the
absolute prediction error divided by that item's 99th minus 1st percentile
of observed truths among numeric pairs. The correlation uses observations
before percentile trimming and excludes parse failures, exact matches and
zero-span items. A constant rank variable or fewer than two usable pairs gives
`nan`. Positive rho indicates that higher uncertainty ranks with larger errors.

### Ablation results on HiRID

We set out to test whether higher uncertainty in the generated numeric tokens
is associated with larger normalized absolute error on held-out lab predictions.
**The study was inconclusive.**

We have tried to expedite the ablation study by conducting the ablation study
directly in LabTOP paper's repo. the reason behind this was to expedite the study
while the LabTOP integration to pyhealth was still in in progress. Unfortunately,
this too was inconclusive. We have found that the original work's code has an
off-by-one error when marking which positions of a sample icu visit should be set
up for generation when performing held-out inference. this means that the inference
logic could only predict a numerical value AFTER predicting the lab item. The paper
makes it abundantly clear that the generation should only generate the numeric value
of a pre-resolved lab type. this discrepancy was found after training, imposing
another 3 days for proper training of another model and creation of a new
dataset — time we no longer had.

[LabTOP paper](https://proceedings.mlr.press/v287/im25a.html)· [Original inference dataset code](https://github.com/sujeongim/LabTOP/)

### Run on synthetic HiRID files

From the repository root, run the same example on five invented admissions.
The fixture has the two HiRID reference/admission CSVs and two Parquet parts
per event table. It includes a two-hour stay, a stay exactly six hours long,
overnight stays, same-bin observations, medication history, and a rare lactate
measurement below the training frequency cutoff.

```bash
MOCK=test-resources/core/hirid-demo
python -m examples.hirid_lab_value_prediction_labtop "$MOCK" --cache-dir "$MOCK" --lab-only \
  --epochs 1 --batch-size 2 --accumulation-steps 1 --hidden-dim 16 \
  --layers 1 --heads 2 --max-seq-len 192 --max-new-tokens 3 --print-samples
```

The seeded split produces two eligible training stays, one validation stay and
six inference prompts. This small model exercises training and reporting.
Its generated text can yield zero numeric predictions. PyHealth puts generated
caches in a UUID subdirectory of the mock directory. For a cold run, copy the
two CSVs and the two event directories to an empty directory and use that
directory for both arguments.

### Run the HiRID and LabTOP tests

From the repository root:

```bash
python -B -m pytest -p no:cacheprovider -q tests/core/test_hirid.py \
  tests/core/test_labtop_{task,model,evaluation}.py
```

The fixtures create their synthetic tables, tokenizer files and dataset caches
in unique directories under `/tmp` and remove them at teardown. The command
also disables Python bytecode writes and pytest's repository cache.
