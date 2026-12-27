# RQ3 main table (BTY-92)

## Reproduce the synthetic example

From a clean checkout with NumPy installed, run

```sh
python leaderboard/research/rq3/main_table.py leaderboard/research/rq3/demo/pairs.json rq3-demo.csv --draws 10000 --seed 0
```

The demo contains invented aggregate scores for three model families with five paired training seeds each. It produces nine rows. Every family has mean shifted-minus-ID changes of −0.04 AUROC, −0.06 AUPRC and +0.03 ECE. These values test arithmetic and direction only. They provide no evidence about clinical transfer or model-family rankings. Use a new output filename on subsequent runs.

## Analyze benchmark outputs

Run from the repository root with Python and NumPy. Choose a new output filename.

```sh
python leaderboard/research/rq3/main_table.py pairs.json rq3.csv --draws 10000 --seed 0
```

Create a JSON array in `pairs.json` with one entry per matched evaluation. Paths are relative to the manifest. The explicit pairing keeps transfer direction, task, family and model visible without guessing these from directory names.

```json
[
  {
    "dataset": "physionet2019",
    "task": "sepsis",
    "shift": "hospital-A-to-B",
    "family": "specialized",
    "model": "example",
    "id": "hospital_A/result.json",
    "shifted": "hospital_B/result.json"
  }
]
```

Use the same source-trained model, checkpoint selection, metric definitions, ECE bins and seed identities on both sides. Matching seed labels alone cannot establish that the training runs correspond. Check these assumptions before creating the manifest.

Both files follow the model benchmark's `metadata.seeds.<seed>.metrics` layout. Supply aggregate scores in [0, 1] with no patient records. The defaults are `roc_auc pr_auc ece`. Use `--keys` followed by the actual AUROC, AUPRC and ECE keys in that order if the runner uses different names. Missing metrics, invalid values, unmatched seeds and fewer than two seeds cause an error. Pooled means and standard deviations alone cannot recover the paired uncertainty.

The CSV has three rows per comparison. Each reports the arithmetic mean and central 95% percentile bootstrap interval for each condition and for shifted minus in-distribution. Positive ECE differences indicate worse calibration. The same sampled seed indices are used on both sides and across metrics. These intervals describe training-seed variability conditional on the fixed evaluation cohorts. They do not quantify patient sampling uncertainty. With few seeds the intervals can be coarse or degenerate. No pooling across models is performed.

The test builds synthetic result files in a temporary directory and runs the CLI. Its constant AUROC change of -0.10 should give both interval endpoints at -0.10 even when the records are reordered.

```sh
python -m unittest discover -s tests/core -p 'test_rq3_main_table.py' -v
```

The manifest layout is provisional until the shift runner and the RQ3 result grid are available. No clinical estimates are included.
