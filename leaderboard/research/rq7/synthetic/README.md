# RQ7 synthetic integration checks

These files record a smoke test on 100 generated patients. The inputs have
no designed association with the labels. Do not use the scores to compare
clinical models or estimate performance on MIMIC-IV.

The run used PyHealth commit `a11df8934b4960a1974b5a4fbf41e6c5367d5818`
on CPU with Python 3.12.15, PyTorch 2.16.0, Polars 2.2.0, NumPy 2.5.5,
scikit-learn 1.10.0 and litdata 0.2.76. From that checkout with PyHealth
installed in editable mode, run

```bash
python examples/rq7_windows.py --output ../.phrun
```

Each task uses one epoch of RNN_V2 (GRU) on 60/20/20 patient splits
with seeds 42, 1337 and 2024. The three aggregate files are under
`../.phrun/synthetic/<task>/rnn_v2/result.json`. The version field
records the source revision used for the run.
