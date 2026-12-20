# RQ2 Aggregate Results: StageNet Attribution & Cost Benchmark (BTY-85)

Aggregate `result.json` outputs produced by `StageNetAttributionBenchmark`
(`pyhealth/benchmarks/stagenet_attribution.py`) for step 2 of RQ2
(`docs/research/rq2_llm_interpreters.rst`).

Each `result.json` scores all 11 StageNet-compatible attribution methods in
`pyhealth.interpret.methods` (`random`, `ig`, `deeplift`, `gim`, `ig_gim`,
`shap`, `lime`, `avg_ensemble`, `crh_ensemble`, `var_ensemble`, and
`llm_agent`) using `evaluate_attribution` (`comprehensiveness` and
`sufficiency` at `1%`, `5%`, `10%`, `20%`, and `50%`) across 3 `PatientSplit`
seeds (`42, 1337, 2024`), and records LLM call counts, token usage, and
wall-clock time.

- **Implementation commit**: `a3fd3b5b1f060b092f33e3672cf2fa5fca7188f8`

## Committed Credential-Free Aggregate Results

- `synthetic_stagenet/mortality_stagenet/stagenet/result.json`: 80-patient
  multi-visit StageNet synthetic mortality cohort (`70 / 15 / 15`
  `PatientSplit`, processors fitted strictly on each seed's training split;
  StageNet test `ROC-AUC = 1.0000 ± 0.0000`, `PR-AUC = 1.0000 ± 0.0000`).
- `mimic4_demo/mortality_stagenet/stagenet/result.json`: end-to-end smoke
  run on `test-resources/core/mimic4demo` (`MIMIC4EHRDataset` +
  `MortalityPredictionStageNetMIMIC4`, 5 eligible adult patients split
  `3 / 1 / 1` per seed; pipeline verification only, sample size too small
  for statistical comparison).

> **Note on `llm_agent` in committed `result.json` files:** Both committed
> credential-free runs use `--llm-backend stub`
> (`metadata.protocol.agent_llm_kind = "scripted_probing_stub"`), a
> deterministic offline tool-probing policy (`make_scripted_probing_llm`)
> that exercises `read_gradients`, `call_interpreter`, and `perturb_inputs`
> without API keys rather than evaluating live language-model reasoning.

## Reproduce

1. **Synthetic StageNet 3-seed benchmark (no credentials required):**

```bash
python examples/interpretability/rq2_stagenet_attribution_benchmark.py \
  --synthetic \
  --n-patients 80 \
  --epochs 8 \
  --ig-steps 16 \
  --shap-background-samples 12 \
  --shap-max-coalitions 64 \
  --lime-n-samples 64 \
  --device cpu
```

2. **Built-in `mimic4demo` pipeline verification:**

```bash
python examples/interpretability/rq2_stagenet_attribution_benchmark.py \
  --mimic4-root test-resources/core/mimic4demo \
  --epochs 4 \
  --ig-steps 16 \
  --shap-background-samples 8 \
  --shap-max-coalitions 64 \
  --lime-n-samples 64 \
  --device cpu
```

3. **Full credentialed MIMIC-IV v2.2 with a local loopback LLM (e.g. vLLM / Ollama):**

```bash
python examples/interpretability/rq2_stagenet_attribution_benchmark.py \
  --mimic4-root /path/to/mimiciv/2.2 \
  --embedding-dim 128 \
  --chunk-size 128 \
  --epochs 10 \
  --llm-backend openai \
  --llm-base-url http://127.0.0.1:8000/v1 \
  --llm-model Qwen/Qwen2.5-Coder-32B-Instruct \
  --device cuda:0
```

Only aggregate `result.json` summaries are committed: zero patient IDs,
admission IDs, splits, checkpoints, or per-sample predictions are written.
