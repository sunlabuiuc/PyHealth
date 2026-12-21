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

- **Implementation commit**: `0e90819172e839cf3f70b38797622e4e35a85136`

## Committed Credential-Free Aggregate Results

- `synthetic_stagenet/mortality_stagenet/stagenet/result.json`: 80-patient
  multi-visit StageNet synthetic mortality cohort (`70 / 15 / 15`
  `PatientSplit`, processors fitted strictly on each seed's training split;
  StageNet test `ROC-AUC = 1.0000 ± 0.0000`, `PR-AUC = 1.0000 ± 0.0000`). The
  synthetic cohort is intentionally separable and serves as an offline pipeline
  check rather than a clinical difficulty benchmark.
- `mimic4_demo/mortality_stagenet/stagenet/result.json`: end-to-end smoke
  run on `test-resources/core/mimic4demo` (`MIMIC4EHRDataset` +
  `MortalityPredictionStageNetMIMIC4`, 5 eligible adult patients split
  `3 / 1 / 1` per seed; flagged `"is_smoke_test": true` in JSON metadata —
  pipeline verification only, sample size too small for statistical comparison).

> **Notes on committed `result.json` metrics:**
> - **`llm_agent` backend:** Both committed credential-free runs use
>   `--llm-backend stub` (`metadata.protocol.agent_llm_kind = "scripted_probing_stub"`),
>   a deterministic offline tool-probing policy (`make_scripted_probing_llm`)
>   that exercises `read_gradients`, `call_interpreter`, and `perturb_inputs`
>   without API keys rather than evaluating live language-model reasoning.
> - **Token counting (`token_count_source`):** Shipped
>   `pyhealth.autoimprove.utils.llm` backends (`OpenAILLM`, `ClaudeLLM`,
>   `GeminiLLM`) do not populate `usage_history`, so real-LLM runs record
>   `token_count_source = "char_div_4_estimate"` unless a custom metering
>   wrapper records `usage_history` (which reports `"provider"`).
> - **Wall-time scope (`wall_time_scope = "interpreter_attribute_only"`):**
>   `wall_time_seconds` and `wall_time_per_sample_seconds` measure **pure
>   `interpreter.attribute(...)` wall time**, excluding the perturbation and
>   ablation forward passes inside `evaluate_attribution`.
> - **Why `ig` and `ig_gim` match on StageNet:** `ig` (`IntegratedGradients`)
>   and `ig_gim` (`IntegratedGradientGIM`) are distinct interpreter classes, but
>   PyHealth's `_GIMSwapContext` (`pyhealth/interpret/methods/gim.py`) only
>   rewrites `MultiHeadedAttention` and `nn.LayerNorm` modules. Because
>   `StageNet` contains neither module type, `ig_gim` produces identical
>   path-integral attributions to `ig` on StageNet while remaining distinct on
>   attention/LayerNorm architectures such as `Transformer`.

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
