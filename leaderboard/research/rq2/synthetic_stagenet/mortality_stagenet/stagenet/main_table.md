# RQ2 Main Table: `synthetic_stagenet` / `mortality_stagenet` (`stagenet`)

- **Seeds:** `[42, 1337, 2024]` | **Percentages:** `[1.0, 5.0, 10.0, 20.0, 50.0]`
- **Predictive StageNet Test Metrics:** `ROC-AUC = 1.0000±0.0000`, `PR-AUC = 1.0000±0.0000`
- **Agent Backend:** `scripted_probing_stub` (`scripted_probing_stub(max_probes=16,use_python=True)`)
- **Shared Checkpoint Verified:** `True` | **Shared Split Verified:** `True`
- **Wall-Time Scope:** `interpreter_attribute_only`

## Faithfulness & Cost

| Method | Comp (higher) | ΔComp vs Full | Suff (lower) | ΔSuff vs Full | LLM Calls | Tokens / Sample | Wall s / Sample |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random Baseline | 0.0356±0.0234 | — | 0.1697±0.0942 | — | 0.0 | 0.0 | 0.0001 |
| Integrated Gradients | 0.2130±0.0839 | — | 0.0007±0.0306 | — | 0.0 | 0.0 | 0.0201 |
| DeepLIFT | 0.2017±0.0906 | — | 0.0143±0.0254 | — | 0.0 | 0.0 | 0.0020 |
| GIM | 0.1347±0.0760 | — | 0.0677±0.0497 | — | 0.0 | 0.0 | 0.0016 |
| IG-GIM | 0.2130±0.0839 | — | 0.0007±0.0306 | — | 0.0 | 0.0 | 0.0180 |
| Kernel SHAP | 0.1502±0.0657 | — | 0.0284±0.0419 | — | 0.0 | 0.0 | 0.0248 |
| LIME | 0.1477±0.0675 | — | 0.0312±0.0418 | — | 0.0 | 0.0 | 0.0265 |
| Avg Ensemble | 0.2051±0.0956 | — | 0.0042±0.0267 | — | 0.0 | 0.0 | 0.0232 |
| CRH Ensemble | 0.2066±0.0889 | — | 0.0066±0.0289 | — | 0.0 | 0.0 | 0.0235 |
| Var Ensemble | 0.1374±0.0503 | — | 0.0667±0.0625 | — | 0.0 | 0.0 | 0.0237 |
| LLM Agent (all tools) | 0.2157±0.0843 | — | -0.0006±0.0302 | — | 60.0 | 12938.5 | 0.5736 |
| LLM Agent (-perturb_inputs) | 0.2151±0.0843 | -0.0005 | -0.0003±0.0304 | +0.0003 | 48.0 | 7648.2 | 0.2946 |
| LLM Agent (-read_gradients) | 0.2154±0.0846 | -0.0003 | -0.0004±0.0304 | +0.0002 | 48.0 | 9451.4 | 0.2580 |
| LLM Agent (-call_interpreter) | 0.2157±0.0843 | +0.0000 | -0.0006±0.0302 | -0.0000 | 48.0 | 9278.6 | 0.1709 |
| LLM Agent (-run_python) | 0.2165±0.0847 | +0.0008 | 0.0017±0.0286 | +0.0023 | 48.0 | 8119.7 | 0.3460 |

## Agent Tool-Usage Audit (Total Calls Across Seeds)

| Variant | Removed Tool | `perturb_inputs` | `read_gradients` | `call_interpreter` | `run_python` |
| --- | --- | ---: | ---: | ---: | ---: |
| LLM Agent (all tools) | none | 36 | 36 | 36 | 36 |
| LLM Agent (-perturb_inputs) | `perturb_inputs` | 0 | 36 | 36 | 36 |
| LLM Agent (-read_gradients) | `read_gradients` | 36 | 0 | 36 | 36 |
| LLM Agent (-call_interpreter) | `call_interpreter` | 36 | 36 | 0 | 36 |
| LLM Agent (-run_python) | `run_python` | 36 | 36 | 36 | 0 |
