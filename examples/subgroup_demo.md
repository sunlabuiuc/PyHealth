# Four synthetic binary evaluations

From the repository root with the project's dependencies already available, use a new output directory.

```sh
python -m examples.subgroup_demo --output subgroup-smoke
python -m pytest -q --doctest-modules tests/core/test_benchmark_subgroups.py tests/core/test_subgroup_*.py pyhealth/benchmarks/subgroup*.py
```

The driver calls subgroup_row, subgroup_scores and with_sex_auroc_gap using ordinary package imports. The example constructs PyHealth Patient objects with Polars tables so that get_events reads namespaced fields through the library’s own event parser. Scores and binary outcomes are fixed fixtures. No dataset loader, training or clinical threshold selection is involved.

| Endpoint | Index | Recorded categories besides age and recorded gender |
|---|---|---|
| YAIBMortalityMIMIC3 | ICU start plus 24 hours | admission ethnicity |
| YAIBMortalityMIMIC4 | ICU start plus 24 hours | admission race |
| YAIBMortalityEICU | stay-relative hour 24 | patient ethnicity |
| ReadmissionPredictionOMOP | current visit discharge | person race and ethnicity concepts |

The source-specific sex label is a proxy derived from recorded gender. All concept numbers and category maps in this example are artificial. Never reuse these maps on clinical data. A field with no trusted visibility time or one recorded after the index is masked. A field visible exactly at the index is eligible. Data availability must be established separately in any production pipeline.

Each fixture has 11 keyed endpoints. Join predictions in reversed order by patient_id, stay_id and as_of before applying one Boolean outcome mask to both sides. One padded endpoint has no label or prediction. Among ten eligible observations, four are in each named sex group and two remain unknown. Each named group has two distinct patients in each class. The example permits at most 20% unknown and requires two distinct patients per class per named group. These choices only exercise the boundaries. Actual reporting also needs independent disclosure review.

Inspect the per-seed synthetic_subgroups under metadata.seeds. A missing attribute retains its unknown count and null scores. Ineligible sex comparisons yield null per seed and suppress the top-level gap. A genuine gap of zero remains numeric. The two synthetic runs have AUROC ranges 0.5 and 1, so metrics.sex_auroc_gap has mean 0.75 and population std 0.25. The thresholds 0.3 and 0.8 exercise threshold-dependent metrics. AUROC uses the raw ranking.

The driver creates only *.synthetic.json in a new directory and refuses reuse. Never rename these files for publication. The example uses synthetic-only versions and saves group summaries that would need separate privacy controls outside the fixture. For actual experiments, pass one freshly computed Result and its aligned seed inputs to with_sex_auroc_gap before the normal ModelBenchmark writer. Preserve the real model version, check the same group mapping and split plan across models, and use a separate output root to avoid stale cache hits. For each seed, report the minimum AUROC among eligible groups as metrics.worst_auc__sex (higher is better) and the range as metrics.sex_auroc_gap (lower is better). The two minimum AUROCs are 0.5 and 0.0, giving mean 0.25 and population standard deviation 0.25. Missing support suppresses both summaries. Downstream acceptance is unverified.


## Input times and keys

Use the actual availability time of each version of each field. Leave an unverified time missing. Pass ICU encounter keys on the integer domain used by the YAIB tasks. Preserve leading zeros on patient IDs and OMOP visit IDs. Resolve duplicate source events upstream. Keep the grouping information outside predictor inputs.

For synthetic ICU records the native tasks can put a measurement at 24 hours and 30 minutes into bin 24. The separate grouping step excludes a field that first becomes available then. This check says nothing about the timing of the model features themselves. Confirm the raw feature cutoff, category definitions and source clocks before interpreting group comparisons.

The regression test writes fixtures inside a temporary directory to check the native result reader, both subgroup statistics and rejection of a stale model version. It does not register a run.
