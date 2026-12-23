# Native task coverage on synthetic patients

Use a checkout with the #1925 task_vocabulary_coverage adapter and PyHealth dependencies. From the repository root run

```sh
python -B -m examples.task_coverage_native --seeds 1 2 --fractions 0.5 1.0
python -B -m pytest -q tests/core/test_task_coverage.py tests/core/test_task_coverage_native.py
```

The first command builds six synthetic PyHealth Patient tables in memory. BenchmarkEHRShot uses the guo_icu table layout. Its dummy outcomes only create prediction occasions. EHRFoundationModelTask constructs the FM event view. The adapter matches native samples in order to distinct prediction timestamps and checks the split table against the supplied patient membership. An event at the prediction time is included. A later event is excluded. Earlier history is counted again when it is visible at a second prediction for the same patient. Times use naive datetimes represented exactly as integer microseconds relative to a common origin. The code projects only membership, cutoff and structured events for the in-memory audit.

To reuse the example with another compatible synthetic fixture, call `sweep(patients, config, seeds, fractions)` from examples.task_coverage_native. Supply native Patient objects with the same string-valued table schemas, one split row per patient and one or more distinct prediction times. The config has the split, units and two dictionary fields described below. The adapter assumes this specific task's sample order and cutoff convention. Validate those independently before adapting a different task.

Read the task name once at the top level. Each runs entry identifies its seed and fraction and nests the two tokenizers under each partition. The text-only entry illustrates an unavailable mapping. Each across_seeds entry reports the number of available lookups and the number of defined values per rate. Means weight seeds equally. The std field uses the population denominator n, as in the native benchmark. Sample SD uses n−1 and is null for a single seed. An incomplete rate panel yields null mean and SD. Fixed validation and test partitions are repeated for auditability. Their repeated values do not represent independent observations.

For the first half-size training draw there are three windows and seven occurrences. CLMBR maps five and HFEHR maps six. Both confirm five after unit checks. This is a deterministic synthetic vocabulary check. No clinical performance is measured.

## Optional single-draw command with preassembled windows

Run from a checkout with the task_vocabulary_coverage adapter and PyHealth dependencies. This example uses synthetic data only. It neither loads a checkpoint nor fits any processors.

```sh
python -B -m examples.task_coverage --demo --seed 1 --fraction 0.5
python -B -m pytest -q tests/core/test_task_coverage.py
```

Omit `--demo` to read a single synthetic JSON object from standard input. A local generator can pipe it directly. Use the in-memory `demo()` function as the schema example. Keep input out of command arguments, files and logs. The program emits one aggregate JSON document. Keep source revisions, task definition and dictionary provenance in the caller's authorized record. The command does not authenticate the supplied split or artifacts.

- `split` supplies nonempty train, validation and test arrays of canonical patient strings. They must be disjoint, duplicate-free and account for exactly the patients observed across all windows.
- `windows` contains one record per unique (patient, cutoff), with only patient, cutoff and events. Use integer ticks from one origin. Each event is a four-element array of tick, canonical code, string value or null, and unit string or null. Events may tie and must be ordered at or before the cutoff. Establish availability, common units and value normalization upstream. Even windows outside the training draw are checked. Repeated observations count once per occurrence in each prediction window.
- `clmbr` and `hf` hold fixed native dictionary and tokenizer configuration objects. Use only compatible, independently approved synthetic vocabularies. The example marks hierarchical CLMBR and a text-only comparator unavailable. Invalid records fail the entire report. Unsupported mapping, an empty denominator and zero hits have separate meanings.
- PyHealth subsamples sorted training patient keys with a seeded permutation and its native patient-count rule. All windows of a selected patient stay together. Validation and test never change. This example uses a narrow in-memory index exposing the two operations used by the native sampler.

Read distinct coverage as codes with any hit divided by observed distinct codes. Partial codes have both mapped and unmapped occurrences. Event coverage uses all occurrences before model truncation and deduplication. Patient coverage counts patients with any hit among those with events. Each rate is null for its own empty denominator. Assigned and included patients, windows and patients with events remain explicit. The patient reduction does not add observations to event totals.

The preassembled demo uses separate windows without cumulative history and equal numeric endpoints in the two vocabularies. CLMBR excludes the upper endpoint and HFEHR accepts it. Under seed 1 at half training size, both map two of three codes and one of two patients, while mapping three and four of five occurrences respectively. These small aggregates do not provide disclosure control for real data.

## Interpreting unit consistency

The original event, distinct-code and patient rates measure raw token lookup. Neither native lookup takes the observed unit. Supply an optional top-level `units` object mapping each measurement code to one independently agreed unit string shared by the task and both dictionaries. Legacy inputs still run. A dictionary string alone never establishes this agreement.

Read `unit_audit` per available tokenizer and selected partition. It checks numeric observations as parsed by PyHealth, observations carrying a unit, and codes with a contract or dictionary unit. Exact case-sensitive matching only. For each checked occurrence, failures are mutually exclusive in this order.

1. No usable contract. Blank, padded and placeholder strings such as None, null and unknown are unsupported.
2. A declared numerical HFEHR unit or explicit CLMBR numeric unit disagrees with the contract. All declared ranges for the code must agree.
3. The observed unit is missing or blank.
4. The observed unit differs.

The mixed-code count describes multiple nonblank observed units within this partition. With a valid contract, only the exact matches can receive measurement credit. Failures count even when the tokenizer missed. Subtract only blocked raw hits from raw hits. Divide confirmed hits by **all original events**, including ordinary nonmeasurement events. If a contract is unresolved or dictionary declarations conflict, the comparable rate is null for this partition. An empty partition also has a null rate with a separate status. Confirmed hits remain visible. No conversions, code lists, unit strings or individual results are emitted. This diagnostic does not establish clinical equivalence, correct source documentation, or compatibility of the two binning rules.
