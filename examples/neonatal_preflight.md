# Local neonatal coverage preflight

Run from the checkout root with Python 3.12. Only an authorized holder may prepare and inspect a local extract. Keep inputs, review decisions and all counts inside the approved environment. Never publish small cells. This example has been tested on invented CSVs only. Set `EXTRACT` to the local extract directory and `REVIEW` to the independently prepared review file when available.

```sh
python -B examples/neonatal_preflight.py "$EXTRACT"
```

This first command stops after structural checks and candidate counts (exit 1, null coverage). No chart value, STOPPED flag, last observation, ICU exit or admission discharge establishes cessation.

## Export contract

Use a small frozen UTF-8 CSV extract with uppercase filenames and columns. Preserve exact identifiers as strings and times as YYYY-MM-DD HH:MM:SS on one clock. Use one prespecified CareVue NICU stay per infant. Keep every candidate for each selected admission, including earlier uncertain entries and possible restarts. Never select on the presence of follow-up. Required fields are listed in TABLES in the script.

- ADMISSIONS.csv provides unique HADM_ID, SUBJECT_ID, ADMITTIME and DISCHTIME. ICUSTAYS.csv provides the prespecified roster, ICUSTAY_ID, paired keys, DBSOURCE, FIRST_CAREUNIT, LAST_CAREUNIT, INTIME and OUTTIME. Both units must be NICU. Independently verify neonatal eligibility and an uninterrupted NICU segment against transfers. Matching endpoint names alone cannot verify continuity.
- CHARTEVENTS.csv provides ROW_ID, both admission keys, ICUSTAY_ID, ITEMID and CHARTTIME. Candidate 3569 is the blanket and 3570 the light. LABEVENTS.csv provides ROW_ID, both admission keys, ITEMID, CHARTTIME, VALUE, VALUENUM and VALUEUOM. Candidate 50885 is total bilirubin in blood. These leads come from the [MIMIC-III demo dictionaries](https://physionet.org/content/mimiciii-demo/1.4/). Verify local definitions, synonyms and completeness before proceeding. No automatic vocabulary mapping is provided.
- Numeric timestamps passed to the original counter are integer seconds after admission. Lab time represents collection. It does not establish when a result became available.

## Local review gate

Only after independent review, supply a private JSON object. The following example matches the artificial identifiers in the test fixture. Replace the placeholders with lowercase SHA256 digests of the four exact CSV byte streams. A digest binds the review to an extract but does not authenticate a reviewer.

The audit checks each reviewed CSV before and after the scan and also hashes the bytes read by the CSV decoder. A temporary change during parsing can otherwise escape both path checks. The digest includes any UTF-8 BOM and the original line endings. A mismatch stops the audit without releasing coverage. Hashing uses bounded buffers. Parsed rows and audit state can still consume memory. Keep the extract frozen throughout review and execution. These checks do not provide an atomic snapshot across files.

```json
{
  "sha256": {"ADMISSIONS":"...", "ICUSTAYS":"...", "CHARTEVENTS":"...", "LABEVENTS":"..."},
  "verified_index_stays": ["11"],
  "complete_device_history": true,
  "CHARTEVENTS": {"1":"on", "2":"on", "3":"off", "4":"off"},
  "LABEVENTS": {"1":"total_serum", "2":"total_serum"}
}
```

List all verified stay IDs in lexicographic order. Confirm that all relevant starts, interruptions and restarts were assessed throughout each admission. If that cannot be confirmed, stop. Each event map must cover exactly the matched candidate ROW_IDs of that table. Use on or off only for an independently verified device transition at CHARTTIME. Use non_event for verified non-transitions or excluded analytes and unknown for uncertain evidence. Never discard a possible earlier course to obtain a later complete one.

```sh
python -B examples/neonatal_preflight.py "$EXTRACT" --review "$REVIEW"
```

Concurrent devices form one course until the last device turns off. Identical transitions collapse. An unmatched off, repeated on, mixed directions at one tick, uncertain transition, wrong stay or out-of-stay transition excludes the stay from reviewed coverage. A missing final stop remains open. Its start still bounds follow-up for a previous course. An open first course contributes to recorded courses only.

Use total_serum only after confirmation of the analyte, specimen and units. The adapter accepts positive finite matching numeric VALUE and VALUENUM in mg/dL only. No conversion is attempted. It excludes unconfirmed rows and conflicting accepted values at one instant. Verified samples can be collected after ICU exit through discharge. Treatment includes its endpoints. Follow-up excludes cessation, includes hour 72, and ends strictly before restart.

## Interpret locally

The JSON separates candidate rows, exclusions, reviewed counts and the original six coverage counts. Matched event counts precede review. Device transition counts precede stay exclusion. The coverage denominator contains only resolved stays, including those without a confirmed start. Missing counter keys mean zero within a computed stage. Read `stop` with the exit status. Exit 2 means invalid input or review (null coverage). Exit 1 means missing review or no resolved stays (null coverage), or no eligible first course or no paired samples (computed counts). Exit 0 confirms at least one pair. Review disclosure separately. These counts cannot establish rebound, score eligibility or clinical performance.

If only device eligibility remains unresolved and existing classifications stay fixed, the eventual paired count is between B and B + U, where B is `coverage.both_windows` and U is `exclusions.unresolved_device_stays` (use this bound only with computed coverage). Reassess the upper bound if unresolved specimens or timing conflicts could add pairs. For a prespecified minimum K, confirmed coverage suffices when B ≥ K, coverage is insufficient when a defensible upper bound is below K, and feasibility remains open otherwise.

Run the CSV and CLI tests offline in a prepared project test environment.

```sh
python -m pytest -q tests/core/test_neonatal_preflight.py
```
