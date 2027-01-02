# BTY-121 · Asthma exacerbations within 90 days

This initial phenotype uses one index per subject. Load MIMIC4Dataset with
ehr_tables=["admissions", "diagnoses_icd", "prescriptions"] and
ed_tables=["edstays", "diagnosis"] from the corresponding linked modules.
Use pyhealth.tasks.asthma.AsthmaExacerbationMIMIC4. Named views require #1590.
Only synthetic fixtures have been tested.

## Cohort and outcome

Index at the first discharge carrying a nonacute asthma code (ICD-9-CM
493 or ICD-10-CM J45 family). Exclude patients with any acute asthma
encounter starting at or before index, including an overlapping stay.
A positive is a new ED visit or hospital admission starting in (index,
index + 90 days] with acute exacerbation or status asthmaticus coded in
any diagnosis position. Diagnosis times are discharge times. Join back
to the correct encounter for arrival time. An ED visit followed by
admission still yields one binary outcome. ICD-9-CM 493.x1/x2 and ICD-10-CM
J45.21/22/31/32/41/42/51/52/901/902 are the proposed acute codes.

A zero means no qualifying encounter recorded here. Care elsewhere, death,
and incomplete 90-day follow-up can produce apparent negatives. Before
research use, confirm observation coverage with the data custodian, evaluate
censoring and compare primary-only coding. Secondary diagnoses may describe
an incidental condition or an exacerbation developing after admission.
Retrospectively assigned codes may be unavailable at discharge in live use.

## Features and evaluation

The 26 weekly bins end at index. Diagnosis rows at index are included.
Prescription start times must precede index. Controller and rescue order
counts are weak exposure proxies. Inpatient orders do not establish fills,
adherence, dose, indication or inhaler technique. Brand names and some
combination products may be missed. Check a prescription ablation and
review the mapping before interpreting associations.

From a configured checkout run
`python -m unittest discover -s tests/core -p test_asthma_rq7.py -v`.
The dense, tabular and event schemas share a cohort. Still needed are
processor integration checks, reconciliation with the BTY-116 window API,
patient-level splits (42, 1337, 2024) and aggregate benchmark result.json
files with the RQ7 metrics and run provenance. Never commit patient records.
