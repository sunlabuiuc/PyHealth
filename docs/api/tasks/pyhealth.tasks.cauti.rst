CAUTI Proxy Prediction on MIMIC-IV (RQ7)
=======================================

.. autoclass:: pyhealth.tasks.CAUTIPredictionMIMIC4
   :members:

This is a research-only label proxy for documented catheter-associated
infection, not a diagnostic or clinical decision rule. It uses the public
MIMIC-IV v2.2 data dictionaries and applies a common cohort, index, and
label to the jagged, dense, tabular, and events task views.

Cohort and protocol
-------------------

* Adults, first documented Foley procedure in the first eligible ICU stay
  of a hospital admission. Require a positive duration interval with
  procedureevents itemid 229351, as listed in the
  `MIMIC-IV Demo d_items dictionary <https://physionet.org/files/mimic-iv-demo/2.2/icu/d_items.csv.gz>`_.
  Rewritten/cancelled or malformed intervals are excluded; only overlapping
  or abutting intervals merge. Gaps are not imputed.
* Index: 24 hours after the start of the first procedure interval, with the
  Foley still documented at index. Require ICU and hospital follow-up until
  index plus 48 hours for both labels. This restricts the estimand to longer
  stays; it does not treat death or discharge as a negative outcome.
* The positive label requires the first timed urine culture sample after
  index and at or before index+48 hours; 48 elapsed hours of a documented
  Foley interval at collection; present or removed at most the prior
  calendar day; and same-admission diagnosis coding for an indwelling
  urinary catheter infection (ICD-9-CM 99664 or ICD-10-CM T83511A/T8351XA).
  The diagnosis codes are confirmed in the
  `MIMIC-IV Demo ICD dictionary <https://physionet.org/files/mimic-iv-demo/2.2/hosp/d_icd_diagnoses.csv.gz>`_.
  The timestamp is the collection time, not the diagnosis billing time.
* Culture specimens are grouped by micro_specimen_id (deduplicating
  antimicrobial-susceptibility rows), restricted to urine culture,
  with one or two distinct nonempty organism names. Known mixed-flora,
  yeast/fungal, contaminated or uncertain reports are not used as
  positives. Date-only or contradictory relevant positive records,
  earlier positive cultures and discordant code/culture evidence cause
  exclusions instead of a silently negative label.
* A negative means no **documented proxy event** in the window, not
  microbiological or clinical proof of no infection; culture testing
  intensity and coding practices may affect the task. A later timed
  qualifying event can yield a negative in the earlier horizon.
  Missing admission linkage is not imputed.

Input features and leakage
--------------------------

Observation is the half-open 24-hour interval from insertion to index.
The five laboratory features (creatinine, urea nitrogen, white blood cells,
sodium, potassium) use a fixed hourly grid and median within hour; both
measurement and store times must precede index, in the same admission, with
matching units. Missing labs stay NaN until the selected view's training-only
processor imputes them. Age and recorded sex form the static record. The
events view supplies the same measured lab values as coded events and age
as birth time; like the existing YAIB events view it does not encode all
static demographics. Assess pretrained-tokenizer coverage before claiming
comparability of a foundation model. No culture, diagnostic billing code,
future procedure duration, or post-index lab is an input. Use patient-level
splits and seed 42, 1337, 2024. Do not fit imputation on held-out patients.

Interpretation
--------------

The `CDC NHSN 2026 UTI surveillance definition <https://www.cdc.gov/nhsn/pdfs/checklists/2026-NHSN-Urinary-Tract-Infection-UTI-Checklist.pdf>`_
requires specific symptoms, device calendar-day criteria, quantitative
bacterial culture evidence, and surveillance timing/attribution procedures.
This proxy does not implement those requirements: MIMIC microbiology rows
represent specimen/organism/susceptibility reports and the default PyHealth
loader does not provide validated quantitative colony counts or symptoms.
We use 48 elapsed hours rather than NHSN consecutive calendar days, and
do not adjudicate device attribution, polymicrobial reports, species,
asymptomatic bacteriuria, or bacteremia. Even named isolates plus a
specific billing code are not a clinically validated diagnosis. This
conservative benchmark definition needs further clinical review before any
use beyond methodological research.

Sources: `MIMIC-IV procedureevents <https://mimic.mit.edu/docs/iv/modules/icu/procedureevents.html>`_,
`microbiologyevents <https://mimic.mit.edu/docs/iv/modules/hosp/microbiologyevents.html>`_,
and `labevents <https://mimic.mit.edu/docs/iv/modules/hosp/labevents.html>`_.
Use only public demo/synthetic data or the researcher's own authorized
credentialed data. Do not share patient records or patient-level outputs.

Reproduction
------------

The task-views API in PR #1590 is a prerequisite for processing samples
into model inputs. Before that API is available on master, the test suite
still exercises cohort selection, labeling, leakage prevention, and
declared view schemas; only the test that instantiates the four views is
explicitly skipped. The full test suite and the following example commands
require #1590 to exercise every view with generated MIMIC-format rows
on CPU (not actual clinical records):

.. code-block:: bash

   python -m unittest -v tests.core.test_cauti
   python examples/clinical_tasks/cauti_mimic4.py --output-dir /tmp/cauti-demo
   python examples/clinical_tasks/cauti_mimic4.py --output-dir /tmp/cauti-demo --verify-views-only

The three-seed aggregate-only synthetic smoke outputs are separated in
`leaderboard/research/rq7/synthetic_mimic4/cauti/logistic_regression/`.
Use the runner's ``--mimic-root`` flag only for your own local, authorized
copy; the complete RQ7 model comparison and clinical validation remain
future work.
