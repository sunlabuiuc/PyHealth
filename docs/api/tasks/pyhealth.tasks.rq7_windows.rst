RQ7 prediction windows
======================

These research tasks share a cohort definition across model views. The
timing and surrogate endpoints below are proposals for
:doc:`RQ7 <../../research/rq7_clinical_tasks>`. They require clinical review
before estimating performance.

Timing and follow-up
--------------------

At landmark ``t``, use measurements in ``[t - lookback, t)`` whose storage
time is known and strictly before ``t``. Average observed values per channel
in equal-width time bins. Empty cells remain missing and a landmark with
no usable measurements is dropped. Fit processors on the training split.
Use ``PatientSplit`` to keep all landmarks for each patient together.

The first recorded outcome must occur in ``(t + lead, t + lead + horizon]``
and within observed follow-up. A first event at or before the left edge
excludes the landmark, even if a repeat event falls inside the window.
A negative needs follow-up through the right edge. An observed positive
can be used with shorter follow-up. The history is limited to the extract.

DKA-coded admission
-------------------

``DKAPredictionMIMIC4.windowed()`` keeps the original constructor available.
For each live discharge, use 30 days of labs in daily bins to predict a
first DKA-coded hospital admission within 90 days. Use the existing task's
ICD-9 and ICD-10 code sets. Each channel uses one lab item ID. Linked
results dated before the start of their own admission are dropped.
Unlinked labs can contribute if both timestamps pass the window checks.

The admission date is a proxy. The
`diagnosis codes <https://mimic.mit.edu/docs/iv/modules/hosp/diagnoses_icd.html>`_
do not establish onset time. The last recorded hospital encounter must
reach the horizon for controls. This selects patients with further
hospital contact and cannot establish continuous observation or exclude
care elsewhere. The cohort is not restricted to patients with diabetes.

ICU events during hospitalization
---------------------------------

Use one prediction six hours after each ICU admission. The default two-hour
lead and six-hour horizon place the outcome in hours ``(8, 14]`` after ICU
entry. Follow-up ends at ICU exit. Both tasks require a matching admission
and ICU stay for the first event. Earlier procedures count across stays.
Use ``starttime`` of ``FinishedRunning`` records in
`procedureevents <https://mimic.mit.edu/docs/iv/modules/icu/procedureevents.html>`_.

* **Cardiac arrest** uses item 225466. This captures ICU-documented events
  only. Ward arrests, undocumented events and delays in charting can lead
  to missed or mistimed outcomes.
* **Unplanned intubation** requires a first intubation (224385) with
  locally adjudicated ``intent=unplanned``. Generic intubation carries no
  reliable intent. Items 225468 and 225477 describe unplanned extubation.
  Exclude a first planned, conflicting or unknown intubation in the target
  window and any earlier intubation. This excludes reintubations.

Inputs are hourly means of heart rate, respiratory rate, oxygen saturation,
arterial mean pressure, lactate, bicarbonate, creatinine and glucose. When
`MIMIC-IV-Note <https://physionet.org/content/mimic-iv-note/2.2/>`_ is loaded,
also average per-report mention flags for edema, effusion and consolidation
in the admission's available radiology reports. These simple text features
include negated mentions. No discharge summaries or raw text enter samples.

Checking a local extract
------------------------

Use a separate approved cache for each extract or review revision. From
an editable checkout, the following command checks the
`MIMIC-IV Demo v2.2 <https://physionet.org/content/mimic-iv-demo/2.2/>`_
and one DKA training batch. Supply the directory containing ``hosp/`` and
``icu/``. The example adds ``storetime`` to the chart table configuration.

.. code-block:: bash

    python examples/rq7_mimic4_audit.py --root /data/demo --cache /private/rq7 --check-dka

The 100-patient demo yielded 119 eligible DKA landmarks (one positive),
134 cardiac arrest landmarks (zero positives), and 121 eligible intubation
controls. There were zero completed arrest records and 17 generic intubation
records. No intent labels or notes were available. The audit explicitly
fills unknown intent for counting only. These counts check extraction.
They cannot validate positive ICU labels or estimate model performance.

For a local review, check a sample of candidate events and controls against
the chart, including occurrence, timing and whether intubation was planned.
Keep ambiguous intent unknown. Keep all record-level material local. Use a
copy of the full procedure table with an extra ``intent`` column. Match reviews
by subject, admission, stay, order, item and start time. Require a unique
review per key and preserve unmatched rows. Never filter the table down to
reviewed positives. Pass ``--reviewed-procedures icu/procedureevents_reviewed.csv.gz``
and, if available, ``--notes /data/notes`` to the audit on a small extract.
The training task requires the extra field. Check both classes in every
split before interpreting metrics.

Views and synthetic benchmark
-----------------------------

Current master supports ``view="jagged"``. With the
`task views change <https://github.com/sunlabuiuc/PyHealth/pull/1590>`_,
use ``model=RNN_V2``, ``model=RNN``, ``model=XGBoostModel`` or ``model=CLMBR``
to select jagged, dense, tabular or event processing of the same series.
The default event codes use the local ``RQ7/`` namespace. Map them to the
chosen vocabulary before using pretrained weights. CLMBR needs numeric
value ranges for these observations. Check token coverage as a code-only
vocabulary can silently discard every observation.

.. code-block:: bash

    python -m pytest tests/core/test_rq7_windows.py tests/core/test_mimic4_dka.py
    python examples/rq7_windows.py --output /tmp/rq7

The second command generates 100 synthetic patients and runs one GRU
epoch per task with 60/20/20 patient splits and seeds 42, 1337 and 2024.
It exports only aggregate benchmark JSON under ``synthetic/``. Inputs have
no designed predictive signal. These runs test integration.

API
---

.. autoclass:: pyhealth.tasks.PredictionWindow
    :members:

.. autoclass:: pyhealth.tasks.WindowedDKAPredictionMIMIC4

.. autoclass:: pyhealth.tasks.InHospitalCardiacArrestMIMIC4

.. autoclass:: pyhealth.tasks.UnplannedIntubationMIMIC4
