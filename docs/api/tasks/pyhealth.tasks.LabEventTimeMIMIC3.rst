pyhealth.tasks.LabEventTimeMIMIC3
================================

Time to a clinical lab record after 24 hours of a MIMIC-III admission.
This task adapts the clinical testing events of Engelhard et al.,
`Neural Conditional Event Time Models
<https://proceedings.mlr.press/v126/engelhard20a.html>`_, to a prospective
prediction setting. It works with :class:`~pyhealth.datasets.MIMIC3Dataset`
and :class:`~pyhealth.models.CET`, which is already implemented in PyHealth.

The default target is the first Lipase record (ITEMID 50956). This means a
recorded clinical test, not pancreatitis onset or an abnormal result.
Admissions discharged by admission + 24 hours, or with a target record from
admission through that landmark, are excluded. Target records outside the
admission-to-discharge interval are ignored. Follow-up runs from the landmark to
the first target record or hospital discharge. An unobserved target is
right-censored, not labeled as an event that can never happen.

Five count features use only non-target lab records for the same HADM_ID
strictly before the landmark. ``lookback_hours=6`` and ``24`` change the
feature history while preserving feature width, cohort, labels, and the
24-hour prediction time. Feature order is available as ``feature_names``.
Split patients before fitting feature scaling, and keep all of a patient's
admissions in one split.

Data and field mapping
----------------------

Source: `MIMIC-III Clinical Database Demo v1.4
<https://physionet.org/content/mimiciii-demo/1.4/>`_. Use a local directory
containing ``ADMISSIONS.csv``, ``LABEVENTS.csv``, and ``D_LABITEMS.csv`` (or
their gzipped forms). ``MIMIC3Dataset`` also loads its default ``PATIENTS``
and ``ICUSTAYS`` tables, so those files must be present even though this
task does not use their values.

* ``admissions``: event timestamp is ADMITTIME; attributes are HADM_ID and
  DISCHTIME.
* ``labevents``: event timestamp is CHARTTIME; attributes are HADM_ID and
  ITEMID. The configured dataset joins the lab dictionary automatically.
* ``features``: five float counts, processed as a dense tensor.
* ``duration``: one-element float list, in hours after the landmark.
* ``event``: one-element float list, observed (1) or right-censored (0).
* ``patient_id`` and ``hadm_id``: retained for grouping and paired comparisons.

Missing timestamps, IDs, and unlinked lab records are ignored. Missing
essential admission fields cause that admission to be omitted. No future
lab records or discharge fields enter the features. Counts are lab rows,
not unique visits or test-order episodes.

Example and validation
----------------------

``examples/mimic3_lipase_event_time_cet.py`` compares 6- and 24-hour histories
using the existing CET model. The default example is a small demonstration;
the demo cohort is selected and does not establish clinical validity or
reproduce the original paper's full MIMIC results.

``tests/core/test_lab_event_time_mimic3.py`` uses only small synthetic
``Patient`` objects, checking censoring, positive times, landmark and
discharge boundaries, missing fields, admission joins, and matched labels
between lookback configurations. It does not download or use demo data.

API reference
-------------

.. autoclass:: pyhealth.tasks.lab_event_time_mimic3.LabEventTimeMIMIC3
    :members:
    :undoc-members:
    :show-inheritance:
