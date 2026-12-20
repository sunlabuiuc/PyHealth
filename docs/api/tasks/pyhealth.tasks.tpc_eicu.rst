.. Contributors: Manling Tan, Yining Jin, Xiao Luo
.. NetIDs: manling4, yining34, xiaoluo6
..
.. Paper Title:
.. Temporal Pointwise Convolutional Networks for
.. Length of Stay Prediction in the Intensive Care Unit
..
.. Paper Authors:
.. Emma Rocheteau, Pietro Liò, and Stephanie Hyland (2021)
..
.. Paper URL:
.. https://arxiv.org/abs/2007.09483


Hourly remaining ICU length of stay
===================================

.. automodule:: pyhealth.tasks.tpc_eicu
   :members:
   :show-inheritance:

Implementation status
---------------------

The task implements adult cohort selection, hourly dynamic feature
extraction, admission static features, and hourly remaining-LOS labels.
The observation horizon is capped at 336 hours.

Remaining LOS labels are clamped to a minimum of 0.5 hours
(1/48 day).

Label normalization is controlled by ``normalize_labels``.
The default is ``True``, which preserves YAIB's min-max label
normalization. Set ``normalize_labels=False`` to preserve raw
remaining-LOS labels in hours for MSLE-based models.

Observation removal is controlled by ``missing_rate`` (0.0 to 1.0).
Removal uses one deterministic mask per stay for a given seed and stay
identifier, so repeated training epochs over the same dataset see the same
masked observations. A rate of 0.0 preserves all observed values, while a rate
of 1.0 removes all observed feature cells.

When ``include_decay=True``, decay features are calculated after
observation removal. Observed values reset to 1.0, and unobserved
values decay by a factor of 0.75 per hour.

Missing dynamic values remain NaN in the task output. Forward filling
and normalization are handled by the configured YAIB preprocessing
pipeline.


Usage and validation
--------------------

From a repository checkout in Python 3.12 or 3.13::

    python -m pip install -e . pytest
    python examples/tpc_support/generate_synthetic.py /tmp/tpc_synthetic
    python -m examples.tpc_support.checkpoint --output /tmp/tpc_checkpoint.json
    python -m pytest tests/core/test_tpc_eicu.py -q --durations=5
    python -m pytest tests/core/test_tpc_checkpoint.py -q
    python examples/eicu_hourly_los_lstm.py --synthetic --epochs 2

The synthetic CSV generator produces invented records across five patients.
The committed CSV files in ``examples/tpc_support/synthetic_eicu/``
serve as illustrative examples of the expected eICU data format for
manual inspection. They are not required at runtime. The synthetic
generator creates fresh CSV files for the example and checkpoint scripts.

The checkpoint script validates cohort selection, static values, aggregated
measurements, and remaining-LOS labels against independent numerical
expectations without training a model. The CSV-to-task checkpoint test
is included in the core test suite.

Input and output specification
------------------------------

Load ``lab``, ``vitalperiodic``, ``vitalaperiodic``, ``intakeoutput``,
``respiratorycharting``, and ``nursecharting`` using :class:`~pyhealth.datasets.eICUDataset`.
One sample is produced per eligible stay:

* Adults have known age >=18 and total ICU stay >=5 hours; ``> 89`` maps to 90.
  Unknown age excludes the stay. Unknown sex or invalid height/weight is NaN.
* Static features default to age, sex (male=1, female=0), admission height,
  and weight. Setting ``include_physical_exam_statics=True`` appends the three
  admission-window Glasgow Coma Scale components (``gcs_eyes``, ``gcs_motor``,
  ``gcs_verbal``) from the ``physicalexam`` table within ``[-1440, 300)``
  minutes of ICU admission (closest observation to admission per component,
  strictly before hour 5 to avoid the 24-hour APACHE future leakage dropped by
  Rocheteau et al.); ``eICUDataset`` must include ``"physicalexam"`` in
  ``tables``.
* Dynamic features default to the 48 YAIB features. Passing ``selected_labs``
  (for example from :func:`~pyhealth.tasks.tpc_eicu.select_tpc_eicu_labs`,
  fitted on training ``patient_id`` values to prevent split leakage) replaces
  YAIB's lab features (including lab items in mixed features) with the
  selected eICU ``labname`` series while retaining the 9 non-lab bedside
  features. For H=min(floor(total LOS hours),336), values have shape
  (H, len(DYNAMIC_FEATURES)), with missing values retained as NaN.
* Bin [b,b+1) becomes available at timestamp b+1. At hour 5 the model may
  consume bins 0–4 only.
* Labels at hours 5..H have shape (H-4,1) and equal
  max(0.5, total LOS hours - h). All raw labels are at least
  0.5 hours, including exact-discharge labels. The observation
  horizon is capped; remaining LOS is not capped.
* ``missing_rate`` controls deterministic per-stay removal of observed hourly
  feature cells prior to forward-fill. A rate of 0.0 preserves observations;
  1.0 removes all observed cells.
* ``include_decay=True`` adds decay features matching the dynamic
  feature dimensions. Decay resets to 1.0 upon observation and
  decreases by a factor of 0.75 per unobserved hour.
* Split by ``patient_id`` rather than ``stay_id``, and fit learned processors
  on training patients only. By default, YAIB label processors min-max scale
  training targets. Set ``normalize_labels=False`` to disable label
  normalization and retain raw LOS targets in hours for MSLE-based models.

For models requiring unnormalized LOS targets::

    from pyhealth.tasks import TPCLengthOfStayEICU

    task = TPCLengthOfStayEICU(
        missing_rate=0.1,
        include_decay=True,
        normalize_labels=False,
    )

This task reproduces the hourly remaining-LOS prediction formulation from the
paper using YAIB feature extraction and PyHealth's existing preprocessing
pipeline, rather than re-implementing the TPC model architecture.
