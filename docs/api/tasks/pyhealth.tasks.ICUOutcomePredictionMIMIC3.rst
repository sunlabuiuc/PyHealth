pyhealth.tasks.ICUOutcomePredictionMIMIC3
=========================================

The clinical tasks of Oh et al. (2019), `Relaxed Parameter Sharing: Effectively
Modeling Time-Varying Relationships in Clinical Time-Series
<https://proceedings.mlr.press/v106/oh19a.html>`_ (MLHC 2019), on
:class:`~pyhealth.datasets.MIMIC3ICUDataset`: predict acute respiratory failure
(ARF), shock or in-hospital mortality of an adult ICU stay from its first 48
hours. The inputs are the 17 physiological variables of the MIMIC-III
benchmark, binned hourly with carry-forward imputation, one-hot encoded
categories and missingness masks (the benchmark's 48 x 76 representation). The
``outcome``, ``window_hours``, ``variables`` and ``time_feature`` options give
the label, prediction-window, feature-set and LSTM+t / LSTM+TE ablations.
Train it with :class:`~pyhealth.models.MixLSTM`.

API Reference
-------------

.. autoclass:: pyhealth.tasks.ICUOutcomePredictionMIMIC3
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.tasks.sinusoidal_time_encoding

.. autodata:: pyhealth.tasks.icu_outcome_prediction_mimic3.BENCHMARK_VARIABLES
    :annotation:

.. autodata:: pyhealth.tasks.icu_outcome_prediction_mimic3.BENCHMARK_ITEMIDS
    :annotation:
