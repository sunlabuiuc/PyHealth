pyhealth.models.T3A
===================================

T3A, test-time classifier adjustment (Iwasawa and Matsuo, NeurIPS 2021) for a
classifier on dense features, such as embeddings from a frozen EEG foundation
model. The model trains like any PyHealth classifier. After training,
``enable_adaptation()`` makes each test batch rebuild the output layer's class
templates from the test data's own features, with the model's predictions as
pseudo-labels, keeping the ``filter_k`` most confident examples per class. No
weight is updated during adaptation. See
``examples/sleepedf_sleep_staging_t3a.py`` for sleep staging on Sleep-EDF with
frozen TFM-Tokenizer features, following Lee, Pradeepkumar and Sun,
`Test-Time Adaptation for EEG Foundation Models <https://arxiv.org/abs/2604.16926>`_
(MLHC 2026).

.. autoclass:: pyhealth.models.T3A
    :members:
    :undoc-members:
    :show-inheritance:
