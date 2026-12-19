pyhealth.metrics.interpretability
===================================

Interpretability metrics evaluate the faithfulness of feature attribution methods
by measuring how model predictions change when important features are removed or retained.

Evaluator
---------

.. currentmodule:: pyhealth.metrics.interpretability.evaluator

.. autoclass:: Evaluator
   :members:
   :undoc-members:
   :show-inheritance:

Functional API
--------------

.. currentmodule:: pyhealth.metrics.interpretability.evaluator

.. autofunction:: evaluate_attribution

Removal-Based Metrics
---------------------

For binary classifiers, a sample filter can mark class-0 predictions as
``SampleClass.NEGATIVE``. Removal-based metrics then score probability changes
from the class-0 perspective. Each percentage is evaluated independently, so a
percentage's score does not depend on the other requested percentages.

Integer inputs, such as the code ids of ``sequence`` and ``nested_sequence``
fields, are always ablated by setting the removed codes to the padding id 0,
whatever the ``ablation_strategy``; averaging or adding noise to code ids has
no meaning. A sample whose codes would all be removed keeps its first code, so
every sequence has at least one non-padding position. Float inputs use the
chosen strategy (``"zero"``, ``"mean"`` or ``"noise"``). See
``examples/interpretability/comprehensiveness_code_sequences.py``.

Base Class
^^^^^^^^^^

.. currentmodule:: pyhealth.metrics.interpretability.base

.. autoclass:: RemovalBasedMetric
   :members:
   :undoc-members:
   :show-inheritance:

Comprehensiveness
^^^^^^^^^^^^^^^^^

.. currentmodule:: pyhealth.metrics.interpretability.comprehensiveness

.. autoclass:: ComprehensivenessMetric
   :members:
   :undoc-members:
   :show-inheritance:

Sufficiency
^^^^^^^^^^^

.. currentmodule:: pyhealth.metrics.interpretability.sufficiency

.. autoclass:: SufficiencyMetric
   :members:
   :undoc-members:
   :show-inheritance:

Ground-Truth Feature Recovery
-----------------------------

Ground-truth feature recovery and valid-only ERASER faithfulness
(`DeYoung et al., 2020 <https://arxiv.org/abs/1911.03429>`_) aligned with
:class:`~pyhealth.metrics.interpretability.Evaluator`:

- **Ranking**: Tie-aware, padding-safe ``Precision@k``/``Recall@k``/``F1@k``
  with proportional tie-breaking across tied boundary scores
  (``DEFAULT_RECOVERY_KS = (1, 3, 5, 10)``; ``PLANTED_SIGNAL_KS = (1, 2, 3, 5)`` in
  :class:`~pyhealth.benchmarks.PlantedSignalBenchmark`).
- **Faithfulness**: Filters eligible samples via ``sample_filter`` (default
  ``y_prob >= 0.5``), ablates integer code IDs to ``0`` while keeping the first valid
  token if all are removed, computes ``"mean"`` float baselines independently per
  feature coordinate over valid entries, and breaks top-percentage score ties
  uniformly across valid positions so tied or constant attributions do not depend
  on array order.
- **Padding behavior**: Matches unpadded
  :func:`~pyhealth.metrics.interpretability.evaluate_attribution` absent explicit
  validity or valid all-zero step masks, excludes right-padding on ragged batches
  (including ensembles wrapping perturbation explainers), and aggregates optional
  ``last_usage`` / ``token_usage`` token dictionaries exposed by interpreters.

.. currentmodule:: pyhealth.metrics.interpretability.feature_recovery

.. autoclass:: FeatureRecoveryMetric
   :members:

.. autofunction:: evaluate_feature_recovery
.. autofunction:: clean_eval_model
.. autofunction:: precision_at_k
.. autofunction:: recall_at_k
.. autofunction:: f1_at_k

Utility Functions
-----------------

.. currentmodule:: pyhealth.metrics.interpretability.utils

.. autofunction:: get_model_predictions

.. autofunction:: create_validity_mask
