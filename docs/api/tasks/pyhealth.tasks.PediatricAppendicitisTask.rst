pyhealth.tasks.PediatricAppendicitisTask
========================================

Admission-level diagnosis, management and severity prediction tasks on
:class:`~pyhealth.datasets.RegensburgPediatricAppendicitisDataset` across
leakage-screened tabular input tiers (``score_inputs`` and pre-imaging
``clinical_lab`` for all targets, plus ``all_tabular`` and multi-view
ultrasound tensors for post-ultrasound ``management`` and ``severity``).

.. autoclass:: pyhealth.tasks.PediatricAppendicitisTask
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.tasks.MultiViewUltrasoundProcessor
    :members:
    :undoc-members:
    :show-inheritance:
