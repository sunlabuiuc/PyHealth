pyhealth.tasks.planted_signal
=============================

Synthetic EHR tasks with planted ground-truth masks (``single``,
``conjunctive``, ``temporal_order``) for RQ2 (:doc:`../../research/rq2_llm_interpreters`,
`RQ2 spec <https://pyhealth.readthedocs.io/en/latest/research/rq2_llm_interpreters.html>`_).

.. autoclass:: pyhealth.tasks.planted_signal.PlantedSignalTask
   :members:
   :show-inheritance:

.. autofunction:: pyhealth.tasks.planted_signal.generate_planted_signal_ehr
.. autofunction:: pyhealth.tasks.planted_signal.create_planted_signal_dataset
.. autodata:: pyhealth.tasks.planted_signal.PLANTED_SIGNAL_COMPLEXITIES
