pyhealth.models.CEHRGPT
===================================

CEHR-GPT: a GPT model of OMOP patient timelines that generates synthetic
patients (`Pang et al., 2024 <https://arxiv.org/abs/2402.04400>`_). Train it on
:class:`~pyhealth.tasks.CEHRGPTTimelineOMOP`, sample timelines with
:meth:`~pyhealth.models.CEHRGPT.generate`, and decode them with
:func:`~pyhealth.tasks.cehrgpt_omop.decode_cehrgpt_timeline`.

.. autoclass:: pyhealth.models.CEHRGPT
    :members:
    :undoc-members:
    :show-inheritance:
