pyhealth.tasks.SleepQAExtractiveQA
==================================

Extractive question answering on :class:`~pyhealth.datasets.SleepQADataset`,
with an optional context window and the SQuAD-style and original-paper
EM/F1 metrics.

.. autoclass:: pyhealth.tasks.sleepqa_extractive_qa.SleepQAExtractiveQA
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.tasks.sleepqa_extractive_qa.apply_context_window

.. autofunction:: pyhealth.tasks.sleepqa_extractive_qa.evaluate_extractive_qa

.. autofunction:: pyhealth.tasks.sleepqa_extractive_qa.normalize_answer

.. autofunction:: pyhealth.tasks.sleepqa_extractive_qa.exact_match

.. autofunction:: pyhealth.tasks.sleepqa_extractive_qa.token_f1

.. autofunction:: pyhealth.tasks.sleepqa_extractive_qa.paper_f1
