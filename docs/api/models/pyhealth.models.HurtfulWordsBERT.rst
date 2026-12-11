pyhealth.models.HurtfulWordsBERT
================================

An ICU mortality classifier for samples from
:class:`~pyhealth.tasks.HurtfulWordsMortalityMIMIC3`. The encoder and task
tokenizer must use the same vocabulary. The classifier concatenates the last
four BERT CLS vectors and the processed acuity vector for each chunk. With
Bio_ClinicalBERT this gives 3,076 features per chunk.

By default, BERT is frozen and remains in evaluation mode during training.
Each chunk inherits its stay's label for binary cross-entropy. Equation 1
aggregates the chunk probabilities into one stay probability. Labeled batches
return ``y_prob``, ``logit``, and ``y_true`` with shape ``(batch, 1)``, plus a
scalar ``loss`` for :class:`~pyhealth.trainer.Trainer`.

Manual check
------------

.. code-block:: bash

    python -m examples.mimic3_hurtful_words_mortality_bert --synthetic

The example loads generated CSVs through ``MIMIC3Dataset`` and uses a local
tokenizer and a tiny frozen BERT in synthetic mode. It prints validation
AUPRC and held-out metrics for three head configurations, then reuses the
selected configuration across the masking arms.

Source: `Hurtful Words, Zhang et al. (2020) <https://arxiv.org/abs/2003.11515>`_.

API Reference
-------------

.. autoclass:: pyhealth.models.HurtfulWordsBERT
    :members:
    :show-inheritance:
