pyhealth.metrics.report_generation
==================================

Metrics for radiology report generation, as used by Boag et al., "Baselines for
Chest X-Ray Report Generation" (`PMLR 116:126-140
<https://proceedings.mlr.press/v116/boag20a.html>`_):

- language quality: corpus BLEU-1 to BLEU-4 (:func:`bleu_scores`) and CIDEr-D
  (:func:`cider_d`), matching ``pycocoevalcap``;
- clinical accuracy: generated and reference reports are labeled for the 14
  CheXpert observations and compared with macro-averaged accuracy, precision,
  recall and F1 (:func:`clinical_efficacy`).

:class:`CheXpertKeywordLabeler` is a dependency-free, rule-based approximation
of the CheXpert labeler (mention phrases, negation and uncertainty rules,
aggregation). Labels from CheXpert or CheXbert can be passed to
:func:`clinical_efficacy` instead.

.. code-block:: python

    from pyhealth.metrics import (
        CheXpertKeywordLabeler, bleu_scores, cider_d, clinical_efficacy,
    )

    labeler = CheXpertKeywordLabeler()
    scores = {
        **bleu_scores(references, generated),
        "cider": cider_d(references, generated),
        **clinical_efficacy(labeler(references), labeler(generated)),
    }

.. currentmodule:: pyhealth.metrics.report_generation

.. autofunction:: bleu_scores

.. autofunction:: cider_d

.. autoclass:: CheXpertKeywordLabeler
    :members:
    :special-members: __call__

.. autofunction:: clinical_efficacy

.. autofunction:: binarize_labels

.. autodata:: CHEXPERT_LABELS
