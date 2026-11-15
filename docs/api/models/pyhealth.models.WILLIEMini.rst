pyhealth.models.WILLIEMini
==========================

WILLIE-MINI, the smallest variant of WILLIE
(`arXiv:2610.05341 <https://arxiv.org/abs/2610.05341>`_): a frozen DINOv2
ViT-S/14 backbone, a feature pyramid with wound-aware cross-scale attention, a
mixture-of-experts wound-type classifier and a FiLM-conditioned segmentation
decoder. Localization boxes are derived from the predicted mask through
connected components (:func:`~pyhealth.models.willie_mini.mask_to_boxes`)
instead of a trained detector.

The attribute names match the original implementation, so the released
checkpoints (`QianGroup/willie-weights
<https://huggingface.co/QianGroup/willie-weights>`_) load with
:meth:`~pyhealth.models.WILLIEMini.load_original_checkpoint`. The metric
helpers reproduce the paper's evaluation; note that its "AP@0.5" is
``precision * recall`` of mask-derived boxes, not COCO AP.

.. autoclass:: pyhealth.models.WILLIEMini
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.WILLIEConfig
    :members:
    :undoc-members:

.. autofunction:: pyhealth.models.willie_mini.mask_to_boxes

.. autofunction:: pyhealth.models.willie_mini.ap50_single

.. autofunction:: pyhealth.models.willie_mini.dice_score

.. autofunction:: pyhealth.models.willie_mini.localization_ap50
