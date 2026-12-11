pyhealth.models.WILLIEMini
==========================

WILLIE-MINI, the smallest variant of WILLIE
(`arXiv:2610.05341 <https://arxiv.org/abs/2610.05341>`_): a frozen DINOv2
ViT-S/14 backbone, a feature pyramid with wound-aware cross-scale attention, a
mixture-of-experts wound-type classifier and a FiLM-conditioned segmentation
decoder. A small objectness head is trained alongside the decoder, but, as in
the paper's evaluation, the reported localization boxes are derived from the
predicted mask through connected components
(:func:`~pyhealth.models.willie_mini.mask_to_boxes`), not read from that head.

The attribute names match the original implementation, so the released
checkpoints (`QianGroup/willie-weights
<https://huggingface.co/QianGroup/willie-weights>`_) load with
:meth:`~pyhealth.models.WILLIEMini.load_original_checkpoint`. The metric
helpers reproduce the paper's evaluation; note that its "AP@0.5" is
``precision * recall`` of mask-derived boxes, not COCO AP.

Unless a ``backbone`` is passed, the DINOv2 backbone is fetched with
``torch.hub.load("facebookresearch/dinov2", ...)``, which downloads and runs
that repository's current code. To pin it, load the backbone yourself (for
example from a fixed revision or a local clone) and pass it as ``backbone``.

Evaluating the released checkpoint
----------------------------------
The real-benchmark accuracy reported in the pull request (87.61% on the
classification test split with the fold-0 checkpoint) comes from loading the
released weights and evaluating them on the test split:

.. code-block:: python

    from pyhealth.datasets import WILLIEDataset, get_dataloader
    from pyhealth.models import WILLIEMini
    from pyhealth.tasks import WILLIEClassification
    from pyhealth.trainer import Trainer

    dataset = WILLIEDataset(root="/path/to/Willie")
    test = dataset.set_task(WILLIEClassification(split="test"))
    model = WILLIEMini(test)
    model.load_original_checkpoint("willie_mini_fold0_best.pt")
    trainer = Trainer(model=model, metrics=["accuracy", "f1_macro"], device="cuda")
    print(trainer.evaluate(get_dataloader(test, batch_size=16)))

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
