pyhealth.models.MedPatch
========================

MedPatch: confidence-guided multi-stage fusion of EHR time series, chest
X-rays, radiology reports and discharge notes, any of which may be missing
(`Al Jorf and Shamout, MLHC 2025 <https://arxiv.org/abs/2508.09182>`_;
`official code <https://github.com/nyuad-cai/MedPatch>`_). Training has four
stages, each set with :meth:`~pyhealth.models.MedPatch.set_stage` and run
with :class:`~pyhealth.trainer.Trainer`, except calibration
(:meth:`~pyhealth.models.MedPatch.calibrate`). See
:class:`~pyhealth.tasks.MedPatchMortalityMIMIC4`,
:class:`~pyhealth.tasks.MedPatchPhenotypingMIMIC4` and
``examples/medpatch_mimic4.py``.

Method and implementation
-------------------------

Each modality is encoded into tokens; a per-token, per-class confidence then
decides which tokens each fusion branch sees.

.. list-table::
   :header-rows: 1
   :widths: 30 45 25

   * - Component (paper section)
     - What it does
     - Implemented in
   * - Encoders (3.1)
     - One-layer LSTM over the EHR time steps; ViT over the chest X-ray;
       frozen BERT over each note, split into 512-token chunks averaged per
       position. Each modality has its own prediction head.
     - ``MedPatch._encode``, ``MedPatch._encode_notes``,
       :class:`~pyhealth.models.medpatch.ViTTokens`
   * - Token confidence (3.2)
     - A linear predictor gives every token a logit per class; a learned
       temperature per position and class scales it; confidence is
       ``max(sigmoid, 1 - sigmoid)``.
     - ``MedPatch._confidence_logits``
   * - Calibration (3.2)
     - Fits the temperatures on validation data, keeping the epoch with the
       lowest expected calibration error.
     - :meth:`~pyhealth.models.MedPatch.calibrate`
   * - Joint module (3.3)
     - Splits each modality's tokens at ``confidence_threshold`` (0.75),
       average-pools and projects each group, and concatenates the groups of
       all modalities into a high- and a low-confidence classifier.
     - ``MedPatch._joint``
   * - Missingness module (3.4)
     - A classifier over the 0/1 vector of present modalities.
     - ``MedPatch.forward``
   * - Late module (3.5)
     - Softmax-weighted sum of the unimodal, missingness, low- and
       high-confidence logits, over the modalities present.
     - ``MedPatch.forward``
   * - Loss and stages (3.5)
     - Unimodal, confidence and fusion stages; the fusion loss is a
       softmax-weighted sum of the high, low and late losses.
     - :meth:`~pyhealth.models.MedPatch.set_stage`, ``MedPatch.forward``

API
---

.. autoclass:: pyhealth.models.MedPatch
    :members: set_stage, calibrate, forward
    :show-inheritance:

.. autoclass:: pyhealth.models.medpatch.ViTTokens
    :show-inheritance:
