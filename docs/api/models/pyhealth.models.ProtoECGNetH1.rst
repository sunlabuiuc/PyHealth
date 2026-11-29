pyhealth.models.ProtoECGNetH1
=============================

Paired morphology training extending :class:`pyhealth.models.ProtoECGNet`.
Contributor: Chia Yang Tsai (ct68). Paper: `Sethi et al., MLHC 2025
<https://proceedings.mlr.press/v298/sethi25a.html>`_. Data: `PTB-XL v1.0.3
<https://physionet.org/content/ptb-xl/1.0.3/>`_. Standard model defaults are unchanged.

Training and data
-----------------

Reference settings: unpretrained ResNet18, 52 ordered labels, 18 prototypes/label,
bank ``(936,512,3)``, normalization epsilon ``1e-4``, scale 13, top-5 mean pooling.

.. math::

   L=(L_{orig}(X,y)+L_{orig}(\widetilde X,y))/2
     +\lambda_{cons}\operatorname{mean}[(s(X)-s(\widetilde X))^2].

Both views receive the full original objective and gradients. ``lambda_cons=0``
retains augmentation; 117608 is research-specific. Use training-only statistics.

* Joint: combined clean/noisy forward; classifier frozen, BN trains, dropout off.
* Projection: standard own-bank training projection; ascending unique ECG IDs,
  earliest window for ties. H2 stability-oriented projection is not implemented.
* Classifier: clean weighted BCE plus off-class L1; extractor/prototypes/BN frozen.
  Restart Trainer after changing stages. ``eval()`` gives clean predictions;
  ``loss`` follows the stage, while ``classification_loss`` is BCE alone.

The adapter retains labels, all-zero targets, IDs and folds. Preprocessed inputs
are CPU float32 ``(N,12,1000)`` or ``(N,1,12,1000)``. Real mode uses PTBXLDataset
metadata and filters WFDB float64 before casting, without z-scoring; the general
multilabel task has different defaults.

Gaussian noise is 1% per-lead clean AC RMS (zero on constant leads). SeedSequence
uses stream/ECG ID/epoch, independent of batch order. Share training streams
between arms; separate evaluation streams. Full loader passes advance epochs;
partial/overlapping passes and exact mid-epoch resume are unsupported. Validate
with a separate clean loader. Train/validation/test folds are 1-8/9/10.

Example
-------

.. code-block:: bash

   pip install -e ".[ptbxl]"
   python examples/ecg/ptbxl/ptbxl_multilabel_classification_protoecgnet_h1.py \
       --output-dir /tmp/h1_synthetic_example

The two-arm demo checks matching, freezing, two noise epochs, sources and reload;
toy scores are not effectiveness evidence. For new PTB-XL training add
``--root /data/ptb-xl/1.0.3 --train-limit 128 --validation-limit 64``;
zero limits use all training/fold-9 records. Report eligible-label AUROC/AP,
support and projection coverage. Fold-10 waveforms are excluded before reading.
Short budgets do not reproduce historical training or checkpoint selection.

Sources and persistence
-----------------------

Contributions are signed weight-times-similarity; windows are latent coordinates.
Sources bind IDs/labels/hashes/windows to bank/assignments/features/BN/config.
Refit preserves them; clear stale claims before joint updates, then project again.

Native loads prevalidate H1 metadata/bindings, including recursive loads. This
protects H1 validation failures, not parent/sibling writes or unrelated copy
errors. Bound loads require strict mode and matching bank/feature copy dtypes;
``assign=True`` preserves checkpoint dtypes. Stage/objective/sources persist,
not exact optimizer/loader resume. Trusted reference import verifies saved
patches without repeating global projection. Integrity is not clinical validity.

See :doc:`protoecgnet_h1_validation_history` for retained failures, tolerances and
separate custom-pipeline research results; these are not Trainer example results.

API
---

.. autoclass:: pyhealth.models.ProtoECGNetH1
   :members:
   :show-inheritance:

.. autoclass:: pyhealth.models.protoecgnet_h1.MorphologyPrototypeBranch
   :members:

.. autofunction:: pyhealth.models.protoecgnet_h1.paired_similarity_objective

.. automodule:: pyhealth.models.protoecgnet_h1_data
   :members: create_h1_ptbxl_dataset, make_ecg_noisy_view, PairedECGLoader

.. automodule:: pyhealth.models.protoecgnet_h1_reference
   :members: convert_reference_checkpoint, bind_reconstructed_reference_sources
