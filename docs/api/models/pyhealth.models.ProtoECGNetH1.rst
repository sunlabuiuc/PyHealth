pyhealth.models.ProtoECGNetH1
=============================

Extends :class:`pyhealth.models.ProtoECGNet` with paired morphology consistency.
Contributor: Chia Yang Tsai (ct68). Paper: `Sethi et al., MLHC 2025
<https://proceedings.mlr.press/v298/sethi25a.html>`_. Data: `PTB-XL v1.0.3
<https://physionet.org/content/ptb-xl/1.0.3/>`_. Standard defaults are unchanged.

Usage
-----

.. code-block:: bash

   pip install -e ".[ptbxl]"
   python examples/ecg/ptbxl/ptbxl_multilabel_classification_protoecgnet_h1.py \
       --output-dir /tmp/h1_synthetic_example

Use a new directory. Real mode adds ``--root /data/ptb-xl/1.0.3`` with optional
``--train-limit 128 --validation-limit 64`` (zero means full split). Fold-10 is excluded;
these toy/short-budget runs are not historical research reproduction.

``--root`` contains ``ptbxl_database.csv``, ``scp_statements.csv`` and
``records100/`` with its original subfolders and WFDB ``.hea``/``.dat`` pairs.

Contracts
---------

Reference: unpretrained ResNet18, 52 labels, 936 three-step prototypes, width 512,
epsilon ``1e-4``, scale 13 and top-5 mean pooling.

.. math::

   L=(L_{orig}(X,y)+L_{orig}(\widetilde X,y))/2
     +\lambda_{cons}\operatorname{mean}[(s(X)-s(\widetilde X))^2].

Both views receive the full original objective and gradients. Zero retains
augmentation; 117608 is research-specific. Statistics are training-only.

* Joint: classifier frozen, BN trains, dropout off.
* Projection: own training bank, ascending ECG IDs/earliest-window ties.
* Refit: clean BCE/off-class L1, classifier only; restart Trainer on stage changes.

``eval()`` gives clean predictions; ``loss`` follows stage, ``classification_loss``
is BCE. H2 is outside scope. Adapters preserve all-zero targets, labels, IDs and
folds. Real mode filters WFDB float64 before casting, without z-scoring; native
general-task defaults differ. APIs below document input shapes, deterministic
AC-RMS noise and full-pass loader contracts. Report eligibility/support/coverage.

Refit preserves bank/feature/BN-bound sources; clear stale claims before joint
updates and reproject. Loads prevalidate H1 bindings, not parent/sibling writes
or unrelated copy errors. Bound state needs strict mode/matching copy dtypes;
``assign=True`` retains checkpoint dtypes. Optimizer/loader resume is unsupported.
Trusted import verifies saved patches without global search. Signed contributions
and latent windows are not clinical validation.

:doc:`protoecgnet_h1_validation_history` retains key results, failures and limits
from the separate historical research pipeline.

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
