pyhealth.models.TemporalSCL
===========================

Overview
--------

Temporal Supervised Contrastive Learning (Temporal-SCL) learns a unit-sphere
embedding for every observation in a patient trajectory. It combines
input-space nearest-neighbor pairing with an LSTM next-embedding objective so
that the representation can preserve clinically different states that share an
outcome while remaining temporally coherent.

The implementation follows Noroozizadeh, Weiss, and Chen, `Temporal Supervised
Contrastive Learning for Modeling Patient Risk Progression
<https://proceedings.mlr.press/v225/noroozizadeh23a.html>`_ (ML4H 2023). It is
a PyHealth-native reimplementation rather than a copy of the authors' code.

Inputs and training phases
--------------------------

Each sample supplies a dense ``[time, features]`` tensor, an optional
``[time]`` tensor of observation times, an optional unpadded length, and one
binary or multiclass outcome. Variable-length trajectories are supported when
the length field accompanies PyHealth's padded batches.

Training retains the paper's three distinct phases:

1. Call :meth:`~pyhealth.models.TemporalSCL.pretrain_forward` on labeled
   snapshots to initialize the encoder. In the static-outcome setting, use the
   final snapshot from every trajectory.
2. Call :meth:`~pyhealth.models.TemporalSCL.joint_forward` on complete
   trajectories to optimize the encoder and temporal LSTM together.
3. Freeze the encoder and train the predictor through the normal
   :meth:`~pyhealth.models.TemporalSCL.forward` method.

``joint_forward`` pairs nearest neighbors inside the current batch. The
authors' released code instead groups every training snapshot with its
nearest same-label snapshot once, over the whole training set;
:func:`~pyhealth.models.nearest_neighbor_groups` computes those groups, and the
example shows how to batch them. The temporal loss is the mean squared error
over embedding dimensions, as in the authors' code. Setting
``detach_temporal_target=True`` stops gradients through the next-step target
embedding; the default ``False`` matches the paper.

PyHealth's ``Trainer`` calls only ``forward``, so it trains every module on the
supervised loss and skips phases one and two. Run those phases with explicit
loops, as the example does, and use the ``Trainer`` or a loop for phase three.

At inference, ``forward`` predicts from the final valid observation in each
trajectory. Passing a two-dimensional ``[batch, features]`` tensor treats the
rows as independent snapshots, matching the paper's single-observation
prediction setup.

Reproducible example
--------------------

``examples/synthetic_risk_progression_temporalscl.py`` implements the paper's
four synthetic trajectory patterns and ten latent states. With seed-paired
comparisons over ten seeds, it trains Temporal-SCL as published, Temporal-SCL
with ``detach_temporal_target=True``, and Simple-SCL, following the authors'
training procedure. It also runs the proposal's matched angular-noise
extension at standard deviations 0.05, 0.10, and 0.20 radians. To isolate the
temporal loss, run this additional ten-seed sweep at fixed 8-degree noise:

.. code-block:: bash

   python examples/synthetic_risk_progression_temporalscl.py --temporal-weights 0 10

In the saved runs, both Temporal-SCL variants separate the ten latent states
more clearly than Simple-SCL at every noise level (linear state accuracy
+0.12 to +0.19, cosine silhouette +0.09 to +0.19, seed-paired 95% intervals
above zero). As published, the temporal loss lowers outcome prediction
(pooled AUROC -0.08 to -0.09 relative to Simple-SCL) because it pulls the two
outcomes' second-step states together. With the detached target, AUROC at the
second step matches Simple-SCL (1.000), and pooled AUROC is 0.014 to 0.015
lower. In the weight sweep, a temporal weight of 10 rather than 0 does not
improve state structure for either variant, so the structural gain comes from
nearest-neighbor grouping. Encoder update counts are comparable (about 1,195
Adam steps for Temporal-SCL and 1,125 for Simple-SCL), but Simple-SCL sees the
outcome label on every snapshot and Temporal-SCL only on final snapshots.

The script saves every held-out run, software versions, summary tables,
seed-paired bootstrap intervals, and a figure. The outputs are in
``examples/temporalscl_results``, ``examples/temporalscl_paper_results``, and
``examples/temporalscl_weight_results``.

API
---

.. autoclass:: pyhealth.models.TemporalSCL
   :members:
   :no-inherited-members:
   :class-doc-from: class
   :show-inheritance:

.. autofunction:: pyhealth.models.nearest_neighbor_pairs

.. autofunction:: pyhealth.models.nearest_neighbor_groups

.. autofunction:: pyhealth.models.supervised_contrastive_loss
