Neural Fine-Gray
================

.. automodule:: pyhealth.models.neural_fine_gray
    :members:
    :show-inheritance:

For event ``r``, the cumulative incidence is

.. math::

    F_r(t \mid x) = b_r(h) \left(1 - \exp[-t m_r(t,h)]\right),
    \quad h=E(x), \quad \sum_r b_r(h)=1.

Squared weights and increasing activations keep time heads monotonic.
Automatic differentiation supplies event densities without numerical
integration. Censored records contribute log event-free probability.
The likelihood assumes independent censoring conditional on inputs.

Use ``Trainer`` with ``monitor="loss"`` and ``monitor_criterion="min"``.
The model opts out of dataset label processors, so ``mode=None`` and
``Trainer`` evaluates only its joint first-event loss, not classification metrics.
Labeled ``torch.no_grad`` evaluation works; labeled ``inference_mode`` does not.
Call ``eval()`` before time-grid prediction.

Ablation variants
-----------------

Four constructor options reproduce the paper's design choices or test
alternatives to them; the defaults are the paper's model.

- ``cause_specific=True`` trains the paper's *Non-Competing* model: the same
  monotonic heads without the balancing network, trained by the sum of the
  cause-specific log-likelihoods in which every other cause is censoring.
  ``cif`` then holds cause-specific risks ``1 - exp(-t m_r)`` that ignore
  competing events (they can sum above one), and ``survival`` is
  ``exp(-sum_r t m_r)``. The reference ``total_loss_cs`` omits the observed
  cause's own cumulative hazard for event records; this implementation keeps
  the full cause-specific likelihood.
- ``weight_transform`` parameterizes the nonnegative head weights as squared
  (paper), exponential or softplus transforms of free parameters. All three
  start from identical effective weights.
- ``log_time=True`` feeds ``log(1 + t)`` to the heads instead of ``t``; the
  head output is still multiplied by ``t``, so the CIF stays monotonic.
- ``ranking_weight > 0`` adds DeepHit's pairwise ranking penalty, averaged over
  pairs with an event of cause ``r`` at ``t_i`` and a later observation ``t_j``,
  with temperature ``ranking_sigma``. The output ``nll`` is always the plain
  negative log-likelihood and ``loss`` adds the weighted penalty.

The Framingham study in
``examples/framingham_competing_risks_neural_fine_gray.py`` compares these
variants, together with the task-level covariate-set and death-as-censoring
ablations of :class:`pyhealth.tasks.CompetingRisksFramingham`, against the
paper's Tables 2 and 3.

Reference: `Jeanselme et al., CHIL 2023
<https://proceedings.mlr.press/v209/jeanselme23a.html>`_.
The runnable PBC study and supplementary ablations are in
``examples/pbc_neural_fine_gray/``. Its README describes installation, local
data access, training-only model selection, and scoring conventions.
