pyhealth.tasks.DiscreteTimeSurvivalSupport2
===========================================

Discrete-time death prediction on SUPPORT2 for MTLR-style survival models,
such as the mixture-of-experts heads of
`Morrill et al. (ML4H 2025) <https://proceedings.mlr.press/v297/morrill26a.html>`_:
:class:`~pyhealth.models.AdjustableSurvivalMoE` and
:class:`~pyhealth.models.PersonalizedSurvivalMoE`.

What it adds
------------

Discrete-time survival models predict a probability for each time bin, so
every pipeline must turn survival times into bin labels. This task makes that
step reusable, with bin edges fitted on training data only:

* :func:`~pyhealth.tasks.fit_time_bin_edges` fits bin edges on **training
  patients only**, with ``"uniform"`` (equal widths, the reference code's
  default) or ``"quantile"`` (equal counts, which suits SUPPORT2's skewed
  follow-up times) spacing.
* The task emits ``time_bin`` (zero-based; times past the last edge go to an
  overflow bin), ``event`` (1 death, 0 censored) and ``duration`` (kept for
  censoring-aware metrics). A censored patient is placed in the bin of its
  censoring time and treated as surviving at least to that bin.
* ``horizon`` optionally censors follow-up at a fixed time.
* ``feature_set`` selects the inputs. ``"deepsurv"`` (27, the default and
  the DeepSurv benchmark representation), ``"extended"`` (49, adding the
  day-3 physiology and coma scores, ADL score, five labs with missing
  indicators and disease group), ``"day3"`` (69, adding the remaining
  day-3 covariates) and ``"reference"`` (84, also adding the whole-stay
  costs, SUPPORT model estimates and do-not-resuscitate fields that the
  paper's reference code uses). ``"day3"`` versus ``"reference"`` measures
  how much those non-baseline inputs inflate reported scores.

Usage
-----

.. code-block:: python

    from pyhealth.datasets import Support2Dataset
    from pyhealth.tasks import DiscreteTimeSurvivalSupport2, fit_time_bin_edges

    dataset = Support2Dataset(root="data/support2", tables=["support2"])
    # train_durations: survival times of training patients only.
    edges = fit_time_bin_edges(train_durations, num_bins=50, spacing="quantile")
    task = DiscreteTimeSurvivalSupport2(bin_edges=edges, feature_set="extended")
    samples = dataset.set_task(task)
    # Models take num_time_bins=task.num_categories (bins plus overflow).

See ``examples/support2_discrete_time_survival_adjustable_moe.py`` for a full
pipeline with training-only scaling, a fixed patient split and ablations over
bin spacing, number of bins and feature set.

API
---

.. autofunction:: pyhealth.tasks.fit_time_bin_edges

.. autoclass:: pyhealth.tasks.DiscreteTimeSurvivalSupport2
    :members:
    :show-inheritance:
