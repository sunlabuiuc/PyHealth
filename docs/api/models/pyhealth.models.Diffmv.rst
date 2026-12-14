pyhealth.models.Diffmv
======================

Diffmv: a diffusion model that fills in the missing views of EHR visits, and
view re-weighting against view laziness (`Zhao et al., KDD 2025
<https://arxiv.org/abs/2501.16373>`_). Training has two stages:
:meth:`~pyhealth.models.Diffmv.fit_diffusion` trains the diffusion model on
the visits that have every view, then the predictor trains as any PyHealth
model, with each missing view filled in by sampled codes. See
:class:`~pyhealth.tasks.DiffmvLengthOfStayEICU` and ``examples/diffmv_eicu.py``.

.. autoclass:: pyhealth.models.Diffmv
    :members: fit_diffusion, impute, forward
    :show-inheritance:
