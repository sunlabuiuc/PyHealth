pyhealth.tasks.TarDiffMortalityEICU
===================================

In-hospital mortality from the first 24 hours of three vital signs of an ICU stay
(eICU), at 5-minute steps, the task TarDiff evaluates on eICU. Source: Deng et al.,
`TarDiff <https://arxiv.org/abs/2504.17613>`_ (KDD 2025), Appendix A.1. Load the
dataset with ``tables=["vitalperiodic"]``. The class docstring lists what the paper
fixes and what is assumed.

``examples/icu/tardiff_icu_tstr.py`` evaluates :class:`~pyhealth.models.TarDiff` on
the two tasks of this dataset (train on synthetic, test on real).

.. autoclass:: pyhealth.tasks.TarDiffMortalityEICU
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.tasks.tardiff_eicu.binned_vitals
