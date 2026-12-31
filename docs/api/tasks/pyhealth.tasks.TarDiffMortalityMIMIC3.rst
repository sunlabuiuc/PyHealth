pyhealth.tasks.TarDiffMortalityMIMIC3
=====================================

In-hospital mortality from the first 24 hours of seven vital signs of an ICU stay
(MIMIC-III), the task TarDiff evaluates on MIMIC-III. Source: Deng et al.,
`TarDiff <https://arxiv.org/abs/2504.17613>`_ (KDD 2025), Appendix A.1. The class
docstring lists what the paper fixes and what is assumed.

``examples/icu/tardiff_icu_tstr.py`` evaluates :class:`~pyhealth.models.TarDiff` on
the two tasks of this dataset (train on synthetic, test on real).

.. autoclass:: pyhealth.tasks.TarDiffMortalityMIMIC3
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.tasks.tardiff_mimic3.hourly_vitals
