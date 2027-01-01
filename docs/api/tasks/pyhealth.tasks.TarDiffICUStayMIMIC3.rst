pyhealth.tasks.TarDiffICUStayMIMIC3
===================================

Whether an ICU stay lasts more than three days, from the first 24 hours of seven
vital signs (MIMIC-III), the second task TarDiff evaluates on MIMIC-III. It shares
its samples with :class:`~pyhealth.tasks.TarDiffMortalityMIMIC3`. Source: Deng et
al., `TarDiff <https://arxiv.org/abs/2504.17613>`_ (KDD 2025), Appendix A.1.

``examples/icu/tardiff_icu_tstr.py`` evaluates :class:`~pyhealth.models.TarDiff` on
the two tasks of this dataset (train on synthetic, test on real).

.. autoclass:: pyhealth.tasks.TarDiffICUStayMIMIC3
    :members:
    :undoc-members:
    :show-inheritance:
