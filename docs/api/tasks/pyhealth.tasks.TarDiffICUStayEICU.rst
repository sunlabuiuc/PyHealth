pyhealth.tasks.TarDiffICUStayEICU
=================================

Whether an ICU stay lasts more than three days, from the first 24 hours of three
vital signs (eICU), the second task TarDiff evaluates on eICU. It shares its samples
with :class:`~pyhealth.tasks.TarDiffMortalityEICU`. Source: Deng et al.,
`TarDiff <https://arxiv.org/abs/2504.17613>`_ (KDD 2025), Appendix A.1.

``examples/icu/tardiff_icu_tstr.py`` evaluates :class:`~pyhealth.models.TarDiff` on
the two tasks of this dataset (train on synthetic, test on real).

.. autoclass:: pyhealth.tasks.TarDiffICUStayEICU
    :members:
    :undoc-members:
    :show-inheritance:
