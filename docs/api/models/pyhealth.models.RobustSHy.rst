pyhealth.models.RobustSHy
===================================

RobustSHy extends :class:`~pyhealth.models.SHy` with diagnosis-history
dropout for robustness to incomplete electronic health records.

During training, each non-padding historical diagnosis is independently
hidden with probability ``history_dropout``. During evaluation, the supplied
history is left unchanged so that robustness can be measured under controlled
test-time masking.

The extension is motivated by the incomplete-history robustness analysis of
SHy. History dropout is an extension implemented for this reproduction and is
not part of the original SHy architecture described by Yu et al.,
"Self-Explaining Hypergraph Neural Networks for Diagnosis Prediction"
(CHIL 2025).

.. autoclass:: pyhealth.models.RobustSHy
    :members:
    :undoc-members:
    :show-inheritance:
