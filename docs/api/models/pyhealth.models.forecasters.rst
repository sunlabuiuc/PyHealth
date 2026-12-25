pyhealth.models.forecasters
===========================

Multichannel forecasters that predict the next steps of a signal from a context window: persistence (the last
observed value, repeated), a shared linear map, a GRU, a causal convolution network and a Transformer encoder.

.. autoclass:: pyhealth.models.LastValueForecaster
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.LinearForecaster
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.GRUForecaster
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.TCNForecaster
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.TransformerForecaster
    :members:
    :undoc-members:
    :show-inheritance:
