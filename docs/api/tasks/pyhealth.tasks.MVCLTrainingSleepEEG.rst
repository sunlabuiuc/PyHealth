pyhealth.tasks.MVCLTrainingSleepEEG
===================================

.. autoclass:: pyhealth.tasks.MVCLTrainingSleepEEG
    :members:
    :undoc-members:
    :show-inheritance:

Views of other signals
----------------------

The target domain needs the same three views. This function computes them from
an array of windows, normalized with the statistics of the training windows:

.. autofunction:: pyhealth.tasks.preprocess_mvcl_views_numpy
