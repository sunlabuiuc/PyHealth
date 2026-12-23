pyhealth.tasks.MVCLTrainingSleepEEG
===================================

.. autoclass:: pyhealth.tasks.MVCLTrainingSleepEEG
    :members:
    :undoc-members:
    :show-inheritance:

Loading TF-C tensor files
-------------------------

The target domains of the MVCL paper are distributed as ``.pt`` files holding
``samples`` and ``labels`` tensors (see `TF-C
<https://github.com/mims-harvard/TFC-pretraining>`_). These functions give them
the same three views as the task.

.. autofunction:: pyhealth.tasks.pt_file_to_sample_dataset

.. autofunction:: pyhealth.tasks.pt_dict_to_pyhealth_samples
