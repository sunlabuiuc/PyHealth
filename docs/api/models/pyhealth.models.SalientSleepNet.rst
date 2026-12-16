pyhealth.models.SalientSleepNet
===================================

SalientSleepNet, a nested U-structure CNN that stages every epoch of a sequence of raw EEG epochs, sized for SleepKD's teacher, teacher assistant and student. With ``two_stream=True`` it reads the EEG and the EOG with a stream each, fused by the paper's multimodal attention module.

.. autoclass:: pyhealth.models.SalientSleepNet
    :members:
    :undoc-members:
    :show-inheritance:
