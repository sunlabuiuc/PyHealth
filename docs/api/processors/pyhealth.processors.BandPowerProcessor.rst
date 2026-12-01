pyhealth.processors.BandPowerProcessor
======================================

Processor (``"band_power"``) that turns one window of a multichannel signal,
such as EEG, into log band powers. It takes an array of shape
``(channels, time)`` and returns a vector of length ``channels * bands``,
ordered channel by channel. Power is estimated with Welch's method and
integrated over each band. The default bands are delta (1-4 Hz), theta
(4-8 Hz), alpha/mu (8-13 Hz), beta (13-30 Hz) and gamma (30-45 Hz).

Set ``sample_rate`` to the rate of the input signal (default 200 Hz); the
processor does not resample. Features describe the signal as the task provides
it, so if the task rescales the signal, the powers are of the rescaled signal.

.. code-block:: python

    samples = dataset.set_task(
        task,
        input_processors={"signal": BandPowerProcessor(sample_rate=200.0)},
    )

Example: ``examples/eeg/eegbci/eegbci_band_power_apex_gp.py``.

.. autoclass:: pyhealth.processors.BandPowerProcessor
    :members:
    :undoc-members:
    :show-inheritance:
