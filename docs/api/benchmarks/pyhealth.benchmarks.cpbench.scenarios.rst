pyhealth.benchmarks.cpbench.scenarios
=====================================

Splits that shift the test data away from training and calibration, to see what
happens to a conformal method when exchangeability does not hold. Both are
PyHealth :class:`~pyhealth.datasets.Split` classes and work wherever one does.

``ShiftSplit`` holds out whole groups of patients along an axis a registered dataset
declares (hospital, region, period, recording site). It reads the groups from the
dataset's raw tables under its root, so it needs the data root: give ``roots``, or configure it as for
the :doc:`registry <pyhealth.benchmarks.cpbench.registry>`. ``SiteSplit`` holds out
sites of pooled data, read from the ``site:`` prefix of each patient id, and rejects
ids without one.

.. code-block:: python

    from pyhealth.benchmarks.cpbench.scenarios import ShiftSplit, available_groups
    from pyhealth.datasets import eICUDataset
    from pyhealth.tasks import MortalityPredictionEICU

    roots = {"eicu": "/path/to/eicu"}
    dataset = eICUDataset(root=roots["eicu"], tables=["diagnosis", "medication", "physicalexam"],
                          cache_dir="cache/")
    print(available_groups("eicu", "region", roots=roots))
    split = ShiftSplit("eicu", "region", ("South",), ratios=(0.75, 0.25), roots=roots)
    train, calibration, test = dataset.set_task(MortalityPredictionEICU(), split=split)

.. autoclass:: pyhealth.benchmarks.cpbench.scenarios.ShiftSplit
    :members:
    :show-inheritance:

.. autoclass:: pyhealth.benchmarks.cpbench.scenarios.SiteSplit
    :members:
    :show-inheritance:

.. autofunction:: pyhealth.benchmarks.cpbench.scenarios.patient_groups

.. autofunction:: pyhealth.benchmarks.cpbench.scenarios.available_groups
