pyhealth.datasets.ShiftSplit
============================

:class:`ShiftSplit` trains on one population and tests on another, for the
RQ3 shift protocols (:doc:`../../research/rq3_shift_transfer`). Source
patients are split like :class:`~pyhealth.datasets.PatientSplit` (usually
train, validation and an in-distribution test); every target patient goes into
one last part, the shifted test. ``set_task`` fits processors on the source
training patients only, so no target patient shapes preprocessing.

The populations come from a patient attribute, read by :func:`patient_groups`:

- PhysioNet 2019, hospital A to B: ``"patients/hospital"``
- eICU by hospital: ``hospitalid``
- MIMIC-IV over time: ``anchor_year_group``

.. code-block:: python

    from pyhealth.datasets import PhysioNet2019Dataset, ShiftSplit
    from pyhealth.tasks import PhysioNet2019Sepsis

    dataset = PhysioNet2019Dataset(root="data/physionet2019")
    split = ShiftSplit.from_dataset(
        dataset, "patients/hospital", source="A", target="B", seed=42
    )
    train, val, id_test, shifted_test = dataset.set_task(
        PhysioNet2019Sepsis(), split=split
    )

Statistics a task computes itself, such as the z-scoring of
``physionet2019_sepsis_statistics``, are not processors: compute them on the
source training patients only. The snippet above keeps values unscaled.

.. autoclass:: pyhealth.datasets.shift_split.ShiftSplit
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.datasets.shift_split.patient_groups
