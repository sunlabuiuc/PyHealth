pyhealth.datasets.ShiftSplit
============================

:class:`ShiftSplit` trains on one population and tests on another, for the
RQ3 shift protocols (:doc:`../../research/rq3_shift_transfer`). Source
patients are split like :class:`~pyhealth.datasets.PatientSplit` (usually
train, validation and an in-distribution test); every target patient goes into
one last part, the shifted test. ``set_task`` fits the input processors (code
vocabularies, learned input statistics) on the source training patients only,
so no target patient shapes them. Label vocabularies are built from every part
by design, so they cover target labels too.

Unlike :func:`~pyhealth.tasks.physionet2019_sepsis.split_by_hospital`, which
splits an already processed ``SampleDataset`` whose processors saw both
hospitals, ``ShiftSplit`` is passed to ``set_task``. It works for any patient
attribute, not only PhysioNet 2019's two hospitals, and it keeps an
in-distribution test part, so the loss under shift can be measured.

The populations come from a patient attribute, read by :func:`patient_groups`:

- PhysioNet 2019, hospital A to B: ``"patients/hospital"``
- eICU by hospital: ``"patient/hospitalid"``
- MIMIC-IV over time: ``"patients/anchor_year_group"``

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
