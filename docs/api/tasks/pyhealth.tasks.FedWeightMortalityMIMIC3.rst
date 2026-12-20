pyhealth.tasks.FedWeightMortalityMIMIC3
=======================================

ICU mortality on MIMIC-III with the features of
:class:`~pyhealth.tasks.FedWeightMortalityEICU`, for the FedWeight paper's
cross-dataset experiment: train on eICU hospitals with
:func:`~pyhealth.models.fedweight.train_fedweight` and test on MIMIC-III.
:func:`~pyhealth.tasks.fedweight_mimic3.eicu_drug_codes` maps drug names to the
eICU task's HICL codes, and processing the MIMIC-III samples with the eICU
samples' processors puts both datasets in one feature space. See
``examples/fedweight_mimic3.py``.

.. autoclass:: pyhealth.tasks.fedweight_mimic3.FedWeightMortalityMIMIC3
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.tasks.fedweight_mimic3.eicu_drug_codes

.. autofunction:: pyhealth.tasks.fedweight_mimic3.normalize_drug_name

.. autofunction:: pyhealth.tasks.fedweight_mimic3.mimic3_drug_name

.. autofunction:: pyhealth.tasks.fedweight_mimic3.harmonize_drug_name

.. autofunction:: pyhealth.tasks.fedweight_mimic3.mimic3_ethnicity

.. autodata:: pyhealth.tasks.fedweight_mimic3.MIMIC3_LAB_ITEMS
    :no-value:
