pyhealth.models.OCDistill
===================================

OC-Distill (Liang et al., MLHC 2026, https://arxiv.org/abs/2604.16878): a
vitals-only ICU risk model trained in two stages. Its transformer encoder of
the hourly vital signs is first pretrained with an ontology-weighted
contrastive loss, where negatives with similar ICD-9 diagnoses (on the ICD
hierarchy) are down-weighted. It is then fine-tuned on the labels while
distilling a multimodal teacher that also reads the clinical notes. At
inference only the vital signs are needed.

Use it with :class:`~pyhealth.tasks.OCDistillMortalityMIMIC3` or
:class:`~pyhealth.tasks.OCDistillLengthOfStayMIMIC3`; a full pipeline is in
``examples/mimic3_mortality_oc_distill.py``.

.. code-block:: python

    from pyhealth.datasets import get_dataloader, split_by_patient
    from pyhealth.models import OCDistill, OCDistillTeacher
    from pyhealth.trainer import Trainer

    train, val, test = split_by_patient(samples, [0.7, 0.15, 0.15])
    train_loader = get_dataloader(train, batch_size=32, shuffle=True)

    # Stage 1: ontology-aware contrastive pretraining of the student.
    student = OCDistill(train)
    student.pretrain(train_loader, epochs=100, similarity="ontology")

    # Stage 2: train the teacher, then distill it into the student.
    teacher = OCDistillTeacher(train)
    Trainer(teacher).train(train_loader, epochs=15)
    student.set_teacher(teacher)
    Trainer(student, metrics=["roc_auc", "pr_auc"]).train(
        train_loader, get_dataloader(val, batch_size=32), epochs=100,
        monitor="roc_auc",
    )

.. autoclass:: pyhealth.models.OCDistill
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.OCDistillTeacher
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.models.oc_distill.ontology_weighted_nt_xent

.. autofunction:: pyhealth.models.oc_distill.patient_similarity

.. autofunction:: pyhealth.models.oc_distill.code_similarity_matrix

.. autofunction:: pyhealth.models.oc_distill.icd9_code_paths

.. autofunction:: pyhealth.models.oc_distill.augment_vitals

.. autoclass:: pyhealth.models.oc_distill.VitalsTransformerEncoder
    :members:
    :show-inheritance:

.. autoclass:: pyhealth.models.oc_distill.ClinicalTextEncoder
    :members:
    :show-inheritance:

.. autoclass:: pyhealth.models.oc_distill.VitalsNormalizer
    :members:
    :show-inheritance:
