pyhealth.datasets.TimkovicROPDataset
====================================

Overview
--------

The Ostrava infant retinal dataset (Timkovič et al., 2024): 6,004 fundus images
of 188 infants from ROP screening at University Hospital Ostrava, taken with
three cameras (Clarity RetCam 3, Phoenix ICON, Natus RetCam Envision). Most
infants were examined several times; each exam (``exam_id``) is dated by
postmenstrual age and carries one diagnosis (ROP stage, aggressive posterior
ROP, treated ROP or a non-ROP finding) and one plus form. Every field is parsed
from the image file name.

Of the 188 infants, 18 have active ROP at some exam (10 from their first exam)
and only 3 ever have plus disease. This is why the cross-dataset and
prediction-window tasks use ROP stage and ROP onset rather than plus disease
(see :class:`~pyhealth.tasks.ROPOnsetPrediction`).

Getting the data
----------------

- **Source:** Figshare, "Retinal Image Dataset of Infants and ROP Divided into
  Patients' Folders",
  `10.6084/m9.figshare.24565681.v1 <https://doi.org/10.6084/m9.figshare.24565681.v1>`_
  (``images.zip``, 2.7 GB); also on Kaggle
  (``jananowakova/retinal-image-dataset-of-infants-and-rop``). Code lists:
  https://github.com/JanaNowakova/Retinal-Image-Dataset-of-Infants-and-ROP
- **Paper:** Timkovič, J., Nowaková, J., Kubíček, J., et al. Retinal image
  dataset of infants and retinopathy of prematurity. *Scientific Data* 11, 814
  (2024). https://doi.org/10.1038/s41597-024-03409-7
- **Access:** open, no account on Figshare (browser download).
- **Licence:** CC0 1.0.
- **Unpack** ``images.zip`` into ``root``. Images are found at any depth, so
  the ``images``, ``images_stack`` and ``images_stack_without_captions``
  releases all work.

API Reference
-------------

.. autoclass:: pyhealth.datasets.TimkovicROPDataset
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.datasets.rop.parse_timkovic_name
