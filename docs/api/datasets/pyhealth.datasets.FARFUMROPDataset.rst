pyhealth.datasets.FARFUMROPDataset
==================================

Overview
--------

FARFUM-RoP: 1,533 posterior-pole RetCam fundus images (1600 x 1200 JPEG) of
68 premature infants from Farabi Eye Hospital, Tehran. Five pediatric
ophthalmologists graded every image as normal, pre-plus or plus, gave a stage
when they could and recommended no treatment, revisit or treatment; the panel's
final plus grade is ``plus_status``. The PyHealth patient is the infant.

The panel released no final stage, so ``rop_stage`` is the strict majority of
the experts' stage votes (at least two numeric votes, ``"?"`` ignored); 530
images have one (stage 1: 133, stage 2: 397). The release has no exam dates
and does not mark ROP-free images.

It shares its metadata layout with :class:`~pyhealth.datasets.TimkovicROPDataset`
(see :mod:`pyhealth.datasets.rop`), so a model trained on one can be tested on
the other.

Getting the data
----------------

- **Source:** Figshare collection
  `10.6084/m9.figshare.c.6721269.v2 <https://doi.org/10.6084/m9.figshare.c.6721269.v2>`_.
- **Paper:** Akbari, M., Pourreza, H.-R., Khalili Pour, E., et al. FARFUM-RoP,
  a dataset for computer-aided detection of retinopathy of prematurity.
  *Scientific Data* 11, 1176 (2024). https://doi.org/10.1038/s41597-024-03897-7
- **Access:** open, no account. Figshare serves the files to web browsers only
  (scripted downloads get HTTP 403).
- **Licence:** released for research and education; the data descriptor is
  CC BY-NC-ND 4.0.
- **Files:** ``Dataset_Labels.xlsx``, ``Dataset_Details.xlsx`` (birth weight,
  gestational age, sex) and 68 ``patientNN.rar`` archives (about 2.2 GB).
  Reading the ``.xlsx`` needs ``openpyxl``; a ``.csv`` export with the same
  name works too.
- **Unpack** every archive into ``root``, e.g. ``tar -xf patient01.rar`` with
  the bsdtar that ships with Windows 10/11 and macOS, or ``unrar x``. Images
  are found at any depth by file name.

  .. code-block:: text

      farfum/                          <- root
          Dataset_Labels.xlsx
          Dataset_Details.xlsx
          patient01/patient01/64c1fe8d-6ec1-444b-8924-94f714b8241a.1.jpg ...

API Reference
-------------

.. autoclass:: pyhealth.datasets.FARFUMROPDataset
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.datasets.rop.majority_stage
