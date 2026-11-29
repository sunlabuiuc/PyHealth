pyhealth.tasks.BarttenderChestXray14Classification
==================================================

Barttender (Singla et al., ML4H 2025) draws tabular variables as grayscale
bars next to a medical image, so one CNN can compare what the image and the
tabular data each contribute. See the
`paper <https://proceedings.mlr.press/v259/singla25a.html>`_.

Runnable example
----------------

Install PyHealth and Matplotlib, then run from the repository root::

    python examples/chestxray14_cardiomegaly_barttender.py --root /path/to/chestxray14

The data folder contains ``Data_Entry_2017_v2020.csv`` and ``images/*.png``.
Supply ``--test-list /path/to/test_list.txt`` for the NIH patient holdout.
The example trains an image-plus-bars model and a blank-image control on the
same patients. It saves held-out AUROC, average precision, region-level gIoU,
age and sex permutation results, and plots. It uses one radiograph per patient
so shuffling a bar corresponds to shuffling a feature across patients.

Images and labels are provided by the NIH Clinical Center. See the
`NIH dataset download <https://nihcc.app.box.com/v/ChestXray-NIHCC>`_ and
Wang et al., *ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks
on Weakly-Supervised Classification and Localization of Common Thorax
Diseases*, IEEE CVPR 2017.

Task feature ablation with ResNet-18
-----------------------------------

Run the example with synthetic data to check the workflow without NIH data
or pretrained weights::

    python examples/chestxray14_cardiomegaly_resnet18.py --demo

To evaluate the configurations on NIH data::

    python examples/chestxray14_cardiomegaly_resnet18.py --root /path/to/chestxray14 --test-list /path/to/test_list.txt --output ablation

The script retrains PyHealth's ``TorchvisionModel`` (ResNet-18) for
``features=("age", "sex")``, ``features=("age",)``, and ``features=("sex",)``.
Age and recorded sex are available alongside the radiograph, so the two
single-bar configurations show what happens when either field is omitted.
The runs share the same X-rays, labels, patient split, initialization seed,
optimizer, and training budget. A single bar fills the strip, so each run
uses the task's standard layout for its feature count. The script writes
held-out AUROC, average precision, and AUROC differences to
``feature_configurations.csv`` and plots the comparison.

The NIH pilot used 1,719 training patients and 555 official holdout patients
(45 positive labels), with one radiograph per patient, 64-by-64 inputs,
four epochs, and seed 42. Held-out AUROC was 0.720 with both bars, 0.778 with
age, and 0.718 with sex. Average precision was 0.191, 0.265, and 0.173,
respectively. Keeping age as the only bar improved AUROC by 0.058 in this
run. The ranking may vary with the cohort, training budget, or seed.

.. autoclass:: pyhealth.tasks.BarttenderChestXray14Classification
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.tasks.barttender_chestxray14.BarttenderProcessor
    :members:
    :undoc-members:
    :show-inheritance:

Encoding utilities
------------------

.. automodule:: pyhealth.tasks.barttender_encoding
    :members:
    :undoc-members:

gIoU score
----------

How much of a trained model's attention lands on each region of a Barttender
picture (paper Section 2.3).

.. automodule:: pyhealth.tasks.barttender_giou
    :members:
    :undoc-members:
