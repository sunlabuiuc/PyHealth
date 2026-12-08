pyhealth.tasks.BarttenderChestXray14Classification
==================================================

Barttender (Singla et al., ML4H 2025) draws tabular variables as grayscale
bars next to a medical image, so one CNN can compare what the image and the
tabular data each contribute. See the
`paper <https://proceedings.mlr.press/v259/singla25a.html>`_.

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
