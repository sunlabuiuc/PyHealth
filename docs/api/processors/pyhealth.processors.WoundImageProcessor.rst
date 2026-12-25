pyhealth.processors.WoundImageProcessor
=======================================

Image and mask processors for the WILLIE wound benchmark. They follow the
original WILLIE preprocessing (bilinear resize without anti-aliasing, ImageNet
normalisation; nearest-neighbour resize for binary masks). With OpenCV
installed they match the original code exactly; without it they use Pillow and
PyTorch and differ by at most one grey level per pixel.

.. autoclass:: pyhealth.processors.WoundImageProcessor
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.processors.WoundMaskProcessor
    :members:
    :undoc-members:
    :show-inheritance:
