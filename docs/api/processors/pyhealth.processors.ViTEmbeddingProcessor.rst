pyhealth.processors.ViTEmbeddingProcessor
=========================================

Processor (``"vit_embedding"``) that encodes a 2-D medical image as a
768-dimensional embedding from a frozen, ImageNet-pretrained ViT-B/16. It
takes the path of an 8-bit PNG or JPEG file. Preprocessing follows the code of
`Harvey et al. (ML4H 2023) <https://arxiv.org/abs/2311.18025>`_. The resulting
embeddings have not been compared numerically with the authors' encoder.

Faulty inputs, such as corrupt, blank or 16-bit images, raise an error. With
the default ``grayscale=True``, images with clearly different color channels
are also rejected; see ``color_tolerance``. ``validate_input()`` runs the
input checks without loading the model.

The pretrained weights are downloaded by torchvision on first use. To work
offline, pass a local state dict as ``checkpoint_path``.

.. code-block:: python

    samples = dataset.set_task(
        task, input_processors={"image": ViTEmbeddingProcessor()}
    )

Example: ``examples/chestxray14_vit_apex_gp.py``.

.. autoclass:: pyhealth.processors.ViTEmbeddingProcessor
    :members:
    :undoc-members:
    :show-inheritance:
