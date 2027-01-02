pyhealth.models.MOTOR
=====================

MOTOR-T-base (Steinberg et al., "MOTOR: A Time-To-Event Foundation Model For
Structured Medical Records", ICLR 2024; arXiv:2301.03150), reimplemented in
plain PyTorch on :class:`~pyhealth.models.EHRFoundationModelBase` from femr
0.2: flat (``nn.Embedding``) and hierarchical (``nn.EmbeddingBag`` over
ontology ancestors, units, numeric quantile bins and text) tokenizers,
age-based rotary embeddings, local causal attention with a banded mask,
RMSNorm, and MOTOR's piecewise-exponential time-to-event survival head
(:class:`~pyhealth.models.MOTORTaskHead`). It loads the gated
``StanfordShahLab/motor-t-base`` weights (``model.safetensors``) without femr
or xformers when given a plain parent-mapping dictionary or callable (for
example, an Athena/OMOP parent mapping exported as JSON), and pairs with
:class:`~pyhealth.tasks.EHRFoundationModelTask`. Because the published
``motor-t-base`` checkpoint uses a hierarchical vocabulary, ``ontology`` is
required when loading it; passing a pickled ``femr`` ``Ontology`` object
requires ``femr`` to be installed for unpickling.

Access: request access on the Hugging Face model page (CC-BY-NC-4.0, a
current CITI certificate, and the credentialed health data license), then run
``huggingface-cli login``.

.. autoclass:: pyhealth.models.MOTOR
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.MOTORTokenizer
    :members:

.. autoclass:: pyhealth.models.MOTORTransformer
    :members:

.. autoclass:: pyhealth.models.MOTORTaskHead
    :members:

.. autoclass:: pyhealth.models.MOTORConfig
    :members:

.. autoclass:: pyhealth.models.MOTORTaskConfig
    :members:

.. autoclass:: pyhealth.models.MOTORTimeline
    :members:

.. autofunction:: pyhealth.models.motor.compute_motor_targets

.. autofunction:: pyhealth.models.motor.load_motor_weights

.. autofunction:: pyhealth.models.motor.normalize_unit
