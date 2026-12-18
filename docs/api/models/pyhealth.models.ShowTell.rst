pyhealth.models.ShowTell
========================

Show-and-Tell CNN-RNN report generator (Vinyals et al., CVPR 2015), the neural
baseline of Boag et al., "Baselines for Chest X-Ray Report Generation"
(`PMLR 116:126-140 <https://proceedings.mlr.press/v116/boag20a.html>`_). An
image feature vector (or an image, through a DenseNet-121 encoder) is projected
to the word-embedding size and fed as the first input of an LSTM, which writes
the report one token at a time. Training uses teacher forcing with scheduled
sampling; decoding is greedy or beam search with a length bonus. Use it with
:class:`~pyhealth.tasks.CXRReportGeneration`.

The paper's non-neural baselines are plain classes with ``fit`` and
``generate``, since they are not trained by gradient descent: random
retrieval, nearest-neighbor retrieval (with an optional k-NN consensus report)
and a conditional n-gram model built from each image's nearest neighbors.
See ``examples/mimic_cxr_report_generation_show_tell.py`` for the full
pipeline and the ablations.

.. autoclass:: pyhealth.models.ShowTell
    :members:
    :undoc-members:
    :show-inheritance:

Baselines
---------

.. autoclass:: pyhealth.models.RandomReportRetrieval
    :members:

.. autoclass:: pyhealth.models.NearestNeighborReportRetrieval
    :members:

.. autoclass:: pyhealth.models.ConditionalNGramReportGenerator
    :members:
