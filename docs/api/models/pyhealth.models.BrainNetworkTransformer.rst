pyhealth.models.BrainNetworkTransformer
=======================================

Overview
--------

Brain Network Transformer (BNT) classifies a brain network given as a square
connectivity matrix. Each region is a node whose features are its row of the
matrix; a transformer runs over the nodes, and an orthonormal clustering
readout (OCRead) pools them into soft clusters before a small classifier. It
takes the ``connectivity`` field of
:class:`~pyhealth.tasks.ABIDEAutismClassification` and reads the number of
nodes from the data. The default 100 clusters need at least 100 features per
node, so they suit cc200 and larger atlases; for a smaller graph, pass
``layer_sizes`` with fewer clusters.

The defaults are the authors' configuration: two transformer layers with 4
heads, the second pooling the nodes into 100 clusters with frozen orthonormal
centres. The attention weights of the last forward pass are available from
:meth:`~pyhealth.models.BrainNetworkTransformer.get_attention_weights`, and
the cluster assignments from ``forward(..., return_assignments=True)``.

``examples/fmri/abide_autism_bnt.py`` trains it on ABIDE next to the GCN and
logistic regression baselines, and ``examples/fmri/bnt_parity_check.py``
compares this implementation with the official one. The parity check needs a
clone of the official repository and ``omegaconf``, so it is not run in CI.

Paper: X. Kan, W. Dai, H. Cui, Z. Zhang, Y. Guo, C. Yang, `Brain Network
Transformer <https://arxiv.org/abs/2210.06681>`_, NeurIPS 2022. Official
code: https://github.com/Wayfear/BrainNetworkTransformer (MIT License).

API Reference
-------------

.. autoclass:: pyhealth.models.BrainNetworkTransformer
    :members:
    :undoc-members:
    :show-inheritance:
