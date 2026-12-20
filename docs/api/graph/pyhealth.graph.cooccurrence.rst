.. Author: lee-leonardo (NetID: ll37)

.. _patient-cooccurrence:

Co-occurrence matrices
======================

Use :func:`~pyhealth.graph.cooccurrence.build_cooccurrence` to count pairs
within groups. Choose how repeated IDs contribute before counting.

* **Binary** (default) counts each pair once per group. Repeated IDs raise
  ``ValueError``. Use ``set(codes)`` to count presence. The diagonal counts
  groups containing each ID.
* **Occurrence** multiplies the two frequencies in each group and sums
  across groups. An ID seen three times in one group adds nine to its
  diagonal entry.

.. code-block:: python

    from pyhealth.graph.cooccurrence import build_cooccurrence

    groups = [["A", "A", "B"], ["A"], []]
    counts = build_cooccurrence(
        (set(codes) for codes in groups), concept_ids=["A", "B"]
    )
    assert counts.to_dense().tolist() == [[2, 1], [1, 1]]

    occurrences = build_cooccurrence(
        groups, concept_ids=["A", "B"], count_mode="occurrence"
    )
    assert occurrences.to_dense().tolist() == [[5, 2], [2, 1]]

Inputs and output
-----------------

Pass unique, nonempty strings in ``concept_ids`` in the order you want on
both axes. Unobserved IDs keep zero rows and columns. Unknown IDs raise
``ValueError``. For a mapping from group IDs to codes, pass its ``values()``.

Counting runs once over the groups on CPU. The default output is a
symmetric, coalesced ``torch.sparse_coo`` int64 tensor. Use
``layout=torch.strided`` for a dense matrix, ``device`` to place the result
and ``include_diagonal=False`` to zero the diagonal in either mode.

Transforms
----------

``transform(counts, group_count)`` runs once after diagonal selection on
the requested device and layout. It must preserve shape and axis order.
The group count includes empty groups when computing the mean below.

.. code-block:: python

    import torch

    def mean_contribution(counts, group_count):
        return counts.to(torch.float64) / max(group_count, 1)

    means = build_cooccurrence(
        [{"A", "B"}, {"A"}, set()],
        concept_ids=["A", "B"],
        transform=mean_contribution,
    )
    assert means.to_dense().tolist() == [[2 / 3, 1 / 3], [1 / 3, 1 / 3]]

For prevalence-based transforms, use binary counts with the diagonal retained.

Examples and integrations
-------------------------

See the `KEEP preprocessing example <https://github.com/sunlabuiuc/PyHealth/blob/master/examples/keep_mimic_preprocessing.py>`_
for patient-history preparation and :doc:`../models/pyhealth.models.EviCare`
for relational-evidence integration.

API reference
-------------

.. autofunction:: pyhealth.graph.cooccurrence.build_cooccurrence
