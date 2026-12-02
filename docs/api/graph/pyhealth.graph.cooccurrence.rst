.. Author: lee-leonardo (NetID: ll37)

.. _patient-cooccurrence:

Co-occurrence matrices
======================

:func:`~pyhealth.graph.cooccurrence.build_cooccurrence` counts concepts within
caller-defined groups, such as patients. By default it returns a symmetric,
coalesced PyTorch sparse COO int64 tensor. Each input entry is a separate group, even
when two entries contain identical concepts.

Counting modes
--------------

Choose what repetitions mean before counting. With the diagonal included:

.. list-table::
   :header-rows: 1
   :widths: 18 42 40

   * - ``count_mode``
     - Contribution from one group
     - Diagonal
   * - ``"binary"`` (default)
     - One per pair of present concepts; repeated IDs raise ``ValueError``
     - Number of groups containing the concept
   * - ``"occurrence"``
     - Product of the two within-group concept frequencies
     - Sum of squared within-group frequencies

For patient histories, explicitly convert codes to sets when presence is
intended. Mapping several diagnoses to one vocabulary concept can introduce
repetitions; the counter does not silently choose to discard them.

.. code-block:: python

    from pyhealth.graph.cooccurrence import build_cooccurrence

    histories = [["A", "A", "B"], ["A"], []]
    counts = build_cooccurrence(
        (set(codes) for codes in histories), concept_ids=["A", "B"]
    )
    assert counts.to_dense().tolist() == [[2, 1], [1, 1]]

    occurrences = build_cooccurrence(
        histories, concept_ids=["A", "B"], count_mode="occurrence"
    )
    assert occurrences.to_dense().tolist() == [[5, 2], [2, 1]]

Binary mode computes ``B.T @ B`` for binary group-by-concept incidence B.
Occurrence mode computes ``X.T @ X`` for within-group frequencies X. It does
not count temporally adjacent events or distinct unordered event pairs.
In particular, a concept repeated n times contributes ``n ** 2`` on its
diagonal, rather than patient prevalence or ``n * (n - 1) / 2``.

Input and output contract
-------------------------

``concept_ids`` supplies the exact order of both axes, including zero rows
for unobserved concepts. IDs must be unique, nonempty strings; unknown input
concepts raise ``ValueError``. Each group may be a set, list, tuple or
generator. Binary inputs must contain unique IDs. Bare strings, bytes and
mappings are rejected as groups. Both the groups and their contents are
consumed once; empty groups still count toward the cohort size.

Counting runs on CPU and requires no CUDA. ``device`` selects the output
tensor's device. ``include_diagonal=False`` removes all same-concept entries
in either mode, including contributions from repeated occurrences.

``layout=torch.strided`` selects vectorized PyTorch accumulation into a full
dense CPU int64 tensor. The default remains
``torch.sparse_coo`` for sparse accumulation and output. Both paths share
input validation, counting modes and axis order; dense counting does not
construct a sparse intermediate.

Transforming counts
-------------------

``transform`` receives the requested layout after diagonal selection and the
number of groups, including empty groups. It runs once on the output device;
COO input is coalesced. Transforms using COO accessors require the default
layout; dense output requires a transform accepting a dense tensor.
For example, divide by the group count to obtain mean per-group contributions:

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

Prevalence-based transforms such as patient PPMI require binary counts with
the diagonal retained. Occurrence diagonals are not patient prevalences.
Transforms must preserve the matrix shape and axis order.

KEEP and EviCare
---------------

``examples/keep_mimic_preprocessing.py`` selects codes occurring in at least
two distinct admissions per patient, then uses binary counting with a zero
diagonal and converts to SciPy CSR float32. Install this checkout with
``pip install -e .`` before running or importing the example.

EviCare's ``CooccurrenceGraph.fit`` retains the shared builder's dense binary
tensor directly and exposes a NumPy view sharing its CPU storage. Vocabulary,
label handling and raw-count partner queries are preserved.

API reference
-------------

.. autofunction:: pyhealth.graph.cooccurrence.build_cooccurrence
