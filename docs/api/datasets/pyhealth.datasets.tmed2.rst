pyhealth.datasets.TMED2Dataset
==============================

TMED-2 is a research dataset of transthoracic echocardiograms. This loader
uses the 599 studies in its view-and-diagnosis-labeled subset. An image can
belong to this subset even when its individual anatomical view is unannotated.

Obtain the release from the `Tufts project site <https://tmed.cs.tufts.edu/>`_
and point ``root`` to the extracted release. The loader supports flat
``labeled`` and ``unlabeled`` folders with study-prefixed filenames, the
``structured`` layout, and merged study folders. It reads the reference label table
and all three official partition CSVs from the ``data_info`` directory of
the `SAMIL repository <https://github.com/tufts-ml/SAMIL>`_.

.. code-block:: python

    from pyhealth.datasets import TMED2Dataset

    dataset = TMED2Dataset(
        root="/data/TMED2Release",
        metadata_dir="/code/SAMIL/data_info",
        cache_dir="/cache/pyhealth",
        split_seed=0,
    )
    train, val, test = dataset.set_task(split=dataset.official_split)

Split seeds 0, 1 and 2 correspond to paper splits 1, 2 and 3 respectively.
No images are copied into the PyHealth cache. Access to the underlying PNGs
is still required when iterating batches.

.. autoclass:: pyhealth.datasets.TMED2Dataset
    :members:
