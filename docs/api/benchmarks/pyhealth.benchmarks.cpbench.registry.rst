.. _cpbench-registry:

pyhealth.benchmarks.cpbench.registry
====================================

The dataset registry declares which datasets CPBench can run on and how each one is
built. The declarations live in ``pyhealth/benchmarks/cpbench/configs/datasets.yaml``
and contain structure only: the PyHealth dataset class, default tables, constructor
arguments, a ``root_marker`` that proves a path is the right dataset, and the shift
axes the data supports. No machine-specific path is ever part of the package.

Where the data lives
--------------------

A dataset root is looked up, in order, from:

1. the ``roots`` mapping passed to the function,
2. a ``CPBENCH_ROOT_<NAME>`` environment variable, for example
   ``CPBENCH_ROOT_MIMIC4``,
3. a local YAML file, named by ``CPBENCH_DATA_ROOTS``, that maps dataset names to
   paths.

Keep the YAML file outside the repository:

.. code-block:: yaml

    mimic4: /data/physionet.org/files/mimiciv/3.1
    eicu: /data/physionet.org/files/eicu-crd/2.0
    tuev: /data/TUH/tuh_eeg_events/v2.0.0/edf

A root that does not exist, or that lacks the dataset's ``root_marker``, raises
``DatasetRootError`` before anything is loaded.

Persistent caches
-----------------

Large datasets take hours to load, so every load uses an explicit cache directory:
``cache_root=...`` or ``CPBENCH_CACHE_DIR``. There is no default, because PyHealth
would otherwise place the cache under the home directory. PyHealth keys each cache
on the dataset root, tables, config and ``dev`` flag, so the event table is built
once and reused by every later run. ``load_dataset`` uses
``<cache_root>/<name>/<profile>``.

Each entry names a class of ``pyhealth.datasets``, whose own documentation gives the
source of the data and the terms of access.

Profiles
--------

``smoke`` loads PyHealth's ``dev=True`` subset and is meant for exercising the full
pipeline cheaply. ``full`` loads everything. Smoke results are for debugging only.

Use in evaluations
------------------

``dataset_block`` returns the ``{"class", "params"}`` block an ``Evaluation``
expects. It omits ``cache_dir``: ``CPBench().evaluate(..., cache_dir=...)`` already
gives a ``BaseDataset`` that directory as its dataset cache. Without a
``cache_dir`` there, add one to ``params`` yourself or PyHealth uses its default
cache under the home directory.

.. code-block:: python

    from pyhealth.benchmarks import Evaluation
    from pyhealth.benchmarks.cpbench.registry import dataset_block, check_roots

    print(check_roots())  # which datasets resolve on this machine, and why not

    block = dataset_block("mimic4", profile="smoke")
    # Evaluation({"dataset": block, "task": ..., "model": ..., ...})

The resolved root appears in ``params``, so the same dataset mounted at different
paths gives different Evaluation ids.

Adding a dataset
----------------

Add an entry to ``datasets.yaml``. Unknown keys, missing keys and duplicate names
raise when the file loads, and the registry tests check that the class exists and
accepts the declared arguments.

API Reference
-------------

.. autofunction:: pyhealth.benchmarks.cpbench.registry.list_datasets

.. autofunction:: pyhealth.benchmarks.cpbench.registry.load_specs

.. autofunction:: pyhealth.benchmarks.cpbench.registry.get_spec

.. autofunction:: pyhealth.benchmarks.cpbench.registry.resolve_root

.. autofunction:: pyhealth.benchmarks.cpbench.registry.resolve_cache_root

.. autofunction:: pyhealth.benchmarks.cpbench.registry.check_roots

.. autofunction:: pyhealth.benchmarks.cpbench.registry.dataset_block

.. autofunction:: pyhealth.benchmarks.cpbench.registry.load_dataset

.. autoclass:: pyhealth.benchmarks.cpbench.registry.DatasetSpec
    :members:
    :undoc-members:
