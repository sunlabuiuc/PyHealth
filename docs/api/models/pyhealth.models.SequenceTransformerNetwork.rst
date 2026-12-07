pyhealth.models.SequenceTransformerNetwork
==========================================

Sequence Transformer Networks for clinical time series
(`Oh, Wang and Wiens, MLHC 2018 <https://proceedings.mlr.press/v85/oh18a.html>`_):
Per-sample time warp and value shift/scale, followed by a 1D CNN.
See ``examples/mimic3_mortality_sequence_transformer.py`` for the demo experiment.
It uses YAIB ICU mortality with hourly bins 0 through 24, rather than the
paper's 48-hour in-hospital mortality task. Only the dynamic features are used.
The demo results test the implementation and do not reproduce the paper's
full-data benchmark.

The localizer uses the 1D convolutions shown in the paper; the authors' released
code uses 2D convolutions. This implementation also uses a continuous leaky clamp
and dropout after the classifier's hidden layer. These choices differ from the
released code and are described in the model docstring.

Running the demo
----------------

Install PyHealth from the checkout and unpack the `MIMIC-III demo v1.4
<https://physionet.org/content/mimiciii-demo/1.4/>`_. From the repository
root, run the following commands with the path to the unpacked CSV files.

.. code-block:: bash

    python -m pip install -e .
    python examples/mimic3_mortality_sequence_transformer.py --root /path/to/demo
    python examples/mimic3_mortality_sequence_transformer.py --root /path/to/demo --study matched-dropout

The default study compares six configurations. With ``--study matched-dropout``,
both the baseline CNN and the full STN use dropout 0.2.
The example's module docstring contains the scores from both studies.
Each study writes its own local JSON with per-run scores, split counts, and
training settings. Pass ``--output`` to choose another file.

The model uses hourly measurements and missing-value indicators in this
experiment. The example drops the entire static field because height and
weight summaries can include measurements recorded after the input window.
The YAIB eligibility rules still use measurement gaps from the whole stay.

API
---

.. autoclass:: pyhealth.models.SequenceTransformerNetwork
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.SequenceTransformerLayer
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.models.temporal_sample
