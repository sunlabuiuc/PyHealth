pyhealth.models.T5NLI
=====================

We wrote this model to reproduce the MedNLI experiments in Li et al. (2025),
`Are Clinical T5 Models Better for Clinical Text?
<https://proceedings.mlr.press/v259/li25a.html>`_. It fine-tunes T5, FLAN-T5
or Clinical-T5 to write out the label word. At prediction time it can either
generate freely (greedy) or pick whichever label word the model finds most
likely (constrained).

.. autoclass:: pyhealth.models.T5NLI
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.models.t5_nli.replace_deid_tags
