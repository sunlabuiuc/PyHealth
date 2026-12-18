LOINCRetriever
==============

.. autoclass:: pyhealth.models.loinc_retriever.LOINCRetriever
    :members:

The model reproduces the cosine retrieval step in
`Tu et al. (2022), Section 3.6 <https://proceedings.mlr.press/v193/tu22a.html>`_.
It accepts representations from a caller-provided encoder and returns ranked
catalog row indices. Keep a mapping from those row indices to terminology codes.
The bundled example uses synthetic lab descriptions and a TF-IDF encoder.
