pyhealth.datasets.TCGAPanCancerDataset
======================================

Pan-cancer dataset built from open-access data in the NCI Genomic Data
Commons (GDC) for The Cancer Genome Atlas (TCGA). Each patient has a
``clinical`` event (demographics, cancer type, survival time and an event
indicator), an ``expression`` event (log2 TPM of the most variable
protein-coding genes, averaged over tumor samples) and an optional
``reports`` event with pathology report text from the public TCGA-Reports
corpus.

The raw inputs are the standard GDC Data Portal downloads: a clinical TSV, a
sample sheet and the STAR gene counts files. They are converted to tidy
tables on first use. Only open-access data is used.

Unlike :class:`~pyhealth.datasets.TCGARNASeqDataset`, which loads a
precomputed CSV of BulkRNABert embeddings, this dataset is built from the
raw GDC files and adds demographic, cancer-type and pathology report data.

Reproduces the data setup of Song et al., "Multimodal Cancer Modeling in the
Age of Foundation Model Embeddings", ML4H 2025
(https://arxiv.org/abs/2505.07683).

.. autoclass:: pyhealth.datasets.TCGAPanCancerDataset
   :members:
   :undoc-members:
   :show-inheritance:
