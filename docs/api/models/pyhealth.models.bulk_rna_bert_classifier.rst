pyhealth.models.BulkRNABertClassifier
=====================================

.. autoclass:: pyhealth.models.bulk_rna_bert_classifier.BulkRNABertClassifier
   :members:
   :show-inheritance:

Fine-tuning uses the original BulkRNABert TCGA checkpoint with ordered,
binned expression profiles. The ``last_block`` configuration freezes the
embeddings and first three blocks; ``full`` trains the encoder and head;
``frozen`` trains only the head. All modes exclude the unused masked-language
modeling head. CUDA execution requires a fused SDPA backend and BF16.

See ``examples/tcga_rna_seq_tcga_cancer_classification_bulk_rna_bert_classifier.py``
for a synthetic example and instructions for running the real-data experiment.
