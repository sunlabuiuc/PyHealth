KEEP ancestor roll-up and clinical histories
===========================================

Build the uncut SNOMED Disease traversal graph from a local OMOP vocabulary.
The processor cutoff controls retained targets while deeper sources remain
traversable. Entirely edgeless base graphs are unsupported by KnowledgeGraph.

.. autofunction:: pyhealth.tasks.keep.build_keep_omop_ancestor_rollup
