Antibiotic susceptibility benchmark
====================================

Run the synthetic smoke benchmark from the repository root after installing
PyHealth in editable mode::

    python examples/antibiotic_susceptibility_benchmark.py --output-dir leaderboard/research/rq7

The synthetic results check the pipeline, not clinical performance. The
runner keeps all samples from a patient together in each bootstrap draw.
Each seed reports the number of test samples and distinct patients, and
``ci_resampling`` identifies the resampling unit. No patient IDs are exported.

Each antibiotic and model has its own ``result.json``. The RQ7 report reads
susceptibility AUROC, AUPRC and ECE from ``metadata.seeds``; ``metrics`` holds
the cross-seed summaries. Synthetic versions start with ``synthetic-``. The
default clinical report excludes these tasks. To inspect a synthetic run,
use a separate report config with the exact dataset, task and model directory
names, for example ``mimic4_synthetic/antibiotic_susceptibility_cefepime``
and ``LogisticRegression``.

The patient bootstrap intervals stay in ``per_seed``. They are not bootstrap
draws for comparing model ranks. Resistance alerts use the opposite class
and remain separate in ``per_seed`` and ``summary``.

.. autofunction:: pyhealth.benchmarks.antibiotic_susceptibility.run_antibiotic_susceptibility_benchmark

.. autofunction:: pyhealth.benchmarks.antibiotic_susceptibility.generate_synthetic_mimic4_microbiology
