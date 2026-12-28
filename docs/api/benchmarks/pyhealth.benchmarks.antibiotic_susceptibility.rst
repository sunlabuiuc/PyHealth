Antibiotic susceptibility benchmark
====================================

Run the synthetic smoke benchmark from the repository root after installing
PyHealth in editable mode::

    python examples/antibiotic_susceptibility_benchmark.py --output-dir leaderboard/research/rq7

The synthetic results check the pipeline, not clinical performance. The
runner keeps all samples from a patient together in each bootstrap draw.
Each seed reports the number of test samples and distinct patients, and
``ci_resampling`` identifies the resampling unit. No patient IDs are exported.

.. autofunction:: pyhealth.benchmarks.antibiotic_susceptibility.run_antibiotic_susceptibility_benchmark

.. autofunction:: pyhealth.benchmarks.antibiotic_susceptibility.generate_synthetic_mimic4_microbiology
