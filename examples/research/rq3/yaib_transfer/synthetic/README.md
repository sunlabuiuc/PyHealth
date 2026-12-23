# Offline integration test for the five-task interval runner

This test exercises the point-only and interval command lines using synthetic task substitutes. No dataset, fitted model, download, training command or earlier runner is required. The bundled task entry points are never executed.

## Run from the unpacked runner root

Keep the 38 base files and four test files together as supplied. The driver checks the manifest for this exact revision. Verify the checkout and compare both manifest hashes with the values in the repository run instructions. Use Linux, a private temporary directory on a filesystem supporting POSIX directory rename, and an existing Python 3.12 environment with NumPy available under the interpreter's standard site-packages directory. The test uses one allowed CPU. Run offline.

For exact source reproduction, set `TREE` to the absolute path of a trusted local PyHealth checkout of commit `dfa5e53c6728bce0570c1979353c87c94869f61d`. Set `TMPDIR` to an existing private writable directory outside the package and checkout.

```sh
sha256sum --check SHA256SUMS
sha256sum --check SYNTHETIC.sha256
python3.12 -IBS synthetic/integration.py --tree "$TREE"
```

Require a zero exit and the final message `PASS private scratch removed and original digests unchanged`. A missing or mismatched file is a failure. Use the intended source and package versions. Do not regenerate the pins to make a mismatch pass.

## What this checks

The driver verifies the original manifest, every listed file, the three additions and the 13 transfer and three core source files. It rechecks copies before use. In a disposable directory it assembles a runner with the original launcher, validators, paired writer, task summary functions and pinned source. Empty package initializers isolate the three native benchmark modules. The test substitutes only generated inputs, a corresponding placeholder checksum list and synthetic worker entries. The original launcher still verifies source and staged inputs. No real dataset root is accepted.

The test compares all five point files, ten native results and the common audit content across both modes and an interval-only perturbation. It checks all 32 direction and metric summaries, their five file digests, and suppression on both sides of the 1,900-of-2,000 threshold. Two deliberately undefined comparisons yield 94 of 96 paired synthetic comparisons. The test also rejects missing and damaged files, verifies failure cleanup after partial and late writes, checks reservation rollback and preserves an existing result directory.

The fixture uses deterministic stand-ins for fits and predictions. It constructs artificial draws to exercise the interval summaries. The perturbation changes only the synthetic draw stream. The stale-output check uses a test-only ownership marker. These checks cannot establish training behavior, patient-level resampling accuracy, authenticity of untrusted workers or clinical performance. The test creates no persistent leaderboard or evaluation results. Full-package release integrity, checkout provenance and operating-system isolation remain the maintainer's responsibility.
