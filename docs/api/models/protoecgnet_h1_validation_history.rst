:orphan:

H1 validation history and research attribution
==============================================

This page retains the validation, numerical failures, tolerance rules and research
attribution previously included in PR #1620. Results belong to their named source
revisions and execution environments. Moving this record does not change model,
prediction, training, loss or research-metric arithmetic.

Checkpoint follow-up: assistant CPU verification
------------------------------------------------

The checkpoint follow-up was prepared against the public rebased revision
``c471b64745229d1768faa75c7f65182305268c48``. Its initial assistant source snapshot
is ``f754383487a13ea41178ce9933a51b3bd804e6bb``; this is an assistant-local snapshot,
not a claim that the contributor pushed that commit or reran it on Colab.
Subsequent source edits only relocate this documentation and add this page.

The selected CPU suite passed **293 tests**, with two existing warnings, in
**30.14 seconds** using Python 3.12 and PyTorch 2.14.1+cpu. This comprises the
previous 257 selected cases plus 36 new recursive-checkpoint cases. The earlier
failing regression is retained in the companion verification package. The full
repository suite and historical real-checkpoint audit were not rerun.

The new cases cover multilevel parent modules, ``assign=False`` / ``assign=True``,
bound and unbound targets, malformed metadata/source records, missing metadata,
and destination dtype mismatch. They compare rejected-load tensors, metadata,
source records, parameter identities, ``requires_grad`` and training modes, and
check valid nested reloads. H1 metadata and incoming binding validation happen
before H1 writes. There is no transaction across parent/sibling modules or
unrelated PyTorch tensor-copy errors.

Ruff lint/format, the isolated Sphinx dummy build with warnings as errors, the
official contribution-rules checker and diff checks passed. No real ECGs,
historical research checkpoints, research optimizer updates or fold-10 records
were used. The synthetic example remains an integration check.

Tested checkpoint-fix source SHA256 values (unchanged by documentation relocation):

.. code-block:: text

   707919df0de8b52c85c3ebcd35fdd624fd4208022e9f7590ceb578af08a60de0  pyhealth/models/protoecgnet_h1.py
   d282a012d993293cd582c767ac7144a8d67aae70eece9b11e60fab6f9b0323af  tests/core/test_protoecgnet_h1_checkpoint.py

Earlier public record: c471b647 and prior revisions
---------------------------------------------------

The following retains the earlier published validation/research record. Its
257-test Colab result, example execution and source identity describe c471b647;
they are not a fresh Colab run of the checkpoint follow-up. The 251-test and
255-test records precede c471b647. Historical audits below use separate research
artifacts; they were not repeated by the synthetic checkpoint tests.

Validation and manual example
-----------------------------


**Validated rebased revision:** ``c471b64745229d1768faa75c7f65182305268c48``
**Integrated upstream base:** ``12fb6598c0e965d7b4affa4ebf3baed745da4756``
**Execution environment:** Google Colab CPU, Python 3.13.18 / PyTorch 2.14.1+cpu.
**Selected suite:** **257 passed**, 2 existing warnings, **57.78 seconds**.

The Colab run checked out the actual rebased Mac commit imported from a Git bundle, with the pinned upstream base as its prerequisite. Verification confirmed the commit, Git tree (``00132ddfadcd3cbc4f453506d7fdf9e148e1dab4``), clean checkout, and all 15 contribution-file SHA256 hashes. The suite includes two tests newly added upstream; the six H1 test files are unchanged from the preceding review-follow-up revision. The upstream registration contents and default-preserving branch factory were also checked against the integrated base. The Mac handled Git/source management; tests ran on Colab.

The relocated two-arm Trainer example completed joint → projection → classifier refit: two joint epochs and one refit epoch per arm, 12 synthetic optimizer updates in total. Initial bank/classifier hashes and actually consumed paired streams matched across arms. Joint classifier freezing, refit feature/prototype/BN freezing, four synthetic projection sources per arm, two noise epochs, source binding, strict reload, and the documented ``comparison.json`` fields passed. The edited API page passed Sphinx 8.2.3's isolated dummy build with warnings treated as errors. The official PR contribution-rules checker passed against the integrated base. Ruff lint and formatting checks passed for the four Python files touched by the review follow-up.

The follow-up adds four known-answer cases at ``proto_dim=512`` for scale 13 and normalization epsilon, cites the PhysioNet PTB-XL source, moves the example beside the existing PTB-XL ECG examples, and summarizes API historical records while retaining their details below. It also corrects an existing integration test's exact-zero assumption for batched FP32 execution; the failure and replacement criterion are documented in the expandable record below.

This run used no real ECGs, historical research checkpoints, research optimizer updates, or fold-10 records, and did not rerun the 1,872 historical source-patch audit. The complete repository test suite was not run as part of this Colab verification. Public GitHub CI is tracked separately in this PR's Checks tab for the current head. The earlier 251-test (``078982d4``) and 255-test (``b2d690ef``) records predate this rebase.

Follow-up test portability and Colab environment record
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


An initial Colab attempt stopped during test collection because the notebook's inherited Matplotlib inline backend was unavailable in the isolated environment. Verification subprocesses now explicitly use ``MPLBACKEND=Agg``.

The next attempt ran all 255 selected tests: **254 passed and one failed** because ``test_identical_views_have_zero_consistency`` required exact scalar zero after a full FP32 model forward. Its observed consistency loss was **6.938893903907228e-18**. The corrected test first checks clean/noisy similarities with ``rtol=0`` and ``atol=4 * torch.finfo(dtype).eps * max(1, branch.scale)``, then bounds nonnegative unweighted MSE by ``atol**2`` and weighted MSE by ``lambda_cons * atol**2``. This is a declared small machine-precision budget at the bounded score scale, not a worst-case error theorem. The objective-only test for exactly identical similarity tensors still requires exact zero loss and gradients. An assistant-side isolated guard probe accepted an epsilon/8 score perturbation and rejected a 0.001 perturbation; the subsequent user Colab run passed all 255 tests.

These changes affect test assertions and the verification environment only. No production loss is clamped or rounded, and model, training, prediction and research-metric arithmetic are unchanged. Both original Colab failure records were retained. This test correction is separate from the historical checkpoint-import FP32 audit below.


Install into a compatible Python environment:

.. code-block:: bash

   python -m pip install -e ".[ptbxl]" pytest


Run the selected automated tests:

.. code-block:: bash

   python -m pytest -q \
     tests/core/test_protoecgnet.py tests/core/test_ptbxl.py \
     tests/core/test_protoecgnet_h1.py tests/core/test_protoecgnet_h1_model.py \
     tests/core/test_protoecgnet_h1_data.py tests/core/test_protoecgnet_h1_checkpoint.py \
     tests/core/test_protoecgnet_h1_reference.py tests/core/test_protoecgnet_h1_example.py


Run the manual pipeline example using a new output directory:

.. code-block:: bash

   python examples/ecg/ptbxl/ptbxl_multilabel_classification_protoecgnet_h1.py \
     --output-dir /tmp/h1_pr_synthetic_demo


**Input:** no real-data path; the program generates 8 training and 4 validation ECG fixtures with two ordered labels, using seed 598. **Expected observations:** both arms complete joint → projection → refit; ``comparison.json`` reports ``scope="synthetic_pipeline_demo"``, ``fold10_used=false``, and ``matched_initialization_and_consumed_batches=true``. Each arm reports ``joint_classifier_frozen=true``, ``refit_feature_state_frozen=true``, ``noise_epochs_completed=2``, ``projection_covered=projection_total=4``, and ``strict_reload=true``. The output also includes a Markdown comparison, validation predictions, illustrative source evidence, and reloadable checkpoints. Toy AUROC/AP values are not acceptance thresholds or research effectiveness claims.

Research results and attribution
--------------------------------


D is the L1 difference between clean and noisy signed prototype-contribution vectors, divided by the mean of their L1 magnitudes. It includes all classifier-connected prototypes and is summarized over ground-truth-positive ECG–diagnosis pairs, averaging draws within pairs, ECGs within diagnoses, and then diagnoses equally. The summary uses the predeclared common eligibility mask to exclude near-zero evidence. A lower D means the fixed model's evidence changes less under the specified noise; it does not assess whether the explanation is clinically correct.

In the original research pipeline's fixed-model fold-10 evaluation, clean macro AUROC increased from **0.689971** (paired lambda zero) to **0.707543** (H1), and the predeclared normalized signed-contribution instability measure **D decreased by 13.42%** under 1% per-lead AC-RMS Gaussian noise. These are historical custom-pipeline results, **not PyHealth Trainer results**: they use one training seed and one fixed model pair, and the primary 52-label bootstrap CI was withheld under the locked validity rule (346/2,000 valid resamples); they do not establish statistical significance, multi-seed robustness, or clinical effectiveness.

Source compatibility and FP32 limits
------------------------------------


The scoped checkpoint-import audit passed all **1,872 recorded-source patch checks within declared numerical tolerances**, and native strict reload passed for both converted checkpoints. It did not repeat the global projection search or establish bitwise equivalence.

An earlier raw FP32 contribution-sum comparison failed, and the reference implementation also failed the same bound. The documented follow-up audit retained these failures and separately verified high-precision algebraic reconstruction without changing model, prediction, or research-metric arithmetic. The details below preserve the residuals, tolerance rules, and post-failure audit revision.

Numerical record: original-source audit, port reconstruction errors, FP32 v1 failures, and scoped-v2 checks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


These historical checkpoint audits used separately retained research artifacts; the public synthetic tests and example provide the reproducible checks included in this PR.

The original research implementation reported zero maximum source-patch reconstruction error for all **1,872** recorded patches in its own audit. In the separate scoped PyHealth checkpoint-import audit, all **1,872** patches passed the declared numerical checks: maximum absolute errors were **1.2099742889404297e-05** for the control and **1.043081283569336e-05** for H1, with ``atol=2e-05``, ``rtol=2e-04``. This verifies recorded-source compatibility within scope, not bitwise equivalence or a repeat of the global projection search. Native strict reload passed for both converted checkpoints.

The original v1 audit stopped on the control's clean contribution-sum comparison: maximum absolute residual **4.024505615234375e-04**, with the per-element rule ``abs(actual - expected) <= 2e-04 + 1e-05 * abs(expected)``. A subsequent diagnostic also found the reference's own clean FP32 sum/GEMM comparison failed (maximum residual **4.2057037353515625e-04**).

The explicitly documented **post-failure scoped-v2 audit** retains the clean/noisy legacy failures for both arms. It keeps the original forward/logit/contribution/loss/gradient checks and tolerance numbers, and separately compares accurately accumulated existing rounded FP32 contribution terms with accurately accumulated products of the same model's FP32 inputs, plus the cross-model high-precision dot products. Those reconstruction gates use the unchanged ``atol=2e-04``, ``rtol=1e-05``; **49 required checks per model passed**, while the two legacy failures per model remain failures. Model, prediction, and research-metric arithmetic were unchanged. Raw FP32 sum/GEMM agreement at the original bound is not claimed.

Additional historical research record (the separate custom pipeline, not the synthetic Trainer example): clean macro AP was **0.056895** for the paired control and **0.062018** for H1. The research execution-manifest SHA256 was ``524958b9b1223db6f4ef098859118d3f0297b99dc4975a1fc4c9fbb964136d6b``. These single-seed historical findings retain the limitations stated above.
