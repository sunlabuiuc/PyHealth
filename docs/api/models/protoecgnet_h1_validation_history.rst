:orphan:

H1 validation history and research attribution
==============================================

The `full public audit record, with environments, hashes and original failures
<https://github.com/simpsonTsai/PyHealth/blob/77d545733868d94d6e850f8df817f6b7f4eabaac/docs/api/models/protoecgnet_h1_validation_history.rst>`_
is pinned at ``77d54573``. This summary retains outcomes and numerical limits;
shortening documentation does not change arithmetic or discard failures.

Integration records
-------------------

* ``078982d4``: 251 selected tests, 25.92 s.
* ``b2d690ef``: 255 tests, 69.46 s; user Colab source-matched snapshot.
* ``c471b647``: 257 tests, 2 warnings, 57.78 s; user Colab CPU, Python 3.13.18/
  torch 2.14.1+cpu; exact bundle/base ``12fb6598``, clean tree and 15 hashes checked.
* Nested-checkpoint assistant snapshot ``f754383``: 293 tests, 2 warnings,
  30.14 s; Python 3.12/torch 2.14.1+cpu. Its documentation successor ``038face``
  matches the complete tree of Mac ``77d54573``; no new user Colab run is claimed.

The synthetic example checked both stages/projection (12 updates), matching,
freezing, two noise epochs, four sources/arm and strict reload. The 36 new cases
cover nested state preservation/reload, assign modes, metadata, sources and dtypes.
Ruff, isolated Sphinx -W and contribution rules passed. These scoped checks used
no real ECGs, research updates or fold-10 records, and did not rerun the full
repository suite or source audit. Later edits have separate PR records.

Retained precision failures
---------------------------

Colab initially failed collection on an unavailable inline backend; subprocesses
use ``MPLBACKEND=Agg``. A 254-pass/one-failure run observed identical-view FP32
consistency ``6.938893903907228e-18``. The corrected integration budget is
``rtol=0``, ``atol=4*finfo(dtype).eps*max(1,scale)``, MSE ``<=atol**2`` and
weighted MSE ``<=lambda_cons*atol**2``; not a worst-case theorem. Tensor-only
identical-view loss/gradient tests remain exact zero; the guard accepted epsilon/8
and rejected 0.001. No production arithmetic changed.

The historical 1,872 saved-patch audit passed ``atol=2e-05, rtol=2e-04``:
port maxima ``1.2099742889404297e-05`` (control), ``1.043081283569336e-05`` (H1).
The reference's own source reconstruction reported zero; both converted native
strict reloads passed. Global projection search and bitwise parity were not established.

Original raw FP32 sum/GEMM rule:
``abs(actual-expected)<=2e-04+1e-05*abs(expected)``. Control residual
``4.024505615234375e-04`` failed; the reference also failed (``4.2057037353515625e-04``).
Scoped-v2 retained both legacy failures/arm. Separately, 49 high-precision checks/
model passed at unchanged ``atol=2e-04, rtol=1e-05``: accurate sums of rounded
FP32 terms, products of each model's FP32 inputs and cross-model dots. All model/
research arithmetic stayed unchanged; raw FP32 agreement is not claimed.

Separate historical research pipeline
-------------------------------------

Fixed-model fold-10 clean macro AUROC: 0.689971 to 0.707543; AP: 0.056895 to
0.062018; D fell 13.42% under 1% per-lead AC-RMS Gaussian noise. D is contribution
vector L1 change divided by mean L1 magnitude, using all connected prototypes
and a predeclared non-negligible-evidence mask; draws, positive ECG/diagnosis
pairs and diagnoses follow the locked averaging protocol in the full record.

These are not PyHealth Trainer results. One seed/model pair was used; the primary
52-label bootstrap CI was withheld (346/2,000 valid resamples). No significance,
multi-seed robustness or clinical-effectiveness claim follows. The fixed commit
link retains the complete procedures, evidence and original limitations.
