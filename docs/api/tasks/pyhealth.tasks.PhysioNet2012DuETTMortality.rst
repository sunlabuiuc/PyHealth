pyhealth.tasks.PhysioNet2012DuETTMortality
==========================================

Preprocessing for the PhysioNet 2012 in-hospital mortality reproduction of
`DuETT: Dual Event Time Transformer for Electronic Health Records
<https://proceedings.mlr.press/v219/labach23a.html>`_ (Labach et al., ML4H 2023).
Author: Orlando Xie, UIUC NetID ``ox2``.

Use the existing :class:`~pyhealth.datasets.PhysioNet2012Dataset`; this task
implements a different input representation from the hourly means and irregular
event stream of :class:`~pyhealth.tasks.PhysioNet2012InHospitalMortality`.

Sample contract
---------------

Each eligible ICU record produces one raw sample:

* ``patient_id``: source RecordID, used only to identify and split records.
* ``values``: float32 array of shape ``(n_bins, 36)``, last observation in each
  variable/bin, zero where not observed.
* ``counts``: float32 array of the same shape, containing raw observation
  multiplicities. A measured zero has a positive count. Keep these counts for
  count/presence ablations; derive binary presence with ``counts > 0``.
* ``bin_times``: float32 array of shape ``(n_bins,)``, bin-end times in days
  since admission; the final endpoint of a 48-hour window is 2.0.
* ``static``: float32 array of shape ``(8,)``, ordered as admission Weight, Age,
  Gender, Height, and ICUType=1,2,3,4. Missing descriptors are initially NaN.
* ``mortality``: integer 0 or 1 from ``In-hospital_death``. PyHealth's binary
  label processor adds the trailing dimension when batching.

The 36 dynamic variables follow the authors' torchtime ordering, including
MechVent, excluding Weight. The names are exported in the saved preprocessing
schema. Admission Weight is static; later Weight observations are excluded.
RecordID, SAPS-I, SOFA, length of stay and survival never enter the predictors.

Aggregation and eligibility
---------------------------

The default uses 32 equal bins over the fixed first 48 hours; 16 bins are also
supported. Bins include their left boundary and exclude the right, except that
the final bin includes exactly hour 48. Thus minute 90 starts the second bin
in a 32-bin run. Times are sorted stably; the latest observation wins, and the
last source row wins a tie at the same timestamp. PyHealth's Patient ordering
preserves source rows across the dataset cache.

Blank/unknown parameters, nonfinite values/times, negative dynamic values, and
out-of-window times are excluded before counting. This is an explicit cleanup
policy; negative values other than -1 are not assumed to be documented missing
sentinels. Values are clipped after normalization rather than removed as
outliers. The task skips unknown/nonbinary labels and clean records without
any valid dynamic observations. Use the cohort export for the actual exclusion
list instead of assuming a particular final cohort size.

Training-only preprocessing
---------------------------

First select the clean eligible cohort and save its stratified 70/15/15 patient
split with :func:`~pyhealth.tasks.duett_patient_split`. An optional training cap
(the function default is 2,000 records; the examples pass ``None`` and use the
whole training partition) selects a stratified subset of the training partition,
keeping the complete validation/test partitions fixed. The other training IDs are
retained as ``unused_train``. Input ordering does not affect the seeded split.

Fit :class:`~pyhealth.tasks.DuETTPreprocessor` only on that selected training
subset. It computes feature-wise mean/population standard deviation over
observed last-value bins, and static statistics over finite training
descriptors. Unobserved training features use center 0 and scale 1; constant
features use scale 1. Missing normalized values/descriptors become zero.
Normalized features are clipped to [-5, 5] by default. Counts and bin times
are unchanged. Transform does not mutate the raw sample.

The raw task itself does not learn normalization. Calling ``set_task(task)``
alone yields raw values and possibly NaN static descriptors. The example fits
and applies the explicit preprocessor before exporting model-ready arrays.
For in-memory PyHealth datasets, use ``create_sample_dataset`` on the normalized
training samples and reuse its fitted input/output processors for held-out data.

Additional missingness
----------------------

The task can reproducibly drop raw dynamic observations before aggregation.
This recomputes counts and last values: removing a last observation may expose
an earlier observation in the same bin. Its local RNG is keyed by patient ID
and corruption seed, independently of bin count and count/presence choice.
It does not change global NumPy RNG state. Different removal rates with the
same seed use nested retained-observation sets.

Keep the clean held-out IDs and preprocessing fixed. Set ``keep_empty=True``
so records losing all observations remain in the evaluation cohort. Labels
and static descriptors do not change. The example requires saved clean splits
and preprocessing when exporting a corrupted test partition.

Reproducible example
--------------------

Run from the checkout after an editable installation:

.. code-block:: bash

   python examples/physionet2012_duett_preprocessing.py --synthetic \
       --output-dir .artifacts/duett/synthetic

   python examples/physionet2012_duett_preprocessing.py \
       --root ../data/physionet2012 --download \
       --output-dir .artifacts/duett/32

   python examples/physionet2012_duett_preprocessing.py \
       --root ../data/physionet2012 --bins 16 \
       --splits .artifacts/duett/32/splits.json \
       --output-dir .artifacts/duett/16

   python examples/physionet2012_duett_preprocessing.py \
       --root ../data/physionet2012 --missingness-rate 0.3 --corruption-seed 1 \
       --splits .artifacts/duett/32/splits.json \
       --preprocessing .artifacts/duett/32/preprocessing.json \
       --output-dir .artifacts/duett/missing30_seed1

Outputs are ``train.npz``, ``val.npz``, ``test.npz``, ``splits.json``,
``preprocessing.json`` and ``cohort.json``. Corrupted exports contain only
``test.npz`` plus manifests. NPZ files have numeric/string arrays and can be
loaded with ``numpy.load(path, allow_pickle=False)``. Cohort metadata includes
source fingerprints, cleanup/exclusion counts, split provenance, runtime and
environment versions. Generated data/caches belong outside version control.

All runs share the ``--cache-dir`` default, ``.artifacts/duett/cache``, even
when their output directories differ. Strict validation runs each time, but
generated tables are rebuilt only when their source manifest changes, a table
is missing/modified, or a manifest must be created/repaired. The manifest tracks
selected sets and source filenames, sizes and modification times, including
added/deleted files. Existing pre-manifest tables are rebuilt once. Source
contents are not hashed for this freshness check: edits preserving both size
and modification time require explicit ``prepare_physionet2012``.

The synthetic command is the full loader-to-export smoke check, including
PyHealth's event-cache construction. Fast unit tests separately exercise real
source validation/table preparation (with Dask initialization stubbed) and
in-memory Patient/task/preprocessor/batching integration.

Departures from the reference
-----------------------------

The authors' implementation audited for this contribution is revision
``a99282ce1bd6bae289905d6dfad3c40b1a9256a5``. This task is independently
written and does not copy the authors' source code. It uses fixed 48-hour bins
instead of scaling each patient's bins to their last timestamp; training-only
statistics over observed last-value bins instead of partition-specific raw
observation statistics; population standard deviation and configurable
post-normalization clipping. The explicit stratified split is an alternative
to the original torchtime membership, not an exact recovery of it.

For outliers, Section 5 of the paper specifies a threshold of three median
absolute deviations from the median. The released ``physionet.py`` applies
z-scoring without a clipping operation. This project's configurable clipping
at +/-5 training-fitted standard deviations follows neither of those rules
exactly; it is the explicit preprocessing choice for this study.
The selected bound and this discrepancy are recorded in preprocessing/cohort
metadata. Changing that policy requires regenerating inputs and rerunning
experiments with the same saved patient splits.

Counts include every valid raw measurement row, including repeated values for
the same variable at the same timestamp. For example, two HR rows at minute 10
give count 2, with the last row providing the value. The reference's torchtime
input has one row per timestamp and counts a variable at most once at that
timestamp. This deliberate departure preserves raw observation multiplicity;
it is also recorded in each exported cohort's ``deviations`` metadata.

This example prepares data only. It does not train DuETT or report model metrics.

API reference
-------------

.. autoclass:: pyhealth.tasks.PhysioNet2012DuETTMortality
    :members:
    :show-inheritance:

.. autoclass:: pyhealth.tasks.DuETTPreprocessor
    :members:

.. autofunction:: pyhealth.tasks.build_duett_sample

.. autofunction:: pyhealth.tasks.duett_patient_split
