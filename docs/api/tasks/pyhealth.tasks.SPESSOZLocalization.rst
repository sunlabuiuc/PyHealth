pyhealth.tasks.SPESSOZLocalization
==================================

Seizure onset zone localization from single-pulse electrical stimulation
responses on the CCEP ECoG dataset, after Norris et al. (2024).

For each session the task averages the trials of each stimulated pair
(1 to 150 Hz band-pass, baseline from -1 to -0.1 s, first 9 ms dropped,
window to 1 s), caches the averages, and builds one sample per stimulated
ECoG electrode. The tokens of a sample depend on ``paradigm``:

- ``"divergent"``: the responses that stimulating the electrode evokes in
  the other electrodes
- ``"convergent"``: the responses of the electrode to the stimulation of the
  other electrodes
- ``"combined"``: both, divergent tokens first

Responses of electrodes within ``exclude_mm`` (13 mm in the paper) of the
stimulation are left out. The label is 1 when the electrode is in the
clinically determined seizure onset zone. This zone is not a verified
epileptogenic zone. The resected tissue is never used, since it is only
known after surgery. Patients without a stimulated electrode in the seizure
onset zone are skipped.

Samples of one patient share their responses, so split by patient with
``split_by_patient`` or ``PatientSplit``, never by sample. The signal is not
standardised: compute the mean and standard deviation on the training
patients only.

Choices the paper leaves open, set with parameters: which member of a pair
receives its responses (``stim_member``), the smallest number of trials
(``min_trials``) and the padded number of tokens (``max_tokens``). The
distances use MNI coordinates, which the dataset README says distort the
position of grid electrodes. The cohort of 33 patients with a stimulated
seizure onset zone electrode, 2,105 stimulated electrodes of which 289 are in
the seizure onset zone, differs from the 35 patients, 2,066 electrodes and
298 seizure onset zone electrodes of the paper, which cannot be reproduced
from the public metadata.

Task parameters:

- paradigm: ``"divergent"`` (default), ``"convergent"`` or ``"combined"``
- filter_variant: ``"paper"`` (1-150 Hz, default) or ``"nolp"`` (1 Hz
  high-pass only)
- stim_member: ``"either"`` (default) or ``"first"``
- min_trials: int, default=1
- exclude_mm: float or None, default=13
- include_depth_pairs: bool, default=False
- max_tokens: int or None, default=128 (256 for ``"combined"``)
- cache_dir: str or None, default under ``~/.cache/pyhealth/ccep_ecog``
- keep_bad: bool, default=False

Notes:

- Session caches are never rebuilt automatically. A cache built while some
  ``.eeg`` files were missing stays incomplete until its ``.npz`` file is
  deleted.
- The file name of a cache records the filter variant and ``keep_bad``
  (``_keepbad`` suffix), so changing either option builds a new cache.
- Runs whose ``channels.tsv`` or ``events.tsv`` is missing are skipped with a
  warning, and a session without ``electrodes.tsv`` is skipped.
- With ``exclude_mm=None`` the ``"convergent"`` and ``"combined"`` paradigms
  keep the self-response of the stimulated electrode.

.. autoclass:: pyhealth.tasks.SPESSOZLocalization
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.tasks.spes_soz_localization.build_session_cache

.. autofunction:: pyhealth.tasks.spes_soz_localization.stimulated_responses