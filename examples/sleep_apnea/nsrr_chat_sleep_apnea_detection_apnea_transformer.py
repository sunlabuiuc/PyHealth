"""Sleep apnea detection on CHAT: which modalities does the model need?

Contributors:
    Kyle Tanis (kjtanis2@illinois.edu)
    Emma Kong (ekong5@illinois.edu)
    Irfan Hussain (irfanh2@illinois.edu)

Paper:
    Fayyaz, H., Strang, A. and Beheshti, R. "Bringing At-home Pediatric Sleep
    Apnea Testing Closer to Reality: A Multi-modal Transformer Approach."
    Proceedings of the Machine Learning for Healthcare Conference, PMLR
    219:167-185, 2023. https://proceedings.mlr.press/v219/fayyaz23a.html

What it shows: the full pipeline of :class:`~pyhealth.datasets.CHATDataset`,
:class:`~pyhealth.tasks.SleepApneaDetection` and
:class:`~pyhealth.models.ApneaTransformer`, and two ablations on it:

1. Feature sets (task configuration). The task is built with different
   ``modalities``, from the full polysomnography montage down to the two
   signals of an at-home wearable (SpO2 and ECG) and single signals, and a
   model is trained and tested on each.
2. Missing modality at test time. The model trained on all modalities is
   tested with one modality removed (filled with its training mean, see
   :mod:`pyhealth.tasks.sleep_apnea_ablations`), as when a sensor falls off.

Each setting is trained with several seeds (``--seeds``). For a seed, every
setting splits the same patients 60/20/20 into train, validation and test,
so settings are compared on the same test patients, and a child's baseline
and follow-up studies stay in the same part. The weights of the epoch with
the best validation ROC AUC are kept. A study that lacks any modality is
left out of every setting (``require_modalities``), so every setting sees
the same studies and no channel is filled with zeros. Windows are
labelled 1 when an apnea or hypopnea covers at least one second of them;
wake windows are left out. The steps are in ``modality_ablation.py`` and
``apnea_common.py`` next to this script;
``nsrr_nch_sleep_apnea_detection_apnea_transformer.py`` runs the same
ablations on the NCH Sleep DataBank.

Dataset: CHAT comes from NSRR and is restricted (approved data request).
Without access, the script runs on synthetic studies of
``make_mock_apnea_data.py`` (20 patients, 10 minute studies), and writes
them to ``examples/sleep_apnea/out_ablation`` first if they are missing.
Pass ``--root`` (the folder holding ``polysomnography/`` and ``datasets/``,
and ``--cache-dir`` inside storage covered by the NSRR data use agreement)
for real data.

How to run, from the PyHealth repo root::

    python examples/sleep_apnea/nsrr_chat_sleep_apnea_detection_apnea_transformer.py
    python examples/sleep_apnea/nsrr_chat_sleep_apnea_detection_apnea_transformer.py \\
        --root /data/chat --cache-dir /data/pyhealth_cache --min-ahi 3 \\
        --epochs 20 --seeds 0 1 2

Results on the synthetic data (defaults: 20 patients, 10 minute studies,
10 epochs, seeds 0-2; 19 patients are used, since one study has no CO2 and
is left out of every setting, so 4 test patients per seed; mean +/- standard
deviation over seeds)::

   ablation         setting            roc_auc          pr_auc           f1
   ---------------  -----------------  ---------------  ---------------  ---------------
   feature set      all                0.994 +/- 0.008  0.969 +/- 0.038  0.895 +/- 0.049
   feature set      cardiorespiratory  0.998 +/- 0.003  0.990 +/- 0.015  0.865 +/- 0.068
   feature set      wearable           0.976 +/- 0.020  0.921 +/- 0.050  0.799 +/- 0.083
   feature set      spo2               0.937 +/- 0.017  0.867 +/- 0.011  0.814 +/- 0.020
   feature set      ecg                0.949 +/- 0.033  0.789 +/- 0.152  0.722 +/- 0.079
   feature set      resp               1.000 +/- 0.000  1.000 +/- 0.000  0.967 +/- 0.024
   missing at test  all without eog    0.995 +/- 0.006  0.971 +/- 0.035  0.929 +/- 0.070
   missing at test  all without eeg    0.993 +/- 0.007  0.966 +/- 0.037  0.910 +/- 0.034
   missing at test  all without resp   0.990 +/- 0.007  0.960 +/- 0.032  0.780 +/- 0.166
   missing at test  all without spo2   0.992 +/- 0.006  0.971 +/- 0.021  0.909 +/- 0.065
   missing at test  all without co2    0.776 +/- 0.049  0.616 +/- 0.060  0.515 +/- 0.038
   missing at test  all without ecg    0.993 +/- 0.008  0.965 +/- 0.043  0.885 +/- 0.050

Findings, on the synthetic data:

- Every set separates the windows almost perfectly (ROC AUC 0.94 to 1.00):
  airflow alone reaches 1.00, the full montage 0.99 and the SpO2 + ECG
  wearable set 0.98, with SpO2 alone (0.94) and ECG alone (0.95) slightly
  behind. The mock CHAT events are easy to see, so the sets cannot be
  ranked from these numbers.
- The full-montage model leans on CO2: removing it at test time lowers ROC
  AUC from 0.99 to 0.78 and F1 from 0.90 to 0.52. Removing any other
  modality changes ROC AUC by 0.01 or less.
- These numbers show that the pipeline and the ablations run end to end,
  and reflect how the mock studies were generated, not physiology. With 4
  test patients the spread over seeds reaches 0.17 F1. Fayyaz et al.
  (2023) measure how much each modality adds on real studies; run with
  ``--root`` on NSRR data for that.
"""

from modality_ablation import main

if __name__ == "__main__":  # needed on Windows: PyHealth starts worker processes
    main("chat", __doc__.split("\n")[0])
