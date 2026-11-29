"""Sleep apnea detection on NCH: which modalities does the model need?

Contributors:
    Kyle Tanis (kjtanis2@illinois.edu)
    Emma Kong (ekong5@illinois.edu)
    Irfan Hussain (irfanh2@illinois.edu)

Paper:
    Fayyaz, H., Strang, A. and Beheshti, R. "Bringing At-home Pediatric Sleep
    Apnea Testing Closer to Reality: A Multi-modal Transformer Approach."
    Proceedings of the Machine Learning for Healthcare Conference, PMLR
    219:167-185, 2023. https://proceedings.mlr.press/v219/fayyaz23a.html

What it shows: the full pipeline of :class:`~pyhealth.datasets.NCHSleepDataset`,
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
so settings are compared on the same test patients, and the weights of the
epoch with the best validation ROC AUC are kept. A study that lacks any
modality is left out of every setting (``require_modalities``), so every
setting sees the same studies and no channel is filled with zeros. Windows
are labelled 1 when an apnea or hypopnea covers at least one second of them;
wake windows are left out. The steps are in ``modality_ablation.py`` and
``apnea_common.py`` next to this script;
``nsrr_chat_sleep_apnea_detection_apnea_transformer.py`` runs the same
ablations on CHAT.

Dataset: the NCH Sleep DataBank comes from NSRR and is restricted (approved
data request). Without access, the script runs on synthetic studies of
``make_mock_apnea_data.py`` (20 patients, 10 minute studies), and writes
them to ``examples/sleep_apnea/out_ablation`` first if they are missing.
Pass ``--root`` (and ``--cache-dir`` inside storage covered by the NSRR data
use agreement) for real data.

How to run, from the PyHealth repo root::

    python examples/sleep_apnea/nsrr_nch_sleep_apnea_detection_apnea_transformer.py
    python examples/sleep_apnea/nsrr_nch_sleep_apnea_detection_apnea_transformer.py \\
        --root /data/nchsdb --cache-dir /data/pyhealth_cache --min-ahi 3 \\
        --epochs 20 --seeds 0 1 2

Results on the synthetic data (defaults: 20 patients, 10 minute studies,
10 epochs, seeds 0-2; 19 patients are used, since one study has no CO2 and
is left out of every setting, so 4 test patients per seed; mean +/- standard
deviation over seeds)::

   ablation         setting            roc_auc          pr_auc           f1
   ---------------  -----------------  ---------------  ---------------  ---------------
   feature set      all                0.900 +/- 0.019  0.903 +/- 0.024  0.883 +/- 0.042
   feature set      cardiorespiratory  0.895 +/- 0.034  0.903 +/- 0.043  0.900 +/- 0.079
   feature set      wearable           0.825 +/- 0.005  0.806 +/- 0.015  0.787 +/- 0.010
   feature set      spo2               0.786 +/- 0.044  0.782 +/- 0.037  0.727 +/- 0.075
   feature set      ecg                0.870 +/- 0.047  0.799 +/- 0.029  0.693 +/- 0.113
   feature set      resp               0.918 +/- 0.044  0.916 +/- 0.049  0.783 +/- 0.058
   missing at test  all without eog    0.908 +/- 0.012  0.912 +/- 0.016  0.883 +/- 0.042
   missing at test  all without eeg    0.908 +/- 0.012  0.911 +/- 0.018  0.885 +/- 0.044
   missing at test  all without resp   0.905 +/- 0.025  0.901 +/- 0.031  0.838 +/- 0.006
   missing at test  all without spo2   0.913 +/- 0.007  0.918 +/- 0.018  0.846 +/- 0.069
   missing at test  all without co2    0.782 +/- 0.032  0.709 +/- 0.079  0.678 +/- 0.079
   missing at test  all without ecg    0.896 +/- 0.013  0.896 +/- 0.023  0.894 +/- 0.026

Findings, on the synthetic data:

- Airflow alone (ROC AUC 0.92) about matches the full montage (0.90) and the
  cardiorespiratory set (0.90). The SpO2 + ECG wearable set (0.83) and SpO2
  alone (0.79) trail, so on these studies the at-home signals lose some
  accuracy.
- The full-montage model leans on CO2: removing it at test time lowers ROC
  AUC from 0.90 to 0.78 and F1 from 0.88 to 0.68. Removing any other
  modality changes ROC AUC by 0.013 or less, since each event also shows
  in other channels.
- These numbers show that the pipeline and the ablations run end to end,
  and reflect how the mock studies were generated, not physiology. With 4
  test patients the spread over seeds reaches 0.11 F1. Fayyaz et al.
  (2023) measure how much each modality adds on real studies; run with
  ``--root`` on NSRR data for that.
"""

from modality_ablation import main

if __name__ == "__main__":  # needed on Windows: PyHealth starts worker processes
    main("nch", __doc__.split("\n")[0])
