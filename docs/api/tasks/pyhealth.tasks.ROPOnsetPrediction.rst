pyhealth.tasks.ROPOnsetPrediction
=================================

Active ROP at a later screening exam within ``window_weeks``, predicted from an
ROP-free exam, on the RQ7 prediction-window pattern (index time, observation
window, prediction window; infants with the event before the index excluded).

Why ROP onset rather than plus-disease onset
--------------------------------------------

The bounty first proposed predicting plus disease ahead of time. The Ostrava
release cannot support it: only 3 of 188 infants ever have plus disease, and
only 2 develop it after an exam without it. Active ROP (stage 1-5 or aggressive
posterior ROP) is more frequent:

.. list-table:: Ostrava exams usable as index times (ROP-free so far, a later
   exam inside the window)
   :header-rows: 1

   * - Window
     - Positive index exams (infants)
     - Negative index exams (infants)
   * - 2 weeks
     - 7 (7)
     - 111 (57)
   * - 4 weeks
     - 11 (8)
     - 180 (87)
   * - 8 weeks
     - 11 (8)
     - 204 (94)

Counts come from the dataset's exam table and count treated ROP as already
having had the event. Eight positive infants is still a small test set, so
report confidence intervals; plus disease stays available as a current-exam
label in :class:`~pyhealth.tasks.ROPPlusDiseaseClassification`.

Reference results
-----------------

Four-week window on the Ostrava data: 191 index exams of 95 infants, 11 exams
(8 infants) positive. Five folds split by infant, three seeds, scored per exam;
the intervals resample infants.

.. list-table::
   :header-rows: 1

   * - Model
     - AUROC (95% interval)
     - AUPRC (95% interval)
   * - Logistic regression on gestational age, birth weight and exam age
     - 0.93 (0.84-0.99)
     - 0.66 (0.32-0.94)
   * - ResNet-18 from random weights, 128 pixels, 5 epochs
     - 0.57 (0.42-0.73)
     - 0.08 (0.03-0.17)

The cohort mixes very preterm and term infants, so prematurity alone separates
most of it. An image model has to beat the first row, not chance. The ResNet is
a small run without pretraining and says little about what images can add;
``--pretrained`` starts from ImageNet weights. To reproduce::

    python examples/rop_onset_timkovic_benchmark.py --root /path/to/ostrava \
        --epochs 5 --output-dir leaderboard/research/rq7

.. autoclass:: pyhealth.tasks.ROPOnsetPrediction
    :members:
    :undoc-members:
    :show-inheritance:
