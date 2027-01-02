pyhealth.tasks.ROPOnsetPrediction
=================================

Active ROP at a later screening exam within ``window_weeks``, predicted from an
ROP-free exam, on a prediction-window pattern (index time, observation
window, prediction window; infants with the event before the index excluded).

Why ROP onset rather than plus-disease onset
--------------------------------------------

The label is active ROP because plus disease is too rare to predict ahead of
time in the Ostrava release: only 3 of 188 infants ever have it, and only 2
develop it after an exam without it. Active ROP (stage 1-5 or aggressive
posterior ROP) is more frequent:

.. list-table:: Ostrava exams usable as index times
   :header-rows: 1

   * - Window
     - Positive index exams (infants)
     - Negative index exams (infants)
   * - 2 weeks
     - 7 (7)
     - 111 (57)
   * - 4 weeks
     - 11 (8)
     - 122 (66)
   * - 8 weeks
     - 11 (8)
     - 48 (29)

An exam is negative only when follow-up reaches the end of the window: the first
exam at or after the end, and every exam before it, is ROP-free. When follow-up
stops earlier, or ROP is first seen after the window, the outcome is unknown and
the exam is dropped. Counting those exams as negatives instead would add 58
negative exams at 4 weeks and 156 at 8 weeks. Positives need no further
follow-up, so long windows keep all positives but few negatives, and the share
of positives grows with the window.

Counts come from the dataset's exam table and count treated ROP as already
having had the event. Eight positive infants is still a small test set, so
report confidence intervals; plus disease stays available as a current-exam
label in :class:`~pyhealth.tasks.ROPPlusDiseaseClassification`.

Reference results
-----------------

Four-week window on the Ostrava data: 133 index exams of 74 infants, 11 exams
(8 infants) positive. Five folds split by infant, three seeds, scored per exam;
the intervals resample infants.

.. list-table::
   :header-rows: 1

   * - Model
     - AUROC (95% interval)
     - AUPRC (95% interval)
   * - Logistic regression on gestational age, birth weight and exam age
     - 0.91 (0.80-0.99)
     - 0.65 (0.33-0.94)
   * - ResNet-18 from random weights, 128 pixels, 5 epochs
     - 0.60 (0.43-0.75)
     - 0.13 (0.06-0.27)

The cohort mixes very preterm and term infants, so prematurity alone separates
most of it. An image model has to beat the first row, not chance. The ResNet is
a small run without pretraining and says little about what images can add. A run
from ImageNet weights (``--pretrained``) is still pending. To reproduce::

    python examples/rop_onset_timkovic_benchmark.py --root /path/to/ostrava \
        --epochs 5 --output-dir leaderboard/research/rq7

.. autoclass:: pyhealth.tasks.ROPOnsetPrediction
    :members:
    :undoc-members:
    :show-inheritance:
