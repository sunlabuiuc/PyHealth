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

.. autoclass:: pyhealth.tasks.ROPOnsetPrediction
    :members:
    :undoc-members:
    :show-inheritance:
