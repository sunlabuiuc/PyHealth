pyhealth.models.SAMIL
=====================

Supervised Attention Multiple Instance Learning classifies a study from
multiple 112×112 frames. It separates view attention and diagnosis attention,
then pools image embeddings using the normalized product of both. A frozen
view classifier can supervise the view branch during training. At evaluation
time, the model predicts from the image bag without view classifier outputs.

This implementation follows `Huang et al. (2023)
<https://proceedings.mlr.press/v219/huang23a.html>`_.

The ``examples/tmed2_aortic_stenosis_samil.py`` example trains and evaluates
the model on synthetic data and can run on licensed TMED-2 data. It can also
load the authors' SAMIL or study-level MoCo checkpoint. To evaluate robustness
to missing frames, the script holds weights fixed and varies the maximum
number of available frames with repeatable random subsampling.

In the synthetic example with training seeds 7, 17 and 29 and five draws
per cap, SAMIL averaged 100.0% balanced accuracy on full bags and
92.8%, 71.1% and 49.9% at caps of four, two and one frame. Mean pooling,
single attention and unsupervised dual attention reached similar scores.
The synthetic cue was engineered to test image availability, so these
numbers characterize the example. Licensed TMED-2 evaluation uses the
published held-out partitions.

The supplemental ``examples/samil_view_supervision.py`` example holds bag
size fixed while varying informative frames and training-target quality.
It also supports a public CAMUS benchmark with an ejection-fraction
endpoint and two echocardiographic views. The example can select its
classification threshold on the validation split and evaluates several
fixed held-out view conditions.

The ``examples/covid_blues_pcr_samil.py`` example compares two learning
rates on patient-level ultrasound bags from the existing COVID-BLUES
loader. Both settings use the same stratified patient folds and seeds.
In three held-out folds, Adam learning rates of 0.0003 and 0.003 gave mean
balanced accuracies of 45.6% and 48.8%, respectively. These results
describe this patient-level PCR classification experiment.

The ``examples/camus_ef_samil.py`` example compares SAMIL against PyHealth's
MLP on nested 4-, 8- and 16-frame CAMUS bags. It uses five held-out
development folds and a separate evaluation on the official patient split.
In the development folds, increasing the input from four to sixteen frames
changed average AUROC by less than 0.002 for either tested model.

The ``examples/camus_phase_ablation.py`` example holds the four endpoint
frames fixed and compares zero, randomized-sign and correctly ordered
end-diastolic minus end-systolic feature inputs in the MLP and SAMIL. Each
SAMIL arm uses the same residual phase head and unordered image bags.
The phase-head-only control uses the ordered features and bypasses SAMIL's
image branch. See ``examples/tmed2_samil_results.md`` for the results and
scope of the reproduction.

.. autoclass:: pyhealth.models.SAMIL
    :members:
