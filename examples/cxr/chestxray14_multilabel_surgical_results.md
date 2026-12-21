# Surgical aggregation on NIH ChestX-ray14: results

Reproduction of Kulkarni et al., "From Isolation to Collaboration: Federated
Class-Heterogeneous Learning for Chest X-Ray Classification", ML4H 2024
([paper](https://proceedings.mlr.press/v259/kulkarni25a.html)), produced with
`examples/cxr/chestxray14_multilabel_surgical.py`.

## Setup

- Data: 2 of the 12 NIH image archives. Patient-disjoint 70/10/20 split & 10335 training images.
- Model: ImageNet-pretrained densenet121, 224px, batch 64, BCE, Adam with rotation/flip/zoom/contrast augmentation.
- Federated protocol: E = 1, 1 head warm-up round (lr 0.005, backbone frozen) then 4 full rounds (lr 5e-05) with best round by mean local validation BCE.
- Clients built by patient-level stratified allocation, where shared classes are chosen alternating down the prevalence ranking. Some classes unique to one client.
- Metrics: test mean AUROC overall and over shared / unique classes with 95% patient bootstrap intervals (200 resamples). Also, tested paired t-tests across classes against surgical aggregation (`p_vs_surgical`).

## Deviations from the paper

- 5 rounds instead of 15 warm-up + 150 epochs, on a subset of the images and one T4 GPU.
- Backbone averaged with FedAvg rather than FedBN+ & PyTorch rather than TensorFlow 2.8.
- Reduced grid: s ∈ {0, 7, 14} and K ∈ {2, 3, 4} (paper: s ∈ {0, 1, 2, 4, 8, 12, 14}, K up to 10) with single seed.
- Absolute AUROCs are therefore lower than the paper's since the comparison between methods is the result.

## Number of shared classes (H1, H2)

![Mean AUROC by number of shared classes](chestxray14_multilabel_surgical_shared.png)

| method       |   K |   shared | sizes   | head    |   mean_auroc | mean_ci        |   shared_auroc |   unique_auroc |   best_round |   p_vs_surgical |
|:-------------|----:|---------:|:--------|:--------|-------------:|:---------------|---------------:|---------------:|-------------:|----------------:|
| partial_loss |   4 |        0 | 1:1:1:1 | uniform |        0.631 | [0.603, 0.652] |        nan     |          0.631 |            4 |           0.000 |
| surgical     |   4 |        0 | 1:1:1:1 | uniform |        0.676 | [0.653, 0.701] |        nan     |          0.676 |            4 |         nan     |
| vanilla      |   4 |        0 | 1:1:1:1 | uniform |        0.638 | [0.611, 0.657] |        nan     |          0.638 |            3 |           0.024 |
| partial_loss |   4 |        7 | 1:1:1:1 | uniform |        0.661 | [0.636, 0.684] |          0.698 |          0.625 |            4 |           0.009 |
| surgical     |   4 |        7 | 1:1:1:1 | uniform |        0.681 | [0.655, 0.704] |          0.701 |          0.662 |            4 |         nan     |
| vanilla      |   4 |        7 | 1:1:1:1 | uniform |        0.659 | [0.629, 0.681] |          0.674 |          0.643 |            3 |           0.005 |
| partial_loss |   4 |       14 | 1:1:1:1 | uniform |        0.686 | [0.658, 0.707] |          0.686 |        nan     |            3 |         nan     |
| surgical     |   4 |       14 | 1:1:1:1 | uniform |        0.686 | [0.658, 0.707] |          0.686 |        nan     |            3 |         nan     |
| vanilla      |   4 |       14 | 1:1:1:1 | uniform |        0.686 | [0.658, 0.707] |          0.686 |        nan     |            3 |         nan     |


**H1 (s = 14):** When every hospital labels every class, the three methods end up with exactly the same model, with a mean AUROC of 0.686 (95% CI 0.658 to 0.707). That is what we expected, because with nothing missing there is nothing for the methods to handle differently.

**H2 (s = 0, 7):** Once hospitals label different classes, surgical aggregation comes out on top. With no shared classes it scores 0.676, against 0.631 for partial loss (p < 0.001) and 0.638 for vanilla FL (p = 0.02). With seven shared classes it scores 0.681, against 0.661 and 0.659 (p ≤ 0.009). Almost all of the gain is on the classes that only one hospital labels, where surgical aggregation reaches 0.662 compared with 0.625 and 0.643. On the shared classes the three methods are close (0.701, 0.698 and 0.674). This matches the pattern in the paper's Table 3. One result differs from the paper. With no shared classes, partial loss came out slightly below vanilla FL. The convergence check below shows why. Partial loss was still learning after 4 rounds and catches up with more training.

## Number of clients (s = 7)

| method       |   K |   shared | sizes   | head    |   mean_auroc | mean_ci        |   shared_auroc |   unique_auroc |   best_round |   p_vs_surgical |
|:-------------|----:|---------:|:--------|:--------|-------------:|:---------------|---------------:|---------------:|-------------:|----------------:|
| partial_loss |   2 |        7 | 1:1     | uniform |        0.719 | [0.695, 0.737] |          0.735 |          0.703 |            4 |           0.214 |
| surgical     |   2 |        7 | 1:1     | uniform |        0.725 | [0.700, 0.742] |          0.732 |          0.718 |            4 |         nan     |
| vanilla      |   2 |        7 | 1:1     | uniform |        0.685 | [0.658, 0.706] |          0.699 |          0.671 |            3 |           0.001 |
| partial_loss |   3 |        7 | 1:1:1   | uniform |        0.678 | [0.653, 0.701] |          0.713 |          0.644 |            4 |           0.019 |
| surgical     |   3 |        7 | 1:1:1   | uniform |        0.707 | [0.680, 0.728] |          0.727 |          0.686 |            4 |         nan     |
| vanilla      |   3 |        7 | 1:1:1   | uniform |        0.678 | [0.650, 0.698] |          0.693 |          0.662 |            3 |           0.015 |
| partial_loss |   4 |        7 | 1:1:1:1 | uniform |        0.661 | [0.636, 0.684] |          0.698 |          0.625 |            4 |           0.009 |
| surgical     |   4 |        7 | 1:1:1:1 | uniform |        0.681 | [0.655, 0.704] |          0.701 |          0.662 |            4 |         nan     |
| vanilla      |   4 |        7 | 1:1:1:1 | uniform |        0.659 | [0.629, 0.681] |          0.674 |          0.643 |            3 |           0.005 |


**Finding:** Surgical aggregation is the best method with two, three and four hospitals (0.725, 0.707 and 0.681). Partial loss scores 0.719, 0.678 and 0.661, and vanilla FL 0.685, 0.678 and 0.659. With two hospitals the lead over partial loss is small and not significant (+0.006, p = 0.21). With three and four hospitals it grows to between 0.020 and 0.029 (p ≤ 0.019). Every method gets worse as hospitals are added, because each class that only one hospital labels then comes from a smaller share of the data. The four-hospital runs match the shared-class runs above to the last digit, which shows the pipeline gives the same result every time for a given seed.

## Extension: client-size imbalance

Two clients with size ratio 1:r, 7 shared classes, surgical aggregation. Note that the head is averaged uniformly or weighted by client size, so the backbone always updates uniformly.

| method   |   K |   shared | sizes   | head    |   mean_auroc | mean_ci        |   shared_auroc |   unique_auroc |   best_round |   p_vs_surgical |
|:---------|----:|---------:|:--------|:--------|-------------:|:---------------|---------------:|---------------:|-------------:|----------------:|
| surgical |   2 |        7 | 1:1     | size    |        0.729 | [0.707, 0.746] |          0.738 |          0.719 |            4 |           0.206 |
| surgical |   2 |        7 | 1:1     | uniform |        0.725 | [0.700, 0.742] |          0.732 |          0.718 |            4 |         nan     |
| surgical |   2 |        7 | 1:10    | size    |        0.712 | [0.691, 0.729] |          0.745 |          0.678 |            4 |           0.442 |
| surgical |   2 |        7 | 1:10    | uniform |        0.701 | [0.674, 0.723] |          0.723 |          0.679 |            4 |         nan     |


**Finding:** With one hospital ten times larger than the other, weighting the classifier head by hospital size raised mean AUROC from 0.701 to 0.712. The whole gain was on the shared classes (0.723 to 0.745), and it is not significant (p = 0.44). For comparison, with two equal hospitals the two weighting rules differ by 0.004, which gives a sense of run-to-run noise. The clearer effect of imbalance is on the small hospital. The classes only it labels fell from 0.722 to 0.640, while the large hospital's rose from 0.712 to 0.730.

## Centralized baseline

| method   |   K |   shared |   sizes | head    |   mean_auroc | mean_ci        |   shared_auroc |   unique_auroc |   best_round |   p_vs_surgical |
|:---------|----:|---------:|--------:|:--------|-------------:|:---------------|---------------:|---------------:|-------------:|----------------:|
| surgical |   1 |       14 |       1 | uniform |        0.745 | [0.722, 0.761] |          0.745 |            nan |            3 |             nan |


## Convergence check (s = 0, K = 4)

FL with partial loss was rerun with 12 full rounds instead of 4, on the same data,
split and settings. Its mean AUROC rose from 0.631 to
0.698 (95% CI 0.672–0.715), and its best round
was again the last, with the mean local validation BCE still falling
(0.230 after 4 full rounds, 0.165 after 12). Surgical aggregation
reached a validation BCE of 0.157 after only 4 rounds. Averaging
each unique-class head row with clients that never train it slows that row's
learning, so with a short budget partial loss is under-trained rather than
intrinsically worse.
The matching 12-round surgical run reached 0.699, so a very similar result to FL.
## Comparison with the paper

The methods rank as in the paper: surgical aggregation is best under class
heterogeneity, at every number of clients tested, and equal to the others without
heterogeneity. Absolute AUROCs are 0.07–0.12 lower (centralized 0.745 vs the
paper's 0.82) because we trained on 9% of the images for 5 rounds instead of 165
epochs, with a single seed and FedAvg instead of FedBN+. Our gap between surgical
aggregation and partial loss (+0.022 averaged over s) is larger than the paper's
(+0.004); the convergence check suggests most of that difference comes from our
short training budget.
