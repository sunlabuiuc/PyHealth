# DeepCoxPH — CSE6250 Team H3

Standalone research implementation of DeepCoxPH from [auton-survival](https://arxiv.org/abs/2204.07276). Includes Breslow tie handling, step-function survival prediction, full-batch training and early stopping, SUPPORT2 experiments, and synthetic tests.

## Run

From this directory, install dependencies with `python -m pip install -r requirements.txt`. Run `python -m pytest -q`, then `python -m examples.synthetic_demo`. To reproduce the complete real-data experiment, run `python -m examples.support2_survival_deepcoxph` (downloads public SUPPORT2 through UCI; writes outputs to current directory). Alternatively open the included notebook in Colab.

## Results

Previously reported notebook held-out results: Harrell C-index 0.696960, Uno C-index 0.696826, mean time-dependent AUC 0.748365, IBS 0.196404. The selected model has 64 hidden units, dropout 0.3, Adam learning rate 0.001, weight decay 0.0001 and 127 epochs. The experiment uses 7,284 development and 1,821 held-out patients. The 54-configuration search, 15 CV runs and 30 censoring runs are included in the script.

## Scope and limitations

This package is standalone PyTorch, not a verified PyHealth BaseModel contribution. The official repository interface, registration, documentation index and CI need to be checked before opening a PR. The extracted full experiment script has been syntax-checked but not rerun here; the notebook was previously rerun by the user. The synthetic example compares validation Cox loss, not clinical discrimination. CV is not nested; censoring findings are exploratory; no conventional Cox comparator is included. Baseline hazard extrapolation beyond observed events is flat and should not be interpreted as validated long-term prediction. Extreme log-risk values can overflow exponentiation. No raw patient data or model weights are bundled.
