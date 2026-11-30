# Closed-loop glucose control with PyHealth

Team G1: Sushmit Mallik (smallik3@gatech.edu), Joyeeta Sharma
(jsharma66@gatech.edu).

Reproduction and extension of [Fox et al. (2020), Deep Reinforcement Learning
for Closed-Loop Blood Glucose Control](https://proceedings.mlr.press/v126/fox20a.html).
This is simulation research, not a clinically validated insulin controller.

## Setup

Run from the PyHealth repository root. The committed setup helper downloads the
pinned RL4BG simulator (commit `c9e2189d44566d195bacb2e2d3b6d3a9aed1faed`)
and applies NumPy compatibility fixes. The simulator is not redistributed here.
Use a Python 3.12 environment (the team tested on Windows). Install the
appropriate PyTorch build for your system before installing the requirements.

```sh
python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r examples/glucose_control/requirements_glucose_control.txt
python -m pip install -e . --no-deps
python examples/glucose_control/setup_rl4bg.py --target .
python -m pip check
```

For GPU reproduction, install a compatible CUDA PyTorch build instead of the
CPU build. Do not commit the downloaded `bgp/` directory or generated run files.
Legacy Gym and setuptools deprecation warnings may appear.

## Runnable ablation example (CPU)

```sh
python examples/simglucose_glucose_control_sacgru.py
```

This runs three policies (empty, partially initialized and fully initialized
replay) with a small common model and training budget. The expert samples are
created through `SimGlucoseDataset`, `GlucoseControlTask` and `get_dataloader`;
all policies use `SACGRU`, `ReplayBuffer` and the same simulator/evaluator.
The example prints a comparative table of Magni risk, TIR, TBR, TAR, episode
terminations and evaluation completion/eligibility. Optionally save the table:

```sh
python examples/simglucose_glucose_control_sacgru.py --output results/demo.csv
```

The demo evaluates the final policy after only one day of online training.
It is not expected to converge or reproduce the full-run scores. It does not
select a best checkpoint, since a short training run may have no eligible
validation model. Its aim is to execute the ablation, not to prove efficacy.
See `glucose_control_end_to_end_demo.ipynb` for a step-by-step walkthrough and
`RESULTS.md` for the measured full experiments.

## Full experiments

Run these independently from the repository root. Each full RL run uses 300
20-day training epochs, a 1-million-transition replay buffer, and 10-day
validation after each epoch. The full-buffer experiment also generates one
million expert transitions before online training. Full runs take hours and
write substantial trajectory logs and checkpoints; use the CPU demo for
review or CI. The output root defaults to `results/` in the current directory.

```sh
python examples/glucose_control/train_epochs.py --patient "adult#001" --policy scratch --device cuda
python examples/glucose_control/train_epochs.py --patient "adult#001" --policy expert --device cuda
python examples/glucose_control/train_epochs.py --patient "child#001" --policy scratch --device cuda
python examples/glucose_control/train_epochs.py --patient "child#001" --policy expert --device cuda
python examples/glucose_control/train_epochs_full_expert.py --patient "adult#001" --device cuda
```

The scripts default to seed 1. A new run saves its files in a timestamped
subdirectory. The selection rule saves `best_model.pt` only when a complete
validation rollout has BG within 30–1000 mg/dL and improves mean Magni risk.
This criterion is not clinical safety. If no epoch qualifies, no best
checkpoint is produced; do not silently substitute the final checkpoint.

For each of the five trained policies, replace `RUN_DIRECTORY` below with its
actual results directory. The independent test script uses the best checkpoint,
not the latest model, and 100 ten-day rollouts by default.

```sh
python examples/glucose_control/evaluate_checkpoint.py --results-dir RUN_DIRECTORY --num-rollouts 100
python examples/glucose_control/plot_results.py --results-dir RUN_DIRECTORY
```

Evaluate the constrained basal-bolus expert on the same test seeds (training
seed 1):

```sh
python examples/glucose_control/evaluate_bb.py --patient "adult#001" --num-rollouts 100
python examples/glucose_control/evaluate_bb.py --patient "child#001" --num-rollouts 100
```

The evaluation directories contain `test_config.csv`, `test_metrics.csv`,
`test_summary.csv`, `test_failure_summary.csv` and `test_trajectory.csv`.
The full trainer also writes `config.csv`, `metrics.csv`,
`training_summary.csv`, per-step trajectories and optimization logs.

## Files

- `../simglucose_glucose_control_sacgru.py`: lightweight three-way ablation.
- `train_epochs.py`: Scratch and Expert (20-day prefill).
- `train_epochs_full_expert.py`: full replay initialization, using bounded expert trajectories.
- `evaluate_checkpoint.py`, `evaluate_bb.py`: independent evaluation.
- `plot_results.py`: training and validation plots.
- `expert_replay.py`, `replay_buffer.py`, `utils.py`, `evaluate.py`: shared helpers.
- `RESULTS.md`: experiment configurations, results and limitations.

The full-run scripts were adapted from the recorded experiment scripts with
command-line arguments and shared CSV helpers. They initialize random seeds
before constructing the model and again after expert generation. Earlier
runs may have used different RNG initialization order, so exact checkpoint
weights and scores are not guaranteed to repeat.
