"""Check whether ApneaTransformer can overfit 32 synthetic signal windows.

Contributors:
    Kyle Tanis (kjtanis2@illinois.edu)
    Emma Kong (ekong5@illinois.edu)
    Irfan Hussain (irfanh2@illinois.edu)

Paper:
    Fayyaz, H., Strang, A. and Beheshti, R. "Bringing At-home Pediatric Sleep
    Apnea Testing Closer to Reality: A Multi-modal Transformer Approach."
    Proceedings of the Machine Learning for Healthcare Conference, PMLR
    219:167-185, 2023. https://proceedings.mlr.press/v219/fayyaz23a.html

Run from the PyHealth repository root with PyHealth installed:

    python -m examples.sleep_apnea.overfit_apnea_transformer --num-channels 7
    python -m examples.sleep_apnea.overfit_apnea_transformer --num-channels 3

Both evaluations deliberately reuse all training windows.
"""

import argparse
import logging
import math
import time

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import ApneaTransformer
from pyhealth.tasks.sleep_apnea_detection import SleepApneaDetection
from pyhealth.trainer import Trainer
from pyhealth.utils import set_seed


def make_samples(num_channels: int, seed: int) -> list[dict[str, object]]:
    """Add a label-dependent waveform to independent Gaussian noise."""
    generator = torch.Generator().manual_seed(seed)
    labels = torch.arange(32).remainder(2)
    labels = labels[torch.randperm(len(labels), generator=generator)]
    seconds = torch.arange(1920, dtype=torch.float32) / 64
    waveform = torch.sin(2 * math.pi * 0.5 * seconds)
    gains = torch.linspace(1.0, 0.5, num_channels).unsqueeze(1)

    samples = []
    for index, label in enumerate(labels.tolist()):
        noise = 0.35 * torch.randn(num_channels, 1920, generator=generator)
        signal = (2 * label - 1) * gains * waveform + noise
        samples.append(
            {
                "patient_id": f"synthetic-{index:02d}",
                "record_id": f"window-{index:02d}",
                "signal": signal,
                "label": label,
            }
        )
    return samples


def check_loss(_model: torch.nn.Module, _inputs: tuple, output: dict) -> None:
    """Fail on a non-finite batch loss before Trainer can backpropagate it."""
    if not torch.isfinite(output["loss"]).item():
        raise FloatingPointError("Trainer encountered a non-finite batch loss.")


def report(stage: str, scores: dict[str, float]) -> None:
    print(
        f"{stage}: loss={scores['loss']:.6f}, accuracy={scores['accuracy']:.6f}, "
        f"F1={scores['f1']:.6f}, AUROC={scores['roc_auc']:.6f}",
        flush=True,
    )


def run(num_channels: int, seed: int) -> bool:
    started = time.perf_counter()
    set_seed(seed)
    torch.set_num_threads(1)
    print(f"CPU, {num_channels} channels, seed {seed}, 32 balanced windows", flush=True)

    with create_sample_dataset(
        samples=make_samples(num_channels, seed),
        input_schema=SleepApneaDetection.input_schema,
        output_schema=SleepApneaDetection.output_schema,
        in_memory=False,
    ) as dataset:
        train_loader = get_dataloader(dataset, batch_size=8, shuffle=True, seed=seed)
        eval_loader = get_dataloader(dataset, batch_size=8, shuffle=False)
        model = ApneaTransformer(dataset, num_channels=num_channels)
        # Trainer logs epoch losses to the console without writing checkpoints.
        trainer = Trainer(
            model=model,
            metrics=["accuracy", "f1", "roc_auc"],
            device="cpu",
            enable_logging=False,
        )
        initial_parameters = {
            name: parameter.detach().clone()
            for name, parameter in model.named_parameters()
            if parameter.numel()
        }
        with model.register_forward_hook(check_loss):
            initial = trainer.evaluate(eval_loader)
            report("Initial", initial)
            trainer.train(
                train_loader,
                epochs=50,
                optimizer_class=torch.optim.Adam,
                optimizer_params={"lr": 0.001},
            )
            final = trainer.evaluate(eval_loader)
            report("Final", final)

        changed = sum(
            not torch.equal(parameter.detach(), initial_parameters[name])
            for name, parameter in model.named_parameters()
            if name in initial_parameters
        )

    if not all(math.isfinite(scores["loss"]) for scores in (initial, final)):
        raise FloatingPointError("An evaluation loss was non-finite.")
    reduction = 1 - final["loss"] / initial["loss"] if initial["loss"] > 0 else 0.0
    passed = (
        reduction >= 0.5
        and final["accuracy"] >= 0.95
        and final["f1"] >= 0.95
        and changed > 0
    )
    print(f"Changed parameter tensors: {changed}/{len(initial_parameters)}")
    print(f"Loss reduction: {reduction:.2%} (target >= 50%)")
    print(f"Elapsed (excluding imports): {time.perf_counter() - started:.2f}s")
    print(f"Overfitting diagnostic: {'PASS' if passed else 'FAIL'}")
    return passed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-channels", type=int, choices=(7, 3), default=7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return 0 if run(args.num_channels, args.seed) else 1


if __name__ == "__main__":
    raise SystemExit(main())
