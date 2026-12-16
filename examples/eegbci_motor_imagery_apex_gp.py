"""Log band-power EEG features with BandPowerProcessor on EEGBCI.

What it shows:
    BandPowerProcessor turns each 2 s, 16-channel EEG window into 80 features
    (log power in delta, theta, alpha/mu, beta and gamma per channel). The
    features then go to APExGP, which measures how well rest can be told from
    imagined movement on 60-360 windows and forecasts the AUROC, with a 95%
    interval, for larger training sets.

Dataset:
    PhysioNet EEG Motor Movement/Imagery (open, no credentials), motor imagery
    runs only. ``--root`` is any writable folder for the EDF files.

How to run (from the repository root):
    python examples/eegbci_motor_imagery_apex_gp.py \\
        --root . --download

    Uses subjects 1-10 by default; change this with ``--subjects``. Later runs
    on the same folder can leave out ``--download``.
"""

import argparse
from typing import ClassVar

from pyhealth.datasets import EEGBCIDataset
from pyhealth.models.apex_gp import APExGP
from pyhealth.processors import BandPowerProcessor
from pyhealth.tasks import EEGMotorImageryEEGBCI

IMAGERY_RUNS = [4, 6, 8, 10, 12, 14]
TARGET_SIZES = (720, 1440, 5000, 20000)


class EEGBCIRestVsImagery(EEGMotorImageryEEGBCI):
    """The EEGBCI motor task with a binary label: rest (0) or imagery (1)."""

    task_name: str = "EEGBCI_rest_vs_imagery"
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def __call__(self, patient):
        samples = super().__call__(patient)
        for sample in samples:
            sample["label"] = int(sample["event_code"] != "T0")
        return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", required=True, help="EEGBCI folder")
    parser.add_argument("--download", action="store_true", help="fetch the data")
    parser.add_argument(
        "--subjects", type=int, default=10, help="use subjects 1 to N (max 109)"
    )
    args = parser.parse_args()

    dataset = EEGBCIDataset(
        root=args.root,
        subjects=list(range(1, args.subjects + 1)),
        runs=IMAGERY_RUNS,
        download=args.download,
    )
    # The task resamples to 200 Hz, so the processor must be told the same rate.
    processor = BandPowerProcessor(sample_rate=200.0)
    samples = dataset.set_task(
        EEGBCIRestVsImagery(resample_rate=200, compute_stft=False),
        input_processors={"signal": processor},
    )

    first = next(iter(samples))
    names = processor.feature_names(first["channel_names"])
    print(f"{len(samples)} windows, {len(names)} features each")
    for name, value in list(zip(names, first["signal"]))[:5]:
        print(f"  {name}: {value.item():.3f}")

    # Runs the pilot experiment (subject-level splits) and fits the GP.
    model = APExGP(samples).fit()

    print("Measured pilot AUROC (mean over seeds):")
    pilot = model.pilot_results_
    for n, auroc in zip(pilot.sizes, pilot.auroc_mean):
        print(f"  n={int(n):>5}  {auroc:.3f}")

    print("APEx-GP forecast with 95% interval:")
    for n, mean, lower, upper in zip(
        TARGET_SIZES, *model.predict_interval(TARGET_SIZES)
    ):
        print(f"  n={n:>5}  {mean:.3f} [{lower:.3f}, {upper:.3f}]")


if __name__ == "__main__":
    main()
