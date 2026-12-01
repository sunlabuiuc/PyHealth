"""Synthetic HBN-EEG BIDS trees for the HBN dataset and task tests."""

from pathlib import Path

import numpy as np

SFREQ = 100
CHANNELS = ("E1", "E2", "Cz")
PARTICIPANT_HEADER = (
    "participant_id",
    "release_number",
    "sex",
    "age",
    "ehq_total",
    "commercial_use",
    "full_pheno",
    "p_factor",
    "attention",
    "internalizing",
    "externalizing",
    "RestingState",
    "contrastChangeDetection_1",
    "contrastChangeDetection_2",
)


def write_bdf(path: Path, data: np.ndarray, names=CHANNELS, sfreq: int = SFREQ):
    """Write ``data`` (microvolts, one row per channel) as a minimal BDF file.

    Each data record is one second. Physical and digital ranges match, so a
    stored 24-bit integer is the value in microvolts.
    """
    n_channels = len(names)
    n_records = data.shape[1] // sfreq

    def field(value, width):
        return f"{value:<{width}}"[:width]

    header = (
        field("BIOSEMI", 7)
        + field("X X X X", 80)
        + field("Startdate 01-JAN-2000 X X X", 80)
        + "01.01.00"
        + "00.00.00"
        + field(256 * (n_channels + 1), 8)
        + field("24BIT", 44)
        + field(n_records, 8)
        + field(1, 8)
        + field(n_channels, 4)
    )
    for width, values in [
        (16, names),
        (80, [""] * n_channels),
        (8, ["uV"] * n_channels),
        (8, ["-8388608"] * n_channels),
        (8, ["8388607"] * n_channels),
        (8, ["-8388608"] * n_channels),
        (8, ["8388607"] * n_channels),
        (80, [""] * n_channels),
        (8, [sfreq] * n_channels),
        (32, [""] * n_channels),
    ]:
        header += "".join(field(v, width) for v in values)
    samples = data[:, : n_records * sfreq].astype("<i4")
    samples = samples.reshape(n_channels, n_records, sfreq).transpose(1, 0, 2)
    # 24-bit little endian: the three low bytes of each int32.
    raw = samples.astype("<i4").tobytes()
    packed = b"".join(raw[i : i + 3] for i in range(0, len(raw), 4))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\xff" + header.encode("ascii") + packed)


def signal(seconds: int, offset: int = 0) -> np.ndarray:
    """Channel ``c`` holds ``1000 * c + offset`` plus the second index."""
    second = np.arange(seconds * SFREQ) // SFREQ
    return np.stack([1000 * c + offset + second for c in range(len(CHANNELS))])


def write_release(root: Path, release: str, participants: list[dict], recordings):
    """Write one release folder.

    Args:
        root: Folder that receives the release.
        release: Release name, for example ``"R1"``.
        participants: Rows of ``participants.tsv`` (missing columns are
            written ``n/a``).
        recordings: ``(subject, task, run, seconds)`` tuples; ``run`` may be
            None.

    Returns:
        The release folder.
    """
    folder = root / f"{release}_mini_L100_bdf"
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["\t".join(PARTICIPANT_HEADER)]
    for row in participants:
        row = {"release_number": release, **row}
        lines.append("\t".join(str(row.get(c, "n/a")) for c in PARTICIPANT_HEADER))
    (folder / "participants.tsv").write_text("\n".join(lines) + "\n")
    for index, (subject, task, run, seconds) in enumerate(recordings):
        run_part = f"_run-{run}" if run is not None else ""
        name = f"{subject}_task-{task}{run_part}_eeg.bdf"
        write_bdf(folder / subject / "eeg" / name, signal(seconds, offset=10 * index))
    return folder
