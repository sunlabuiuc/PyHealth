"""Check that the PyHealth port of LaBraM matches the official implementation.

Author: Axel Coiffard-Donaty
Paper: W.-B. Jiang, L.-M. Zhao, B.-L. Lu. "Large Brain Model for Learning
    Generic Representations with Tremendous EEG Data in BCI". ICLR 2024.
    https://openreview.net/forum?id=QzTpTRVtrP
Description: Loads the official ``labram-base.pth`` checkpoint into the
    official ``NeuralTransformer`` and into ``pyhealth.models.labram``, feeds
    both the same random signals, and reports the largest absolute difference
    between their outputs (pooled embeddings and patch tokens), in single and
    in double precision. The two implementations order some additions
    differently, so in single precision they differ by rounding, in
    proportion to the magnitude of the outputs. The pass criterion is
    therefore the double-precision difference, where rounding is negligible:
    the script exits with status 1 if it exceeds ``--tolerance``.

Requirements: a clone of https://github.com/935963004/LaBraM (it holds the
    code and ``checkpoints/labram-base.pth``) and ``pip install timm``, which
    the official code imports. PyHealth itself does not need ``timm``.

Usage:
    git clone https://github.com/935963004/LaBraM /path/to/LaBraM
    python examples/eeg/eeg_models/labram_parity_check.py \\
        --official-repo /path/to/LaBraM
"""

import argparse
import sys
from pathlib import Path

import torch

from pyhealth.models.labram import (
    _CHECKPOINT_SAFE_GLOBALS,
    LaBraMEncoder,
    channel_indices,
    load_labram_state_dict,
)
from pyhealth.tasks.tuh_referential_tasks import TUH_REFERENTIAL_CHANNELS

SEED = 0
BATCH_SIZE = 2
PATCH_SIZE = 200
# The 23 referential channels the authors fine-tune on (TUAB and TUEV).
TUH_CHANNELS = list(TUH_REFERENTIAL_CHANNELS)
# Window lengths in seconds: TUAB uses 10 s windows, TUEV 5 s, and 16 s is the
# longest input the temporal embedding accepts.
WINDOW_SECONDS = (10, 5, 16)
# Largest accepted absolute difference in double precision.
DEFAULT_TOLERANCE = 1e-9


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--official-repo",
        required=True,
        help="Path to a clone of https://github.com/935963004/LaBraM.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Checkpoint path. Default: checkpoints/labram-base.pth in the clone.",
    )
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    return parser.parse_args()


def build_official(repo: Path, checkpoint: Path) -> torch.nn.Module:
    """Build the official LaBraM-Base and load the checkpoint as its script does.

    Mirrors ``run_class_finetuning.py``: weights under the ``model`` key, the
    ``student.`` prefix removed, non-strict loading. The fine-tuning flags are
    those of the README (``--abs_pos_emb``, ``--disable_qkv_bias``,
    ``--disable_rel_pos_bias``, mean pooling, layer scale 0.1).

    Args:
        repo: Clone of the official repository.
        checkpoint: Path to ``labram-base.pth``.

    Returns:
        The official model in evaluation mode, without classification head.
    """
    sys.path.insert(0, str(repo))
    import modeling_finetune  # the official module, from the clone

    model = modeling_finetune.labram_base_patch200_200(
        num_classes=0,
        drop_path_rate=0.0,
        use_mean_pooling=True,
        use_abs_pos_emb=True,
        use_rel_pos_bias=False,
        init_values=0.1,
        qkv_bias=False,
    )
    with torch.serialization.safe_globals(_CHECKPOINT_SAFE_GLOBALS):
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state_dict = {
        key[len("student.") :]: value
        for key, value in state_dict["model"].items()
        if key.startswith("student.")
    }
    result = model.load_state_dict(state_dict, strict=False)
    print(f"official model: missing {result.missing_keys}")
    print(f"official model: unexpected {result.unexpected_keys}")
    return model.eval()


def main() -> int:
    """Run the comparison.

    Returns:
        0 if every difference is within the tolerance, 1 otherwise.
    """
    args = parse_args()
    repo = Path(args.official_repo)
    checkpoint = (
        Path(args.checkpoint)
        if args.checkpoint
        else repo / "checkpoints" / "labram-base.pth"
    )

    official = build_official(repo, checkpoint)
    torch.manual_seed(SEED)
    port = LaBraMEncoder()
    result = port.load_state_dict(load_labram_state_dict(str(checkpoint)), strict=False)
    print(f"port: missing {result.missing_keys}")
    print(f"port: unexpected {result.unexpected_keys}")
    port.eval()
    # fc_norm is not in the checkpoint; both models leave it at its
    # initialization (weight 1, bias 0), so the outputs stay comparable.

    input_chans = torch.tensor([0] + channel_indices(TUH_CHANNELS))
    worst = {torch.float32: 0.0, torch.float64: 0.0}
    cases = [(dtype, seconds) for dtype in worst for seconds in WINDOW_SECONDS]
    for dtype, seconds in cases:
        official.to(dtype)
        port.to(dtype)
        # Same signals in both precisions: the generator restarts per case.
        generator = torch.Generator().manual_seed(SEED + seconds)
        x = torch.randn(
            BATCH_SIZE,
            len(TUH_CHANNELS),
            seconds,
            PATCH_SIZE,
            generator=generator,
            dtype=torch.float64,
        ).to(dtype)
        with torch.no_grad():
            pairs = {
                "embeddings": (
                    official.forward_features(x, input_chans=input_chans.tolist()),
                    port(x, input_chans),
                ),
                "patch tokens": (
                    official.forward_features(
                        x, input_chans=input_chans.tolist(), return_patch_tokens=True
                    ),
                    port(x, input_chans, return_patch_tokens=True),
                ),
            }
        for name, (reference, ported) in pairs.items():
            diff = (reference - ported).abs().max().item()
            scale = reference.abs().max().item()
            worst[dtype] = max(worst[dtype], diff)
            print(
                f"{str(dtype)[6:]}, {len(TUH_CHANNELS)} channels x {seconds:2d} s, "
                f"{name:12s}: "
                f"shape {tuple(ported.shape)}, max |diff| = {diff:.3e} "
                f"(max |reference| = {scale:.3f})"
            )

    print(f"worst difference in float32: {worst[torch.float32]:.3e} (rounding)")
    passed = worst[torch.float64] <= args.tolerance
    print(
        f"worst difference in float64: {worst[torch.float64]:.3e}, "
        f"tolerance {args.tolerance:.0e}: {'PASS' if passed else 'FAIL'}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
