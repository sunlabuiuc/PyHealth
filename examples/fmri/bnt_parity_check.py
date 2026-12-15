"""Check that the PyHealth port of Brain Network Transformer matches the original.

Author: Axel Coiffard-Donaty
Paper: X. Kan, W. Dai, H. Cui, Z. Zhang, Y. Guo, C. Yang. "Brain Network
    Transformer". NeurIPS 2022. https://arxiv.org/abs/2210.06681
Description: Builds the official ``BrainNetworkTransformer`` and
    ``pyhealth.models.BrainNetworkTransformer`` with the same configuration,
    copies the official weights into the port, feeds both the same random
    connectivity matrices in evaluation mode, and reports the largest
    absolute difference of the logits and of the cluster assignments, in
    single and double precision. It also checks that a freshly built port
    initializes its cluster centres the same way as the official code from
    the same random seed. The script exits with status 1 if a double-
    precision difference exceeds ``--tolerance``.

    The official encoder layer was written for PyTorch 1.x and needs two
    shims on PyTorch 2, applied here without changing what it computes:
    its ``_sa_block`` override does not accept the ``is_causal`` argument
    that PyTorch 2 passes, and its constructor passes ``device`` and
    ``dtype`` by position, so that on PyTorch 2.1 and later ``device=None``
    lands on the new ``bias`` argument and the layer is built without any
    bias. The shim passes them by keyword, which restores the biases of the
    model the authors trained.

Requirements: a clone of https://github.com/Wayfear/BrainNetworkTransformer
    and ``pip install omegaconf``, which the official code imports.

Usage:
    git clone https://github.com/Wayfear/BrainNetworkTransformer /path/to/BNT
    python examples/fmri/bnt_parity_check.py --official-repo /path/to/BNT
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset
from pyhealth.models import BrainNetworkTransformer

SEED = 0
BATCH_SIZE = 4
# cc200 atlas, the authors' setting for ABIDE.
NODE_NUM = 200
CLUSTERS = 100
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
        help="Path to a clone of https://github.com/Wayfear/BrainNetworkTransformer.",
    )
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    return parser.parse_args()


def official_model(repo: Path, pos_encoding: str) -> torch.nn.Module:
    """Build the official model with the configuration of ``bnt.yaml``.

    Args:
        repo: Clone of the official repository.
        pos_encoding: ``"none"`` or ``"identity"``.

    Returns:
        The official model.
    """
    sys.path.insert(0, str(repo))
    from omegaconf import OmegaConf
    from source.models.BNT import bnt, components

    layer = components.InterpretableTransformerEncoder
    if not getattr(layer, "_pytorch2_shims", False):
        original = layer._sa_block

        def _sa_block(self, x, attn_mask, key_padding_mask, is_causal=False):
            return original(self, x, attn_mask, key_padding_mask)

        def __init__(
            self,
            d_model,
            nhead,
            dim_feedforward=2048,
            dropout=0.1,
            activation=torch.nn.functional.relu,
            layer_norm_eps=1e-5,
            batch_first=False,
            norm_first=False,
            device=None,
            dtype=None,
        ):
            torch.nn.TransformerEncoderLayer.__init__(
                self,
                d_model,
                nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation=activation,
                layer_norm_eps=layer_norm_eps,
                batch_first=batch_first,
                norm_first=norm_first,
                device=device,
                dtype=dtype,
            )
            self.attention_weights = None

        layer._sa_block = _sa_block
        layer.__init__ = __init__
        layer._pytorch2_shims = True

    config = OmegaConf.create(
        {
            "dataset": {"node_sz": NODE_NUM},
            "model": {
                "sizes": [360, CLUSTERS],
                "pooling": [False, True],
                "pos_encoding": pos_encoding,
                "orthogonal": True,
                "freeze_center": True,
                "project_assignment": True,
                "pos_embed_dim": NODE_NUM,
            },
        }
    )
    return bnt.BrainNetworkTransformer(config)


def port_model(pos_encoding: str) -> BrainNetworkTransformer:
    """Build the port on a two-class dataset, so that it has two logits.

    Args:
        pos_encoding: ``"none"`` or ``"identity"``.

    Returns:
        The port.
    """
    rng = np.random.default_rng(SEED)
    samples = [
        {
            "patient_id": f"p{i}",
            "connectivity": rng.uniform(-1, 1, (NODE_NUM, NODE_NUM)).astype(np.float32),
            "label": i % 2,
        }
        for i in range(4)
    ]
    dataset = create_sample_dataset(
        samples=samples,
        input_schema={"connectivity": "tensor"},
        output_schema={"label": "multiclass"},
        dataset_name="bnt_parity",
    )
    return BrainNetworkTransformer(dataset, pos_encoding=pos_encoding)


def official_outputs(model, x):
    """Logits and assignments of the official model, read with hooks."""
    assignments = []
    hooks = [
        layer.dec.register_forward_hook(lambda _m, _i, out: assignments.append(out[1]))
        for layer in model.attention_list
        if layer.pooling
    ]
    logits = model(None, x)
    for hook in hooks:
        hook.remove()
    return logits, assignments


def main() -> int:
    """Run the comparison.

    Returns:
        0 if every double-precision difference is within the tolerance,
        1 otherwise.
    """
    args = parse_args()
    repo = Path(args.official_repo)
    worst = {torch.float32: 0.0, torch.float64: 0.0}

    # Same seed, same construction order: the cluster centres must match.
    torch.manual_seed(SEED)
    official_centres = (
        official_model(repo, "none").attention_list[1].dec.assignment.cluster_centers
    )
    torch.manual_seed(SEED)
    port_centres = port_model("none").attention_list[1].dec.assignment.cluster_centers
    centre_diff = (official_centres - port_centres).abs().max().item()
    print(f"initial cluster centres, max |diff| = {centre_diff:.3e}")

    for pos_encoding in ("none", "identity"):
        torch.manual_seed(SEED)
        official = official_model(repo, pos_encoding)
        port = port_model(pos_encoding)
        # The official layer registers the node encoder twice, under
        # ``encoder`` and ``dec.encoder``; the port keeps only the second.
        state = {
            key: value
            for key, value in official.state_dict().items()
            if ".encoder." not in key or ".dec.encoder." in key
        }
        port.load_state_dict(state, strict=False)
        missing = set(port.state_dict()) - set(state) - {"_dummy_param"}
        unexpected = set(state) - set(port.state_dict())
        print(
            f"{pos_encoding}: missing {sorted(missing)}, unexpected {sorted(unexpected)}"
        )
        if missing or unexpected:
            return 1
        official.eval()
        port.eval()
        generator = torch.Generator().manual_seed(SEED)
        x = torch.rand(BATCH_SIZE, NODE_NUM, NODE_NUM, generator=generator) * 2 - 1
        for dtype in (torch.float32, torch.float64):
            official.to(dtype)
            port.to(dtype)
            with torch.no_grad():
                ref_logits, ref_assign = official_outputs(official, x.to(dtype))
                out = port(connectivity=x.to(dtype), return_assignments=True)
            diffs = {
                "logits": (ref_logits - out["logit"]).abs().max().item(),
                "assignments": max(
                    (a - b).abs().max().item()
                    for a, b in zip(ref_assign, out["assignments"])
                ),
            }
            for name, diff in diffs.items():
                worst[dtype] = max(worst[dtype], diff)
                print(
                    f"{pos_encoding:8s} {str(dtype)[6:]:7s} {name:11s}: "
                    f"max |diff| = {diff:.3e}"
                )

    print(f"worst difference in float32: {worst[torch.float32]:.3e} (rounding)")
    passed = worst[torch.float64] <= args.tolerance and centre_diff == 0.0
    print(
        f"worst difference in float64: {worst[torch.float64]:.3e}, "
        f"tolerance {args.tolerance:.0e}; centres identical: {centre_diff == 0.0}: "
        f"{'PASS' if passed else 'FAIL'}"
    )
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
