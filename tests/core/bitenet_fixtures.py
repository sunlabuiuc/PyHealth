"""Shared BiteNet fixtures for tests/core/test_bitenet.py.

Run python -m tests.core.bitenet_fixtures to inspect the hand calculation,
NumPy reference and PyTorch scores without training or patient data.
"""

import numpy as np
import torch


def interval_dataset(key="day_ids"):
    """Histories on days [0, 7, 40] and [0] with one-based elapsed day IDs."""
    from pyhealth.datasets import create_sample_dataset

    return create_sample_dataset(
        samples=[
            {"patient_id": "p0", "conditions": [["a", "b"], ["b"], ["c"]],
             key: [1, 8, 41], "label": 1},
            {"patient_id": "p1", "conditions": [["c"]],
             key: [1], "label": 0},
        ],
        input_schema={"conditions": "nested_sequence", key: "tensor"},
        output_schema={"label": "binary"},
        dataset_name="test_bitenet_day_ids",
    )


def embedding_reference():
    """Fixed D=4 lookup verified with EmbeddingSharedWeights at f9760e5.

    ID zero deliberately has nonzero weights. Mask it before multiplying
    by sqrt(4). The loss for the gradient check sums all output elements.
    """
    ids = torch.tensor([[1, 0, 2]])
    weights = torch.tensor([
        [9., 9., 9., 9.],
        [1., -2., 0.5, 0.],
        [-0.25, 1., 2., 3.],
    ])
    expected = torch.tensor([[
        [2., -4., 1., 0.],
        [0., 0., 0., 0.],
        [-0.5, 2., 4., 6.],
    ]])
    gradient = torch.tensor([[0.] * 4, [2.] * 4, [2.] * 4])
    return ids, weights, expected, gradient


def pooling_reference():
    """Compute the two-feature example independently of the PyTorch scorer."""
    codes = np.array([[1., 10.], [3., 30.]])
    scores = np.diag([np.log(3.), np.log(3.)])
    weights = np.exp(scores)
    weights /= weights.sum(axis=0, keepdims=True)
    return codes, weights, (codes * weights).sum(axis=0)


@torch.no_grad()
def set_pooling_weights(pool):
    """Map x to t=(x[0]-1)/2, then score features by log(3) * (1-t, t)."""
    first, last = pool.net[0], pool.net[-1]
    first.weight.zero_()
    first.bias.zero_()
    first.weight[0, 0] = 0.5
    first.bias[0] = -0.5
    last.weight.zero_()
    last.bias.zero_()
    last.weight[0, 0] = -np.log(3.)
    last.bias[0] = np.log(3.)
    last.weight[1, 0] = np.log(3.)


@torch.no_grad()
def main():
    from pyhealth.models import BiteNet
    from pyhealth.models.bitenet import AttentionPooling

    codes, weights, expected = pooling_reference()
    pool = AttentionPooling(2, feature_wise=True).double().eval()
    set_pooling_weights(pool)
    x = torch.from_numpy(codes).unsqueeze(0)  # Add a batch dimension.
    scores = pool.net(x)
    print("Codes (rows) and features (columns)\n", codes)
    print("PyTorch scores\n", scores[0])
    print("NumPy weights\n", weights)
    print("PyTorch weights\n", scores.softmax(dim=1)[0])
    print("Hand calculation: (0.75*1 + 0.25*3, 0.25*10 + 0.75*30)")
    print("NumPy pooled", expected)
    print("PyTorch pooled", pool(x)[0])

    ids, table, reference, _ = embedding_reference()
    print("Embedding IDs", ids)
    print("TensorFlow reference", reference)
    dataset = interval_dataset()
    for enabled in (False, True):
        model = BiteNet(
            dataset, embedding_dim=4, interval_key="day_ids",
            pos_encoding="embedding", reference_embeddings=enabled,
        ).eval()
        codes = model.embedding_model.embedding_layers["conditions"]
        temporal = model.temporal_encoding
        codes.weight[:3].copy_(table)
        temporal.interval_embeddings.weight[:3].copy_(table)
        print("Reference embeddings enabled", enabled)
        print("Code lookup", codes(ids))
        print("Day lookup", temporal(seq_len=3, interval_ids=ids))
    print("For pass/fail checks run python -m pytest -q tests/core/test_bitenet.py")


if __name__ == "__main__":
    main()
