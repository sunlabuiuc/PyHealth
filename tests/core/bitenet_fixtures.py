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


@torch.no_grad()
def combined_code_example(reference_encoder):
    """Trace a synthetic Dx&Tx visit, a Dx-only visit and visit padding."""
    from pyhealth.datasets import create_sample_dataset, get_dataloader
    from pyhealth.models import BiteNet

    dataset = create_sample_dataset(
        samples=[
            {"patient_id": "p0", "codes": [["DX:123", "TX:123"], ["DX:123"]],
             "interval": [1, 8], "label": 1},
            {"patient_id": "p1", "codes": [["DX:123"]], "interval": [1], "label": 0},
        ],
        input_schema={"codes": "nested_sequence", "interval": "tensor"},
        output_schema={"label": "binary"},
        dataset_name="test_bitenet_combined_codes",
    )
    batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
    model = BiteNet(
        dataset, embedding_dim=4, heads=2, code_attention=True,
        reference_encoder=reference_encoder,
    ).eval()
    ids = batch["codes"]
    table = model.embedding_model.embedding_layers["codes"]
    table.weight[ids[0, 0]] = torch.tensor([[1., 2., 3., 4.], [4., 3., 2., 1.]])
    layer = model.code_encoder.layers[0]
    # With identity projections each query receives exactly its sole peer.
    if reference_encoder:
        layer.qkv.weight.copy_(torch.eye(4).repeat(3, 1))
    else:
        layer.self_attn.in_proj_weight.copy_(torch.eye(4).repeat(3, 1))
        layer.self_attn.out_proj.weight.copy_(torch.eye(4))
    inputs = []
    hook = layer.norm1.register_forward_pre_hook(
        lambda module, args: inputs.append(args[0])
    )
    try:
        model(**batch)
    finally:
        hook.remove()
    embedded = table(ids)
    return ids, inputs[0].reshape_as(embedded) - embedded


@torch.no_grad()
def code_attention_example(model):
    """Measure the attention term before normalization on three visits.

    Identity values and output projection expose the selected peer. A unit
    bias makes leakage through a fully masked projection visible.
    """
    layer = model.code_encoder.layers[0]
    attn = layer.self_attn
    attn.in_proj_weight.zero_()
    attn.in_proj_weight[8:].copy_(torch.eye(4))
    attn.out_proj.weight.copy_(torch.eye(4))
    attn.out_proj.bias.fill_(1)
    codes = torch.eye(4)[:3].repeat(3, 1, 1)
    mask = torch.tensor([[True, True, False], [True, False, False], [False] * 3])
    inputs = []
    hook = layer.norm1.register_forward_pre_hook(
        lambda module, args: inputs.append(args[0])
    )
    try:
        pooled = model._pool_embedding(codes.unsqueeze(0), mask.unsqueeze(0))
    finally:
        hook.remove()
    return inputs[0] - codes, pooled


def encoder_reference():
    """TensorFlow 2.18.1, legacy Keras, Xueping/BiteNet f9760e5.

    EncoderStack(version='original', train=False), one diagonal block,
    two heads, width four, all codes valid. The five Keras kernels are
    roll(I, i, axis=1) * (i+1)/5 in Q, K, V, hidden, output order.
    Differentiate the sum of the first feature over all three codes.
    """
    from pyhealth.models.bitenet import BiteNetEncoder

    encoder = BiteNetEncoder(
        4, heads=2, direction="code", reference_encoder=True
    ).eval()
    layer = encoder.layers[0]
    kernels = [torch.eye(4).roll(i, 1).T * (i + 1) / 5 for i in range(5)]
    with torch.no_grad():
        layer.qkv.weight.copy_(torch.cat(kernels[:3]))
        for linear, kernel in zip((layer.linear1, layer.linear2), kernels[3:]):
            linear.weight.copy_(kernel)
            linear.bias.copy_(torch.tensor([.1, -.2, .3, -.4]))
    x = torch.tensor([[[1., 2., 3., 4.], [2., -1., 1., 3.], [-1., 3., 2., 1.]]])
    output = torch.tensor([[
        [-1.3653176, -.52714276, 1.1296992, .76276106],
        [.49925563, -1.7229966, .48292992, .740811],
        [-.16283147, 1.2871726, .35559693, -1.4799383],
    ]])
    gradient = torch.tensor([[
        [-.01803835, -.47573698, .252123, .17606686],
        [.29365334, -.01647831, .02127001, -.27012196],
        [.3604881, .20384595, -.14494129, -.40634063],
    ]])
    return encoder, x, output, gradient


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
    model = BiteNet(dataset, embedding_dim=4, heads=2, interval_key="day_ids",
                    code_attention=True).eval()
    contribution, _ = code_attention_example(model)
    print("Attention before residual addition (pair, singleton, padding)")
    print(contribution)
    for use_reference in (False, True):
        code_ids, contribution = combined_code_example(use_reference)
        print("Combined Dx&Tx IDs", code_ids)
        print("Peer contributions, reference_encoder =", use_reference, contribution)
    encoder, x, expected, gradient = encoder_reference()
    with torch.enable_grad():
        y = encoder(x.requires_grad_())
        grad = torch.autograd.grad(y[..., 0].sum(), x)[0]
    print("TensorFlow vs PyTorch encoder max absolute error")
    print("Output", (y - expected).abs().max().item())
    print("Input gradient", (grad - gradient).abs().max().item())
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
