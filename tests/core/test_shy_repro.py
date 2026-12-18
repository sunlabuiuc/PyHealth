"""Synthetic tests for the SHyRepro model.

Run from the repository root with:
    python -m pytest tests/core/test_shy_repro.py

The first group of tests checks one method at a time on a hand-built model:
incidence construction, message passing, augmentation, phenotype extraction
and embedding, prediction, and the four terms in SHy's paper objective.

The second group builds the full model from a three-patient synthetic dataset
and checks the constructor, the ICD-9 hierarchy mapping, forward and backward,
inference without labels, and the ablation switches. A small fake ICD-9 table
stands in for PyHealth's ICD9CM map, so no file is downloaded.
"""

import warnings
from typing import ClassVar
from unittest.mock import patch

import torch
from torch import nn

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import SHyRepro


def make_hypergraph_builder(num_nodes: int = 6) -> SHyRepro:
    """Create just enough SHy state to call construct_initial_hypergraph."""
    # Bypass SHy.__init__: graph construction only needs these two attributes.
    model = object.__new__(SHyRepro)
    nn.Module.__init__(model)
    model.feature_key = "conditions"
    model.num_nodes = num_nodes
    model.pad_idx = 0
    model.unk_idx = 1
    return model


def make_message_passing_model(num_nodes: int = 6) -> SHyRepro:
    """Create a one-layer identity UniGIN update for transparent expected values."""
    model = make_hypergraph_builder(num_nodes)
    # Identity weights and zero epsilon make the update equal to:
    # old code vector + the mean vector of each visit containing that code.
    model.message_layers = nn.ModuleList([nn.Identity()])
    model.message_eps = nn.ParameterList([nn.Parameter(torch.tensor(0.0))])
    model.message_activation = nn.LeakyReLU()
    return model


def make_augmentation_model(num_nodes: int = 7) -> SHyRepro:
    """Create deterministic augmentation settings without loading a dataset."""
    model = make_hypergraph_builder(num_nodes)
    # Two original edges per patient and p=0.5 means exactly one new edge each.
    model.augmentation_ratio = 0.5
    model.num_similarity_heads = 1
    model.phenotype_code_chunk_size = 2
    # A simple positive feature weighting makes hand-computed cosine scores clear.
    model.similarity_projections = nn.Parameter(torch.tensor([[1.0, 1.0]]))
    return model


def make_phenotype_extraction_model(
    num_nodes: int = 7, num_phenotypes: int = 3
) -> SHyRepro:
    """Create small independent mask MLPs for a synthetic extraction check."""
    model = make_hypergraph_builder(num_nodes)
    model.num_phenotypes = num_phenotypes
    model.phenotype_temperature = 1.0
    model.phenotype_code_chunk_size = 2
    # The scorer input is [code embedding || visit embedding], each of width 2.
    model.phenotype_extractors = nn.ModuleList(
        [
            nn.Sequential(nn.Linear(4, 5), nn.ReLU(), nn.Linear(5, 1))
            for _ in range(num_phenotypes)
        ]
    )
    return model


def make_temporal_embedding_model(
    embedding_dim: int = 2, hidden_dim: int = 3
) -> SHyRepro:
    """Create the GRU and temporal-attention modules without a real dataset."""
    model = make_hypergraph_builder(num_nodes=4)
    model.num_phenotypes = 2
    model.hidden_dim = hidden_dim
    model.phenotype_gru = nn.GRU(
        input_size=embedding_dim,
        hidden_size=hidden_dim,
        batch_first=True,
    )
    model.temporal_attention = nn.Sequential(
        nn.Linear(hidden_dim, hidden_dim),
        nn.Tanh(),
        nn.Linear(hidden_dim, 1),
    )
    return model


def make_phenotype_prediction_model(prediction_activation: str) -> SHyRepro:
    """Create small attention/classifier modules for Eq. 13–15 tests."""
    model = make_hypergraph_builder(num_nodes=4)
    model.hidden_dim = 2
    model.num_phenotypes = 3
    model.phenotype_attention_dim = 4
    model.num_phenotype_attention_heads = 2
    model.prediction_activation = prediction_activation
    model.phenotype_query_projection = nn.Linear(2, 4)
    model.phenotype_key_projection = nn.Linear(2, 4)
    model.phenotype_value_projection = nn.Linear(2, 4)
    model.phenotype_self_attention = nn.MultiheadAttention(
        embed_dim=4,
        num_heads=2,
        batch_first=True,
    )
    model.phenotype_importance = nn.Linear(4, 1, bias=False)
    model.diagnosis_classifier = nn.Linear(2, 3)
    # Fixed classifier parameters make the softmax/sigmoid ablation comparison
    # deterministic while still giving each phenotype a different prediction.
    with torch.no_grad():
        model.diagnosis_classifier.weight.copy_(
            torch.tensor(
                [
                    [0.5, -0.25],
                    [-0.2, 0.4],
                    [0.3, 0.1],
                ]
            )
        )
        model.diagnosis_classifier.bias.copy_(torch.tensor([0.4, -0.2, -0.5]))
    return model


def make_loss_model() -> SHyRepro:
    """Build the tiny decoder/loss components without a dataset or ICD lookup."""
    model = make_hypergraph_builder(num_nodes=3)
    model.num_phenotypes = 2
    model.embedding_dim = 2
    model.hidden_dim = 2
    model.fidelity_loss_weight = 2.0
    model.distinct_loss_weight = 3.0
    model.alpha_loss_weight = 0.5
    model.hypergraph_decoder_gru = nn.GRU(4, 2, batch_first=True)
    model.hypergraph_decoder_output = nn.Linear(2, 3)
    return model


def test_patient_blocks_are_separate() -> None:
    # Two patients, each with two padded visit slots and two padded code slots.
    # Patient 0: visit 0 has codes 2 and 3; visit 1 has code 4.
    # Patient 1: visit 0 has code 5; visit 1 is entirely padding.
    codes = torch.tensor(
        [
            [[2, 3], [4, 0]],
            [[5, 0], [0, 0]],
        ],
        dtype=torch.long,
    )

    model = make_hypergraph_builder(num_nodes=6)
    incidence, valid_visits = model.construct_initial_hypergraph(codes)

    # H has one [code rows, visit columns] matrix per patient.
    assert incidence.shape == (2, 6, 2), incidence.shape
    assert valid_visits.tolist() == [[True, True], [True, False]]

    # Patient 0: visit 0 connects codes 2,3; visit 1 connects code 4.
    assert incidence[0, 2, 0].item() == 1.0
    assert incidence[0, 3, 0].item() == 1.0
    assert incidence[0, 4, 1].item() == 1.0

    # Patient 1 has its own matrix: visit 0 connects code 5, visit 1 is padding.
    assert incidence[1, 5, 0].item() == 1.0
    assert incidence[1, :, 1].sum().item() == 0.0

    # The shared diagnosis ID 5 is represented independently for each patient.
    # Patient 0 did not have code 5, while patient 1 does.
    assert incidence[0, 5, :].sum().item() == 0.0
    assert incidence[1, 5, 0].item() == 1.0

    # Unknown ID 1 is not a diagnosis node. An unknown-only visit has no links
    # and is therefore marked invalid, just like a padding-only visit.
    unknown_only = torch.tensor([[[1, 0]]], dtype=torch.long)
    unknown_H, unknown_valid_visits = model.construct_initial_hypergraph(unknown_only)
    assert unknown_H.shape == (1, 6, 1), unknown_H.shape
    assert unknown_H.sum().item() == 0.0
    assert unknown_valid_visits.tolist() == [[False]]

    print("Hypergraph construction checks passed.")
    print("Batched incidence shape [patients, codes, visits]:", tuple(incidence.shape))
    print("Valid visits:", valid_visits.tolist())
    for patient_idx, patient_H in enumerate(incidence):
        print(f"Patient {patient_idx} incidence matrix:\n", patient_H)


def test_message_passing_updates_codes_without_cross_patient_mixing() -> None:
    # Patient 0 has visit {2,3} and visit {4}; patient 1 has visit {5}.
    codes = torch.tensor(
        [
            [[2, 3], [4, 0]],
            [[5, 0], [0, 0]],
        ],
        dtype=torch.long,
    )
    model = make_message_passing_model(num_nodes=6)
    H, _ = model.construct_initial_hypergraph(codes)

    # One-dimensional initial M makes the arithmetic easy to follow.
    # Patient 0's first visit averages (2 + 4) / 2 = 3; its second is 8.
    # Patient 1's visit has only code 5, so its visit vector is 10.
    initial_M = torch.tensor([[0.0], [0.0], [2.0], [4.0], [8.0], [10.0]])
    updated = model.message_passing(H, initial_M)

    assert updated.shape == (2, 6, 1), updated.shape
    # Code 2 receives visit-0's mean: 2 + 3 = 5.
    assert torch.isclose(updated[0, 2, 0], torch.tensor(5.0))
    # Code 3 receives the same visit mean: 4 + 3 = 7.
    assert torch.isclose(updated[0, 3, 0], torch.tensor(7.0))
    # Code 4 receives visit-1's mean: 8 + 8 = 16.
    assert torch.isclose(updated[0, 4, 0], torch.tensor(16.0))
    # Code 5 in patient 1 receives only patient 1's visit: 10 + 10 = 20.
    assert torch.isclose(updated[1, 5, 0], torch.tensor(20.0))
    # Patient 1 did not have code 2, so patient 0's message cannot update it.
    assert torch.isclose(updated[1, 2, 0], torch.tensor(2.0))


def test_missing_diagnosis_augmentation_adds_only_valid_patient_local_edges() -> None:
    # Create two patients with two observed visits and one padded visit column.
    # The matrices are patient-specific: each patient has two original links.
    H = torch.zeros((2, 7, 3), dtype=torch.float32)
    H[0, 2, 0] = 1.0  # Patient 0: code 2 is in visit 0.
    H[0, 4, 1] = 1.0  # Patient 0: code 4 is in visit 1.
    H[1, 5, 0] = 1.0  # Patient 1: code 5 is in visit 0.
    H[1, 6, 1] = 1.0  # Patient 1: code 6 is in visit 1.
    # Visit column 2 is empty for both patients (batch padding).

    # Supply embeddings where we can predict the strongest missing links:
    # Patient 0's code 3 best matches visit 0; patient 1's code 2 best matches
    # visit 1. The patients intentionally have different visit embeddings.
    node_states = torch.zeros((2, 7, 2), dtype=torch.float32)
    node_states[0, 2] = torch.tensor([1.0, 0.0])
    node_states[0, 3] = torch.tensor([0.9, 0.1])
    node_states[0, 4] = torch.tensor([0.0, 1.0])
    node_states[1, 2] = torch.tensor([1.0, 0.0])
    node_states[1, 3] = torch.tensor([0.8, 0.2])
    node_states[1, 5] = torch.tensor([0.0, 1.0])
    node_states[1, 6] = torch.tensor([1.0, 0.0])

    visit_states = torch.zeros((2, 3, 2), dtype=torch.float32)
    visit_states[0, 0] = torch.tensor([1.0, 0.0])
    visit_states[0, 1] = torch.tensor([0.0, 1.0])
    visit_states[1, 0] = torch.tensor([0.0, 1.0])
    visit_states[1, 1] = torch.tensor([1.0, 0.0])
    # Visit column 2 stays zero and should never receive an augmented edge.

    model = make_augmentation_model()
    augmented_H, added_edges = model.augment_hypergraph(H, node_states, visit_states)

    # Each patient has two original edges, so floor(0.5 * 2) adds one link.
    assert added_edges.sum(dim=(1, 2)).tolist() == [1.0, 1.0]
    # The strongest pair is selected separately for each patient's embeddings.
    assert added_edges[0, 3, 0].item() == 1.0
    assert added_edges[1, 2, 1].item() == 1.0

    # No selected pair was already present, and the original H is preserved.
    assert torch.all((added_edges * H) == 0)
    assert torch.equal(augmented_H, H + added_edges)
    # Padding and unknown code rows (IDs 0 and 1) are never augmented.
    assert added_edges[:, 0:2, :].sum().item() == 0.0
    # Empty padded visit columns are not candidates for added connections.
    assert added_edges[:, :, 2].sum().item() == 0.0

    print("Missing-diagnosis augmentation checks passed.")
    print("New edges per patient:", added_edges.sum(dim=(1, 2)).tolist())


def test_sparse_phenotype_scoring_matches_full_grid_reference() -> None:
    """Sparse edge scoring must match the previous full-grid calculation."""
    torch.manual_seed(2026)
    H_augmented = torch.zeros((2, 7, 3), dtype=torch.float32)
    H_augmented[0, 2, 0] = 1.0
    H_augmented[0, 3, 0] = 1.0
    H_augmented[0, 4, 1] = 1.0
    H_augmented[1, 5, 0] = 1.0
    H_augmented[1, 6, 1] = 1.0
    H_augmented[1, 2, 1] = 1.0
    node_states = torch.randn((2, 7, 2))
    visit_states = torch.randn((2, 3, 2))
    model = make_phenotype_extraction_model(num_phenotypes=3)
    model.eval()

    # New implementation: only links in H_augmented are passed through the MLPs.
    sparse_graphs, sparse_gram, sparse_edges = model.extract_phenotypes(
        H_augmented, node_states, visit_states, sample=False
    )

    # Reference implementation: reproduce the previous dense code-by-visit
    # scoring, then apply the same H~ mask used to form phenotype subgraphs.
    full_grid_logits = []
    for extractor in model.phenotype_extractors:
        first_linear, activation, output_linear = extractor
        code_hidden = torch.nn.functional.linear(
            node_states, first_linear.weight[:, : node_states.size(-1)]
        )
        visit_hidden = torch.nn.functional.linear(
            visit_states,
            first_linear.weight[:, node_states.size(-1) :],
            first_linear.bias,
        )
        pair_hidden = activation(
            code_hidden[:, :, None, :] + visit_hidden[:, None, :, :]
        )
        full_grid_logits.append(output_linear(pair_hidden).squeeze(-1))

    full_grid_logits = torch.stack(full_grid_logits, dim=1)  # [B,K,N,V]
    full_grid_masks = (full_grid_logits >= 0).to(H_augmented.dtype)
    valid_code_rows = torch.ones(7, dtype=torch.bool)
    valid_code_rows[model.pad_idx] = False
    valid_code_rows[model.unk_idx] = False
    valid_visits = H_augmented.sum(dim=1) > 0
    valid_pairs = valid_code_rows[None, :, None] & valid_visits[:, None, :]
    full_grid_masks = full_grid_masks * valid_pairs[:, None].to(H_augmented.dtype)
    reference_graphs = H_augmented[:, None] * full_grid_masks
    reference_gram = torch.einsum("bkcv,blcv->bvkl", reference_graphs, reference_graphs)
    reference_edges = (H_augmented > 0).nonzero(as_tuple=False)

    # The fixture has more valid diagnosis-visit combinations than graph links.
    num_valid_pairs = int(
        (valid_code_rows[None, :, None] & valid_visits[:, None, :]).sum().item()
    )
    assert reference_edges.size(0) < num_valid_pairs

    # Chunking changes coordinate order, so compare sorted linear coordinates.
    def sort_edge_coordinates(coordinates: torch.Tensor) -> torch.Tensor:
        edge_keys = (
            coordinates[:, 0] * H_augmented.size(1) * H_augmented.size(2)
            + coordinates[:, 1] * H_augmented.size(2)
            + coordinates[:, 2]
        )
        return coordinates[edge_keys.argsort()]

    assert torch.equal(
        sort_edge_coordinates(sparse_edges), sort_edge_coordinates(reference_edges)
    )
    torch.testing.assert_close(sparse_graphs.to_dense(), reference_graphs)
    torch.testing.assert_close(sparse_gram, reference_gram)
    print("Sparse phenotype scoring matches the full-grid reference.")


def test_phenotype_extraction_masks_only_augmented_patient_edges() -> None:
    # Build a tiny augmented graph: two patients, seven code rows, three visits.
    # Visit 2 is padding for both patients; code rows 0 and 1 are PAD and UNK.
    H_augmented = torch.zeros((2, 7, 3), dtype=torch.float32)
    H_augmented[0, 2, 0] = 1.0
    H_augmented[0, 3, 0] = 1.0  # Added/selected diagnosis for patient 0.
    H_augmented[0, 4, 1] = 1.0
    H_augmented[1, 5, 0] = 1.0
    H_augmented[1, 6, 1] = 1.0
    H_augmented[1, 2, 1] = 1.0  # Added/selected diagnosis for patient 1.

    # Give each diagnosis and visit a small, two-feature embedding. The optimized
    # MLP scoring evaluates only the existing H~ diagnosis-visit links.
    node_states = torch.randn((2, 7, 2), dtype=torch.float32)
    visit_states = torch.randn((2, 3, 2), dtype=torch.float32)
    model = make_phenotype_extraction_model(num_phenotypes=3)

    # Zero weights and biases make every logit exactly zero. With deterministic
    # evaluation, the 0.5 threshold therefore retains every valid code/visit
    # pair, so each phenotype subgraph equals the patient's H~ exactly.
    for extractor in model.phenotype_extractors:
        for parameter in extractor.parameters():
            nn.init.zeros_(parameter)

    # sample=False requests deterministic thresholding at probability 0.5.
    model.eval()
    phenotype_graphs, mask_gram, edge_indices = model.extract_phenotypes(
        H_augmented, node_states, visit_states, sample=False
    )
    assert phenotype_graphs.layout == torch.sparse_coo
    assert tuple(phenotype_graphs.shape) == (2, 3, 7, 3)
    assert edge_indices.shape == (6, 3), edge_indices.shape
    assert mask_gram.shape == (2, 3, 3, 3), mask_gram.shape

    # Densifying is only for these small assertions. In the model, masks remain
    # sparse so storing K phenotype graphs does not allocate K copies of all zeros.
    dense_phenotypes = phenotype_graphs.to_dense()
    assert set(dense_phenotypes.unique().tolist()).issubset({0.0, 1.0})

    # Every selected phenotype edge must already exist in that patient's H~.
    # This also ensures the mask cannot connect one patient's code to another's visit.
    allowed_edges = H_augmented.unsqueeze(1).expand_as(dense_phenotypes) > 0
    assert torch.all((dense_phenotypes == 0) | allowed_edges)
    # Since zero logits produce all-one masks, each visit's KxK Gram entries
    # equal the number of links that visit has in H~. As in the authors' code,
    # codes absent from the patient's H~ do not count toward the Gram matrix.
    links_per_visit = H_augmented.sum(dim=1)  # [B,V]
    assert torch.equal(
        mask_gram, links_per_visit[:, :, None, None].expand_as(mask_gram)
    )
    assert torch.all(mask_gram[:, 2] == 0.0)
    # With all-one masks on existing links, each phenotype subgraph must exactly
    # match its patient's augmented incidence matrix.
    assert torch.equal(
        dense_phenotypes, H_augmented.unsqueeze(1).expand_as(dense_phenotypes)
    )

    # PAD/UNK rows and padded visit columns were absent from H~, so they must
    # remain absent from every one of the K phenotype-specific sub-hypergraphs.
    assert dense_phenotypes[:, :, 0:2, :].sum().item() == 0.0
    assert dense_phenotypes[:, :, :, 2].sum().item() == 0.0

    # During training, hard Gumbel masks have binary forward values but retain a
    # straight-through gradient, allowing the phenotype MLPs to learn their masks.
    model.train()
    # Reinitialize after the deterministic all-one checks so gradients flow
    # through nontrivial MLP outputs in this separate training-mode check.
    for parameter in model.phenotype_extractors.parameters():
        nn.init.normal_(parameter, mean=0.0, std=0.1)
    sampled_graphs, sampled_gram, _ = model.extract_phenotypes(
        H_augmented, node_states, visit_states
    )
    (sampled_graphs.to_dense().sum() + sampled_gram.sum()).backward()
    final_layer = model.phenotype_extractors[0][-1]
    assert final_layer.weight.grad is not None
    assert torch.isfinite(final_layer.weight.grad).all()

    print("Phenotype extraction checks passed.")
    print("Sparse phenotype graph shape:", tuple(phenotype_graphs.shape))
    print("Scored augmented edges:", edge_indices.shape[0])


def test_phenotype_visit_embeddings_and_temporal_attention() -> None:
    # Sparse Ψ for two patients and two phenotypes. Coordinates are
    # [patient, phenotype, code, visit].
    sparse_coordinates = torch.tensor(
        [
            [0, 0, 0, 0, 1],  # patient IDs
            [0, 0, 0, 1, 0],  # phenotype IDs
            [2, 3, 2, 3, 2],  # diagnosis-code IDs
            [0, 0, 1, 1, 0],  # visit IDs
        ],
        dtype=torch.long,
    )
    phenotype_graphs = torch.sparse_coo_tensor(
        sparse_coordinates,
        torch.ones(5),
        size=(2, 2, 4, 3),
    ).coalesce()

    # Patient 0: code 2=[1,2], code 3=[3,4]. Patient 1 has its own code-2
    # vector [10,20]. These make Equation 9's per-visit sums easy to verify.
    node_states = torch.zeros((2, 4, 2), dtype=torch.float32, requires_grad=True)
    with torch.no_grad():
        node_states[0, 2] = torch.tensor([1.0, 2.0])
        node_states[0, 3] = torch.tensor([3.0, 4.0])
        node_states[1, 2] = torch.tensor([10.0, 20.0])
    valid_visits = torch.tensor(
        [[True, True, False], [True, False, False]], dtype=torch.bool
    )

    model = make_temporal_embedding_model()
    phenotype_vectors, attention_weights, visit_embeddings = (
        model.embed_phenotypes_over_time(
            phenotype_graphs,
            node_states,
            valid_visits=valid_visits,
        )
    )

    # Shapes: vectors [B,K,H], attention [B,K,V], and Equation 9 sums [B,K,V,D].
    assert phenotype_vectors.shape == (2, 2, 3), phenotype_vectors.shape
    assert attention_weights.shape == (2, 2, 3), attention_weights.shape
    assert visit_embeddings.shape == (2, 2, 3, 2), visit_embeddings.shape

    # Equation 9 sums linked diagnosis vectors: for patient 0, phenotype 0's
    # visit 0 is code2 + code3 = [4,6], and visit 1 is code2 = [1,2].
    assert torch.equal(visit_embeddings[0, 0, 0], torch.tensor([4.0, 6.0]))
    assert torch.equal(visit_embeddings[0, 0, 1], torch.tensor([1.0, 2.0]))
    # Phenotype 1 contains code 3 in visit 1 only.
    assert torch.equal(visit_embeddings[0, 1, 1], torch.tensor([3.0, 4.0]))
    # Patient 1's matching code ID uses its own embedding, with no cross-patient mix.
    assert torch.equal(visit_embeddings[1, 0, 0], torch.tensor([10.0, 20.0]))
    assert torch.equal(visit_embeddings[1, 1], torch.zeros((3, 2)))

    # Attention normalizes over valid visits and assigns no weight to padding.
    assert torch.allclose(attention_weights[0, :, :2].sum(dim=-1), torch.ones(2))
    assert torch.allclose(attention_weights[1, 0, 0], torch.tensor(1.0))
    assert torch.all(attention_weights[0, :, 2] == 0)
    assert torch.all(attention_weights[1, :, 1:] == 0)
    assert torch.isfinite(phenotype_vectors).all()

    # Fully empty histories have zero attention and zero phenotype vectors,
    # rather than NaNs from softmax over a row containing only padded visits.
    no_valid_visits = torch.zeros_like(valid_visits)
    empty_phenotype_graphs = torch.sparse_coo_tensor(
        torch.empty((4, 0), dtype=torch.long),
        torch.empty((0,), dtype=torch.float32),
        size=(2, 2, 4, 3),
    ).coalesce()
    empty_vectors, empty_attention, _ = model.embed_phenotypes_over_time(
        empty_phenotype_graphs,
        node_states,
        valid_visits=no_valid_visits,
    )
    assert torch.equal(empty_vectors, torch.zeros_like(empty_vectors))
    assert torch.equal(empty_attention, torch.zeros_like(empty_attention))

    # The GRU/attention representation remains differentiable with respect to M.
    phenotype_vectors.sum().backward()
    assert node_states.grad is not None
    assert torch.isfinite(node_states.grad).all()

    print("Temporal phenotype embedding checks passed.")
    print(
        "Phenotype vector shape [patients, phenotypes, hidden]:",
        tuple(phenotype_vectors.shape),
    )
    print(
        "Temporal attention shape [patients, phenotypes, visits]:",
        tuple(attention_weights.shape),
    )


def test_phenotype_attention_and_softmax_sigmoid_prediction_switch() -> None:
    # Three Eq. 12 phenotype vectors for each of two patients.
    phenotype_vectors = torch.tensor(
        [
            [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]],
            [[-1.0, 0.5], [0.5, -1.0], [0.2, 0.3]],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    model = make_phenotype_prediction_model("softmax")
    model.eval()

    # Equation 13–15: self-attention makes context-aware phenotypes, alpha
    # weights the phenotypes, and each U_k gets its own diagnosis prediction.
    softmax_prediction, alpha, per_phenotype_softmax = model.predict_from_phenotypes(
        phenotype_vectors
    )
    assert softmax_prediction.shape == (2, 3), softmax_prediction.shape
    assert alpha.shape == (2, 3), alpha.shape
    assert per_phenotype_softmax.shape == (2, 3, 3), per_phenotype_softmax.shape

    # Alpha is a distribution across phenotypes. Each phenotype's softmax is a
    # distribution across diagnosis labels. Equation 15 mixes those predictions.
    assert torch.all(alpha >= 0)
    assert torch.allclose(alpha.sum(dim=1), torch.ones(2), atol=1e-6)
    assert torch.allclose(
        per_phenotype_softmax.sum(dim=-1), torch.ones((2, 3)), atol=1e-6
    )
    expected_softmax_prediction = (alpha.unsqueeze(-1) * per_phenotype_softmax).sum(
        dim=1
    )
    assert torch.allclose(softmax_prediction, expected_softmax_prediction)
    assert torch.allclose(softmax_prediction.sum(dim=-1), torch.ones(2), atol=1e-6)

    # Ablation switch: use independent sigmoid probabilities for each label,
    # while preserving the same attention-derived phenotype importance weights.
    model.prediction_activation = "sigmoid"
    sigmoid_prediction, sigmoid_alpha, per_phenotype_sigmoid = (
        model.predict_from_phenotypes(phenotype_vectors)
    )
    assert torch.allclose(sigmoid_alpha, alpha)
    assert torch.all((per_phenotype_sigmoid >= 0) & (per_phenotype_sigmoid <= 1))
    assert torch.all((sigmoid_prediction >= 0) & (sigmoid_prediction <= 1))
    expected_sigmoid_prediction = (
        sigmoid_alpha.unsqueeze(-1) * per_phenotype_sigmoid
    ).sum(dim=1)
    assert torch.allclose(sigmoid_prediction, expected_sigmoid_prediction)
    # Unlike softmax, sigmoid does not require the diagnosis probabilities to sum to 1.
    assert not torch.allclose(sigmoid_prediction.sum(dim=-1), torch.ones(2))
    assert not torch.allclose(sigmoid_prediction, softmax_prediction)

    # Confirm the prediction path is differentiable through phenotype vectors.
    sigmoid_prediction[:, 0].sum().backward()
    assert phenotype_vectors.grad is not None
    assert torch.isfinite(phenotype_vectors.grad).all()

    print("Phenotype attention and prediction-ablation checks passed.")
    print("Phenotype importance weights shape:", tuple(alpha.shape))
    print("Final prediction shape:", tuple(softmax_prediction.shape))


def test_paper_loss_terms_and_weighted_total() -> None:
    # Two patients, three input diagnosis codes, and two history visits.
    # Visit masks mark the second patient's second column as padding.
    model = make_loss_model()
    prediction_probs = torch.tensor([[0.8, 0.2], [0.25, 0.75]], requires_grad=True)
    labels = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    original_H = torch.tensor(
        [
            [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
            [[0.0, 1.0], [0.0, 0.0], [1.0, 0.0]],
        ]
    )
    valid_visits = torch.tensor([[True, True], [True, False]])
    reconstruction_logits = torch.zeros_like(original_H, requires_grad=True)

    # Gram matrices are [patient, visit, phenotype, phenotype]. Patient 0's
    # first visit has orthogonal masks; the overlap in its second visit incurs
    # a Frobenius norm penalty of sqrt(0.5). Patient 1's real visit incurs
    # sqrt(2), the Frobenius norm of the identity.
    mask_gram = torch.tensor(
        [
            [[[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.5], [0.5, 1.0]]],
            [[[0.0, 0.0], [0.0, 0.0]], [[9.0, 9.0], [9.0, 9.0]]],
        ],
        requires_grad=True,
    )
    phenotype_weights = torch.tensor([[0.5, 0.5], [0.8, 0.2]], requires_grad=True)

    losses = model.compute_paper_losses(
        prediction_probs,
        labels,
        reconstruction_logits,
        original_H,
        valid_visits,
        mask_gram,
        phenotype_weights,
    )

    # Prediction term: ordinary elementwise BCE, matching the paper's formula.
    expected_pred = torch.nn.functional.binary_cross_entropy(prediction_probs, labels)
    assert torch.allclose(losses["loss_pred"], expected_pred)
    # Zero reconstruction logits predict 0.5 everywhere, so BCE is ln(2).
    # Fidelity ignores the padded visit but averages each patient's valid cells.
    assert torch.allclose(losses["loss_fidelity"], torch.log(torch.tensor(2.0)))
    # Patient 0 averages (0 + sqrt(0.5)) over two visits; patient 1 has sqrt(2).
    expected_distinct = torch.tensor(((0.5**0.5) / 2 + 2.0**0.5) / 2)
    assert torch.allclose(losses["loss_distinct"], expected_distinct)

    alpha_mean = phenotype_weights.mean(dim=1, keepdim=True)
    alpha_spread = torch.linalg.vector_norm(phenotype_weights - alpha_mean, dim=1) / (
        2.0**0.5
    )
    alpha_norm = torch.linalg.vector_norm(phenotype_weights, dim=1)
    expected_alpha = -(alpha_spread - alpha_norm).mean()
    assert torch.allclose(losses["loss_alpha"], expected_alpha)
    expected_total = (
        losses["loss_pred"]
        + 2.0 * losses["loss_fidelity"]
        + 3.0 * losses["loss_distinct"]
        + 0.5 * losses["loss_alpha"]
    )
    assert torch.allclose(losses["loss"], expected_total)

    # The complete weighted objective propagates gradients through prediction,
    # reconstruction, mask Gram matrices, and phenotype importance weights.
    losses["loss"].backward()
    for tensor in (
        prediction_probs,
        reconstruction_logits,
        mask_gram,
        phenotype_weights,
    ):
        assert tensor.grad is not None
        assert torch.isfinite(tensor.grad).all()
    print("SHy paper-loss component and total-loss checks passed.")


def test_hypergraph_decoder_reconstructs_original_shape_and_backpropagates() -> None:
    model = make_loss_model()
    phenotype_vectors = torch.randn(2, 2, 2, requires_grad=True)
    # [patients, codes, visits], including one padded visit for patient 1.
    original_H = torch.tensor(
        [
            [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]],
            [[0.0, 1.0], [0.0, 0.0], [1.0, 0.0]],
        ]
    )
    reconstruction_logits = model.reconstruct_hypergraph(phenotype_vectors, original_H)
    assert reconstruction_logits.shape == original_H.shape
    assert torch.isfinite(reconstruction_logits).all()
    torch.nn.functional.binary_cross_entropy_with_logits(
        reconstruction_logits, original_H
    ).backward()
    assert phenotype_vectors.grad is not None
    assert torch.isfinite(phenotype_vectors.grad).all()
    print("SHy hypergraph decoder checks passed.")


# ---------------------------------------------------------------------------
# Full-model tests: constructor, ICD-9 hierarchy mapping and forward().
#
# The tests above call single methods on a hand-built model. The tests below
# build the real model from a three-patient synthetic dataset. A small fake
# ICD-9 table replaces PyHealth's InnerMap.load("ICD9CM"), so nothing is
# downloaded and every test runs in milliseconds.
# ---------------------------------------------------------------------------


class FakeICD9:
    """Minimal stand-in for PyHealth's ICD9CM InnerMap.

    It knows six real ICD-9 codes. Ancestors are listed nearest-first, as
    InnerMap.get_ancestors returns them.
    """

    ANCESTORS: ClassVar[dict[str, list[str]]] = {
        "428.0": ["428", "420-429.99", "390-459.99", "001-999.99"],
        "427.31": ["427.3", "427", "420-429.99", "390-459.99", "001-999.99"],
        "401.9": ["401", "401-405.99", "390-459.99", "001-999.99"],
        "250.00": ["250.0", "250", "249-259.99", "240-279.99", "001-999.99"],
        "E880.9": ["E880", "E880-E888.99", "E000-E999.99"],
        "V45.81": ["V45.8", "V45", "V01-V91.99"],
    }

    @staticmethod
    def standardize(code: str) -> str:
        """Insert the ICD-9 dot: "4280" -> "428.0", "E8809" -> "E880.9"."""
        code = str(code).replace(".", "")
        width = 4 if code.startswith("E") else 3
        return code if len(code) <= width else f"{code[:width]}.{code[width:]}"

    def __contains__(self, code: str) -> bool:
        return code in self.ANCESTORS

    def get_ancestors(self, code: str) -> list[str]:
        return list(self.ANCESTORS[code])


SAMPLES = [
    {
        "patient_id": "p0",
        "conditions": [["4280", "25000"], ["4019", "4280", "42731"]],
        "next_conditions": ["4280", "42731"],
    },
    {
        "patient_id": "p1",
        "conditions": [["E8809"], ["25000"], ["4019", "V4581"]],
        "next_conditions": ["4019"],
    },
    {
        "patient_id": "p2",
        "conditions": [["42731", "4019"]],
        "next_conditions": ["25000", "4280"],
    },
]

# Small layer sizes keep the full model fast.
SMALL = {
    "embedding_dim": 8,
    "num_similarity_heads": 2,
    "num_phenotypes": 3,
    "phenotype_attention_dim": 8,
    "num_phenotype_attention_heads": 2,
}


def make_dataset(samples: list[dict] | None = None):
    """Build a tiny next-visit diagnosis dataset in memory."""
    return create_sample_dataset(
        samples=SAMPLES if samples is None else samples,
        input_schema={"conditions": "nested_sequence"},
        output_schema={"next_conditions": "multilabel"},
        dataset_name="shy_repro_test",
    )


def make_full_model(dataset=None, **overrides) -> SHyRepro:
    """Run the real SHyRepro constructor with the fake ICD-9 table."""
    dataset = make_dataset() if dataset is None else dataset
    with patch("pyhealth.models.shy_repro.InnerMap.load", return_value=FakeICD9()):
        return SHyRepro(dataset=dataset, **{**SMALL, **overrides})


def first_batch(dataset) -> dict:
    """Return all three patients as one batch."""
    return next(iter(get_dataloader(dataset, batch_size=3, shuffle=False)))


def assert_raises(error_type, function, *args, **kwargs) -> None:
    """Check that a call fails with the expected error type."""
    try:
        function(*args, **kwargs)
    except error_type:
        return
    raise AssertionError(f"Expected {error_type.__name__}")


def test_icd9_level_mapping_shares_parents_and_zeroes_unknown_codes() -> None:
    tokens = ["<pad>", "<unk>", "4280", "42731", "4019", "25000", "E8809", "V4581"]
    tokens.append("XYZ")  # not an ICD-9 code
    ids, level_sizes, unmapped = SHyRepro._make_level_node_ids(tokens, FakeICD9(), 4)
    row = {token: ids[i].tolist() for i, token in enumerate(tokens)}

    # One row per token, four levels: chapter, section, category, full code.
    assert ids.shape == (len(tokens), 4)
    # Padding, unknown and unmapped tokens share the reserved all-zero path.
    assert row["<pad>"] == row["<unk>"] == row["XYZ"] == [0, 0, 0, 0]
    assert unmapped == ["XYZ"]
    # Every real code gets positive IDs at all four levels.
    for token in tokens[2:8]:
        assert all(node_id > 0 for node_id in row[token])

    # 428.0 and 427.31 share chapter 390-459 and section 420-429, not category.
    assert row["4280"][:2] == row["42731"][:2]
    assert row["4280"][2] != row["42731"][2]
    # 401.9 shares only the chapter with them.
    assert row["4019"][0] == row["4280"][0]
    assert row["4019"][1] != row["4280"][1]
    # 250.00 is in a different chapter.
    assert row["25000"][0] != row["4280"][0]
    # A V code has one range only, so it gets a placeholder section of its own.
    assert row["V4581"][0] != row["E8809"][0]
    assert row["V4581"][1] != row["E8809"][1]

    # Sizes count the reserved slot 0: 4 chapters, 5 sections, 6 categories
    # and 6 full codes.
    assert level_sizes == [5, 6, 7, 7]
    # The full-code level gives each code its own ID.
    assert len({row[token][3] for token in tokens[2:8]}) == 6

    assert_raises(ValueError, SHyRepro._make_level_node_ids, tokens, FakeICD9(), 3)
    print("SHy ICD-9 hierarchy mapping checks passed.")


def test_constructor_aligns_embeddings_with_dataset_vocabulary() -> None:
    dataset = make_dataset()
    model = make_full_model(dataset)
    processor = dataset.input_processors["conditions"]

    # One hypergraph node per input token, in the processor's ID order.
    assert model.num_nodes == processor.vocab_size()
    for token, token_id in processor.code_vocab.items():
        assert model.id_to_code[int(token_id)] == str(token)
    assert model.code_level_node_ids.shape == (model.num_nodes, 4)
    # Special tokens use the reserved zero path.
    assert model.code_level_node_ids[model.pad_idx].tolist() == [0, 0, 0, 0]

    # Four hierarchy tables of embedding_dim / 4 each; M is [codes, embedding_dim].
    assert len(model.hierarchy_embeddings) == 4
    assert all(table.embedding_dim == 2 for table in model.hierarchy_embeddings)
    assert model._initial_code_embeddings().shape == (model.num_nodes, 8)
    # hidden_dim falls back to embedding_dim.
    assert model.hidden_dim == 8
    assert len(model.phenotype_extractors) == 3
    assert model.diagnosis_classifier.out_features == 4  # four distinct label codes

    # embedding_init_std sets the spread of the starting weights.
    torch.manual_seed(0)
    small_init = make_full_model(dataset, embedding_dim=64, embedding_init_std=0.02)
    weights = torch.cat([t.weight.flatten() for t in small_init.hierarchy_embeddings])
    assert weights.abs().max() < 0.2
    print("SHy constructor checks passed.")


def test_constructor_warns_about_codes_missing_from_icd9() -> None:
    samples = [dict(SAMPLES[0], conditions=[["4280", "NOTACODE"]]), SAMPLES[1]]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = make_full_model(make_dataset(samples))
    assert any("1 input tokens were not found" in str(w.message) for w in caught)
    unknown_id = model.id_to_code.index("NOTACODE")
    assert model.code_level_node_ids[unknown_id].tolist() == [0, 0, 0, 0]
    print("SHy unmapped-code warning check passed.")


def test_constructor_rejects_invalid_arguments() -> None:
    dataset = make_dataset()
    bad_settings = [
        {"num_hierarchy_levels": 3},
        {"embedding_dim": 10},  # not divisible by 4 levels
        {"num_message_passing_layers": 0},
        {"augmentation_ratio": -0.1},
        {"embedding_init_std": 0.0},
        {"num_similarity_heads": 0},
        {"num_phenotypes": 0},
        {"phenotype_temperature": 0.0},
        {"phenotype_code_chunk_size": 0},
        {"phenotype_attention_dim": 0},
        {"num_phenotype_attention_heads": 0},
        {"phenotype_attention_dim": 9},  # not divisible by 2 heads
        {"prediction_activation": "relu"},
        {"fidelity_loss_weight": -1.0},
    ]
    for setting in bad_settings:
        assert_raises(ValueError, make_full_model, dataset, **setting)

    # Exactly one input feature is supported.
    two_inputs = create_sample_dataset(
        samples=[dict(s, procedures=s["conditions"]) for s in SAMPLES],
        input_schema={
            "conditions": "nested_sequence",
            "procedures": "nested_sequence",
        },
        output_schema={"next_conditions": "multilabel"},
        dataset_name="shy_repro_two_inputs",
    )
    assert_raises(ValueError, make_full_model, two_inputs)
    print("SHy constructor argument checks passed.")


def test_forward_returns_probabilities_and_four_losses_that_backpropagate() -> None:
    torch.manual_seed(0)
    dataset = make_dataset()
    model = make_full_model(dataset)
    output = model(**first_batch(dataset))

    # 3 patients, 4 possible next-visit codes.
    assert output["y_prob"].shape == (3, 4)
    assert output["logit"].shape == (3, 4)
    assert output["y_true"].shape == (3, 4)
    assert ((output["y_prob"] >= 0) & (output["y_prob"] <= 1)).all()
    # Softmax mixture: each patient's probabilities sum to 1.
    assert torch.allclose(output["y_prob"].sum(dim=1), torch.ones(3), atol=1e-4)

    # The total is the weighted sum of the paper's four terms.
    for name in ("loss", "loss_pred", "loss_fidelity", "loss_distinct", "loss_alpha"):
        assert output[name].dim() == 0 and torch.isfinite(output[name])
    expected_total = (
        output["loss_pred"]
        + model.fidelity_loss_weight * output["loss_fidelity"]
        + model.distinct_loss_weight * output["loss_distinct"]
        + model.alpha_loss_weight * output["loss_alpha"]
    )
    assert torch.allclose(output["loss"], expected_total, atol=1e-6)

    # Gradients reach the first layer (code embeddings) and the classifier.
    output["loss"].backward()
    for parameter in (
        model.hierarchy_embeddings[3].weight,
        model.message_layers[0].weight,
        model.diagnosis_classifier.weight,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    print("SHy forward and backward checks passed.")


def test_forward_without_labels_and_with_phenotype_outputs() -> None:
    torch.manual_seed(0)
    dataset = make_dataset()
    model = make_full_model(dataset).eval()
    batch = first_batch(dataset)
    num_patients, num_visits, num_phenotypes = 3, 3, 3

    # Inference without labels: predictions only, no loss.
    inputs_only = {k: v for k, v in batch.items() if k != "next_conditions"}
    with torch.no_grad():
        output = model(**inputs_only)
    assert output["y_prob"].shape == (num_patients, 4)
    assert "loss" not in output and "y_true" not in output

    # return_phenotypes exposes the explanation; embed returns phenotype vectors.
    with torch.no_grad():
        output = model(**batch, return_phenotypes=True, embed=True)
    assert output["phenotype_vectors"].shape == (num_patients, num_phenotypes, 8)
    assert output["embed"].shape == (num_patients, num_phenotypes, 8)
    weights = output["phenotype_importance_weights"]
    assert weights.shape[:2] == (num_patients, num_phenotypes)
    assert torch.allclose(
        weights.reshape(num_patients, -1).sum(dim=1), torch.ones(3), atol=1e-5
    )
    assert output["phenotype_prediction_probs"].shape == (
        num_patients,
        num_phenotypes,
        4,
    )
    assert output["reconstruction_probs"].shape == (
        num_patients,
        model.num_nodes,
        num_visits,
    )
    assert output["phenotype_hypergraphs"].is_sparse
    print("SHy inference and phenotype-output checks passed.")


def test_ablation_switches_run_through_forward() -> None:
    dataset = make_dataset()
    batch = first_batch(dataset)

    # Thresholded masks at test time give the same answer on every pass.
    # (Augmentation is off here so that the masks are the only random step.)
    torch.manual_seed(0)
    fixed = make_full_model(
        dataset, sample_phenotypes_at_eval=False, augmentation_ratio=0.0
    ).eval()
    with torch.no_grad():
        first = fixed(**batch)["y_prob"]
        second = fixed(**batch)["y_prob"]
    assert torch.equal(first, second)

    # Sigmoid output: probabilities stay in [0, 1] but need not sum to 1.
    torch.manual_seed(0)
    sigmoid = make_full_model(dataset, prediction_activation="sigmoid")
    output = sigmoid(**batch)
    assert ((output["y_prob"] >= 0) & (output["y_prob"] <= 1)).all()
    assert torch.isfinite(output["loss"])
    output["loss"].backward()

    # Alpha regularizer off: the total no longer includes that term.
    torch.manual_seed(0)
    no_alpha = make_full_model(dataset, alpha_loss_weight=0.0)
    output = no_alpha(**batch)
    expected_total = (
        output["loss_pred"]
        + no_alpha.fidelity_loss_weight * output["loss_fidelity"]
        + no_alpha.distinct_loss_weight * output["loss_distinct"]
    )
    assert torch.allclose(output["loss"], expected_total, atol=1e-6)
    print("SHy ablation-switch checks passed.")


if __name__ == "__main__":
    test_patient_blocks_are_separate()
    test_message_passing_updates_codes_without_cross_patient_mixing()
    test_missing_diagnosis_augmentation_adds_only_valid_patient_local_edges()
    test_sparse_phenotype_scoring_matches_full_grid_reference()
    test_phenotype_extraction_masks_only_augmented_patient_edges()
    test_phenotype_visit_embeddings_and_temporal_attention()
    test_phenotype_attention_and_softmax_sigmoid_prediction_switch()
    test_paper_loss_terms_and_weighted_total()
    test_hypergraph_decoder_reconstructs_original_shape_and_backpropagates()
    test_icd9_level_mapping_shares_parents_and_zeroes_unknown_codes()
    test_constructor_aligns_embeddings_with_dataset_vocabulary()
    test_constructor_warns_about_codes_missing_from_icd9()
    test_constructor_rejects_invalid_arguments()
    test_forward_returns_probabilities_and_four_losses_that_backpropagate()
    test_forward_without_labels_and_with_phenotype_outputs()
    test_ablation_switches_run_through_forward()
