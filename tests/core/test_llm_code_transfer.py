"""Unit tests for LLMCodeTransfer and its embedding/positional components."""

import numpy as np
import pytest
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import (
    LLMCodeEmbedding,
    LLMCodeTransfer,
    PositionalEncoding1D,
    PositionalEncoding2D,
    build_llm_code_embeddings,
    load_llm_code_embeddings,
)
from pyhealth.trainer import Trainer


def _make_seq_dataset(samples, task_type="binary", extra_input=None):
    input_schema = {"codes": "sequence"}
    if extra_input:
        input_schema.update(extra_input)
    return create_sample_dataset(
        samples=samples,
        input_schema=input_schema,
        output_schema={"label": task_type},
    )


class TestLoadAndBuildEmbeddings:
    """Tests for load_llm_code_embeddings and build_llm_code_embeddings."""

    def test_load_from_dict_and_normalize(self):
        raw = {
            " 401.9 ": [3.0, 4.0],
            "250.00": np.array([0.0, 5.0], dtype=np.float32),
            "414.01": torch.tensor([1.0, 1.0]),
            "   ": [1.0, 1.0],
        }
        loaded = load_llm_code_embeddings(raw, normalize=True)
        assert set(loaded.keys()) == {"401.9", "250.00", "414.01"}
        for vec in loaded.values():
            assert vec.dtype == torch.float32
            assert torch.isclose(vec.norm(), torch.tensor(1.0), atol=1e-5)

    def test_load_csv_tsv_pt_npz(self, tmp_path):
        csv_path = tmp_path / "embs.csv"
        csv_path.write_text(
            "# comment line\n"
            "concept,embdim_0,embdim_1,embdim_2\n"
            "401.9,1.0,2.0,3.0\n"
            "\n"
            "250.00,4.0,5.0,6.0\n",
            encoding="utf-8",
        )
        csv_loaded = load_llm_code_embeddings(csv_path, embedding_dim=3)
        assert torch.allclose(csv_loaded["401.9"], torch.tensor([1.0, 2.0, 3.0]))

        tsv_path = tmp_path / "embs.tsv"
        tsv_path.write_text("I10\t0.5\t1.5\nE11\t2.5\t3.5\n", encoding="utf-8")
        tsv_loaded = load_llm_code_embeddings(tsv_path)
        assert torch.allclose(tsv_loaded["I10"], torch.tensor([0.5, 1.5]))

        pt_path = tmp_path / "embs.pt"
        torch.save({"A": torch.tensor([1.0, 0.0])}, pt_path)
        pt_loaded = load_llm_code_embeddings(pt_path)
        assert torch.allclose(pt_loaded["A"], torch.tensor([1.0, 0.0]))

        npz_structured = tmp_path / "structured.npz"
        np.savez(
            npz_structured,
            codes=np.array(["C1", "C2"]),
            embeddings=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        )
        npz_loaded = load_llm_code_embeddings(npz_structured)
        assert torch.allclose(npz_loaded["C2"], torch.tensor([3.0, 4.0]))

        npz_keyed = tmp_path / "keyed.npz"
        np.savez(npz_keyed, X1=np.array([7.0, 8.0], dtype=np.float32))
        assert torch.allclose(
            load_llm_code_embeddings(npz_keyed)["X1"], torch.tensor([7.0, 8.0])
        )

    def test_load_errors(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_llm_code_embeddings(tmp_path / "missing.csv")

        bad_ext = tmp_path / "embs.txt"
        bad_ext.write_text("a 1 2", encoding="utf-8")
        with pytest.raises(ValueError, match="Unsupported embedding file extension"):
            load_llm_code_embeddings(bad_ext)

        bad_pt = tmp_path / "bad.pt"
        torch.save([1.0, 2.0], bad_pt)
        with pytest.raises(ValueError, match="Expected a mapping"):
            load_llm_code_embeddings(bad_pt)

        bad_npz = tmp_path / "bad_mismatch.npz"
        np.savez(bad_npz, codes=np.array(["a"]), embeddings=np.zeros((2, 2)))
        with pytest.raises(ValueError, match="Mismatch"):
            load_llm_code_embeddings(bad_npz)

        with pytest.raises(ValueError, match="must be 1D"):
            load_llm_code_embeddings({"a": [[1.0, 2.0]]})

        with pytest.raises(ValueError, match="dimension"):
            load_llm_code_embeddings({"a": [1.0, 2.0], "b": [1.0, 2.0, 3.0]})

        with pytest.raises(TypeError):
            load_llm_code_embeddings(12345)  # type: ignore[arg-type]

    def test_build_llm_code_embeddings(self):
        seen_batches = []

        def encoder(texts):
            seen_batches.append(texts)
            return np.stack([np.full(4, float(len(t)), dtype=np.float32) for t in texts])

        embs = build_llm_code_embeddings(
            ["I10", "E11", "I10", None, " ", "J18"],
            encoder_fn=encoder,
            code_descriptions={"I10": "Essential hypertension"},
            normalize=True,
            batch_size=2,
        )
        assert seen_batches == [["Essential hypertension", "E11"], ["J18"]]
        assert set(embs.keys()) == {"I10", "E11", "J18"}
        assert embs["I10"].shape == (4,)

        assert build_llm_code_embeddings([], encoder_fn=encoder) == {}

        with pytest.raises(ValueError, match="batch_size"):
            build_llm_code_embeddings(["I10"], encoder_fn=encoder, batch_size=0)

        with pytest.raises(ValueError, match="encoder_fn must return shape"):
            build_llm_code_embeddings(
                ["I10"], encoder_fn=lambda texts: np.zeros((2, 4))
            )


class TestPositionalEncodings:
    """Tests for PositionalEncoding1D and PositionalEncoding2D."""

    def test_1d_and_2d_forward_and_clamping(self):
        enc1 = PositionalEncoding1D(
            min_val=0.0,
            max_val=100.0,
            bins=51,
            emb_dim=16,
            add_learnable_constant=True,
            normalized=True,
        )
        out1 = enc1(torch.tensor([-50.0, 0.0, 50.0, 100.0, 200.0]))
        assert out1.shape == (5, 16)
        assert not torch.isnan(out1).any()
        assert torch.allclose(out1[0], out1[1])
        assert torch.allclose(out1[3], out1[4])

        enc2 = PositionalEncoding2D(
            min_val_1=0.0,
            max_val_1=100.0,
            bins_1=11,
            min_val_2=-5.0,
            max_val_2=5.0,
            bins_2=11,
            emb_dim=16,
            add_learnable_constant=True,
            normalized=True,
        )
        out2 = enc2(
            torch.tensor([[-10.0, 50.0], [150.0, 20.0]]),
            torch.tensor([[-99.0, 0.0], [99.0, 1.0]]),
        )
        assert out2.shape == (2, 2, 16)
        assert not torch.isnan(out2).any()

    def test_invalid_positional_configs(self):
        with pytest.raises(ValueError):
            PositionalEncoding1D(min_val=5.0, max_val=5.0, emb_dim=8)
        with pytest.raises(ValueError):
            PositionalEncoding1D(emb_dim=7)
        with pytest.raises(ValueError):
            PositionalEncoding1D(bins=0, emb_dim=8)
        with pytest.raises(ValueError):
            PositionalEncoding2D(min_val_1=5.0, max_val_1=1.0, emb_dim=8)
        with pytest.raises(ValueError):
            PositionalEncoding2D(min_val_2=5.0, max_val_2=1.0, emb_dim=8)
        with pytest.raises(ValueError):
            PositionalEncoding2D(emb_dim=6)
        with pytest.raises(ValueError):
            PositionalEncoding2D(bins_1=0, emb_dim=8)


class TestLLMCodeEmbedding:
    """Tests for LLMCodeEmbedding."""

    def test_freeze_coverage_and_unknown_strategies(self):
        vocab = {"<pad>": 0, "<unk>": 1, "401.9": 2, "250.00": 3, "MISSING": 4}
        vecs = {"401.9": torch.tensor([1.0, 0.0]), "250.00": torch.tensor([3.0, 0.0])}

        emb_zero = LLMCodeEmbedding(vocab, vecs, freeze=True, unknown_strategy="zero")
        assert emb_zero.coverage_ratio == pytest.approx(2 / 3)
        assert set(emb_zero.matched_codes) == {"401.9", "250.00"}
        assert emb_zero.unmatched_codes == ["MISSING"]
        assert not emb_zero.embedding.weight.requires_grad
        assert torch.allclose(emb_zero.embedding.weight[0], torch.zeros(2))
        assert torch.allclose(emb_zero.embedding.weight[4], torch.zeros(2))

        emb_mean = LLMCodeEmbedding(
            vocab, vecs, freeze=False, normalize=True, unknown_strategy="mean"
        )
        assert emb_mean.embedding.weight.requires_grad
        assert torch.allclose(emb_mean.embedding.weight[0], torch.zeros(2))
        assert torch.isclose(emb_mean.embedding.weight[4].norm(), torch.tensor(1.0), atol=1e-5)

        emb_zero.update_embeddings(
            {"<pad>": 0, "<unk>": 1, "I10": 2}, {"I10": [2.0, -1.0]}
        )
        assert emb_zero.coverage_ratio == 1.0
        assert torch.allclose(emb_zero(torch.tensor([2])), torch.tensor([[2.0, -1.0]]))

    def test_invalid_embedding_args(self):
        with pytest.raises(ValueError, match="unknown_strategy"):
            LLMCodeEmbedding({"a": 0}, {"a": [1.0, 2.0]}, unknown_strategy="bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="empty"):
            LLMCodeEmbedding({"a": 0}, {})


class TestLLMCodeTransfer:
    """Tests for LLMCodeTransfer model variants, Trainer, and zero-shot transfer."""

    def _vecs(self):
        return {
            "401.9": torch.tensor([1.0, 0.0, 1.0, 0.0]),
            "250.00": torch.tensor([0.9, 0.1, 0.8, 0.2]),
            "414.01": torch.tensor([-1.0, 0.0, -1.0, 0.0]),
            "486": torch.tensor([-0.8, -0.2, -0.9, -0.1]),
        }

    def test_sequence_nested_multihot_and_multifield(self):
        # Sequence
        seq_ds = _make_seq_dataset(
            [
                {"patient_id": "p0", "codes": ["401.9", "250.00"], "label": 1},
                {"patient_id": "p1", "codes": ["414.01"], "label": 0},
            ]
        )
        model = LLMCodeTransfer(
            seq_ds,
            self._vecs(),
            embed_dim=16,
            depth=2,
            num_heads=4,
            layer_scale_type="per_channel",
        )
        batch = next(iter(get_dataloader(seq_ds, batch_size=2)))
        out = model(**batch, return_embed=True)
        assert out["logit"].shape == (2, 1)
        assert out["embed"].shape == (2, 16)
        assert torch.isfinite(out["loss"])

        # Nested sequence + global_pool + scalar LayerScale + manual attention
        nested_ds = create_sample_dataset(
            samples=[
                {"patient_id": "p0", "codes": [["401.9"], ["250.00"]], "label": 1},
                {"patient_id": "p1", "codes": [[]], "label": 0},
            ],
            input_schema={"codes": "nested_sequence"},
            output_schema={"label": "binary"},
        )
        nested_model = LLMCodeTransfer(
            nested_ds,
            self._vecs(),
            embed_dim=16,
            depth=2,
            num_heads=4,
            drop_path_type="uniform",
            layer_scale_type="scalar",
            classifier_feature="global_pool",
            use_opt_attention=False,
        )
        nested_batch = next(iter(get_dataloader(nested_ds, batch_size=2)))
        nested_out = nested_model(**nested_batch)
        assert nested_out["logit"].shape == (2, 1)
        assert torch.isfinite(nested_out["loss"])

        # MultiHot + multi-field per-field embeddings
        multi_ds = create_sample_dataset(
            samples=[
                {
                    "patient_id": "p0",
                    "diag": ["401.9"],
                    "drug": ["250.00"],
                    "label": 1,
                },
                {
                    "patient_id": "p1",
                    "diag": ["414.01"],
                    "drug": [],
                    "label": 0,
                },
            ],
            input_schema={"diag": "multi_hot", "drug": "multi_hot"},
            output_schema={"label": "binary"},
        )
        multi_model = LLMCodeTransfer(
            multi_ds,
            {"diag": self._vecs(), "drug": self._vecs()},
            embed_dim=16,
            depth=1,
            num_heads=4,
        )
        multi_batch = next(iter(get_dataloader(multi_ds, batch_size=2)))
        multi_out = multi_model(**multi_batch)
        assert multi_out["logit"].shape == (2, 1)
        assert torch.isfinite(multi_out["loss"])

    @pytest.mark.parametrize(
        "output_type,labels,expected_dim",
        [
            ("multiclass", [0, 1, 2, 1], 3),
            ("multilabel", [["a"], ["b"], ["a", "b"], ["c"]], 3),
            ("regression", [1.5, 2.0, 3.5, 0.5], 1),
        ],
    )
    def test_label_modes(self, output_type, labels, expected_dim):
        ds = _make_seq_dataset(
            [
                {"patient_id": f"p{i}", "codes": ["401.9", "250.00"], "label": lbl}
                for i, lbl in enumerate(labels)
            ],
            task_type=output_type,
        )
        model = LLMCodeTransfer(ds, self._vecs(), embed_dim=16, depth=1, num_heads=4)
        batch = next(iter(get_dataloader(ds, batch_size=4)))
        out = model(**batch)
        assert out["logit"].shape == (4, expected_dim)
        assert torch.isfinite(out["loss"])

    def test_age_and_value_positional_encodings(self):
        ds = create_sample_dataset(
            samples=[
                {
                    "patient_id": "p0",
                    "codes": ["401.9", "250.00", "414.01"],
                    "ages": [55.0, 55.0, -9.0],
                    "vals": [1.2, -9.0, 2.5],
                    "label": 1,
                },
                {
                    "patient_id": "p1",
                    "codes": ["486", "401.9"],
                    "ages": [70.0, 70.0],
                    "vals": [float("nan"), 0.5],
                    "label": 0,
                },
            ],
            input_schema={
                "codes": "sequence",
                "ages": "tensor",
                "vals": "tensor",
            },
            output_schema={"label": "binary"},
        )
        # Ensure padded sequence batches align cleanly with continuous tensors
        model = LLMCodeTransfer(
            ds,
            self._vecs(),
            embed_dim=16,
            depth=2,
            num_heads=4,
            age_key="ages",
            value_key="vals",
            min_age=0.0,
            max_age=100.0,
            age_bins=21,
            min_val=-5.0,
            max_val=5.0,
            val_bins=21,
            positional_constant=True,
            positional_embeddings_normalized=True,
            learnable_positional_factor=True,
        )
        # Test forward with scalar, matching 2D, and age-only / val-only variants
        out = model(
            codes=torch.tensor([[2, 3, 4], [5, 2, 0]]),
            ages=torch.tensor([[55.0, 55.0, -9.0], [70.0, 70.0, 70.0]]),
            vals=torch.tensor([[1.2, -9.0, 2.5], [float("nan"), 0.5, -9.0]]),
            label=torch.tensor([[1.0], [0.0]]),
        )
        assert out["logit"].shape == (2, 1)
        assert torch.isfinite(out["loss"])

        # Partial auxiliary inputs on a dual-key model should not raise
        out_partial_age = model(
            codes=torch.tensor([[2, 3, 4], [5, 2, 0]]),
            ages=torch.tensor([55.0, 70.0]),
        )
        assert out_partial_age["logit"].shape == (2, 1)

        out_partial_val = model(
            codes=torch.tensor([[2, 3, 4], [5, 2, 0]]),
            vals=torch.tensor([[1.2, -9.0, 2.5], [float("nan"), 0.5, -9.0]]),
        )
        assert out_partial_val["logit"].shape == (2, 1)

        # Age-only and val-only models
        ds_age = _make_seq_dataset(
            [
                {"patient_id": "p0", "codes": ["401.9", "250.00"], "ages": [45.0], "label": 1},
                {"patient_id": "p1", "codes": ["486"], "ages": [65.0], "label": 0},
            ],
            extra_input={"ages": "tensor"},
        )
        age_only_model = LLMCodeTransfer(
            ds_age, self._vecs(), embed_dim=16, depth=1, num_heads=4, age_key="ages"
        )
        assert age_only_model.val_only_embeddings is None
        out_age = age_only_model(
            codes=torch.tensor([[2, 3], [4, 0]]),
            ages=torch.tensor([45.0, 65.0]),
        )
        assert out_age["logit"].shape == (2, 1)

        ds_val = _make_seq_dataset(
            [
                {"patient_id": "p0", "codes": ["401.9", "250.00"], "vals": [1.0, 2.0], "label": 1},
                {"patient_id": "p1", "codes": ["486", "401.9"], "vals": [-1.0, -9.0], "label": 0},
            ],
            extra_input={"vals": "tensor"},
        )
        val_only_model = LLMCodeTransfer(
            ds_val, self._vecs(), embed_dim=16, depth=1, num_heads=4, value_key="vals"
        )
        out_val = val_only_model(
            codes=torch.tensor([[2, 3], [4, 0]]),
            vals=torch.tensor([[1.0, 2.0], [-1.0, -9.0]]),
        )
        assert out_val["logit"].shape == (2, 1)

    def test_forward_from_embedding_variants(self):
        ds = _make_seq_dataset(
            [
                {"patient_id": "p0", "codes": ["401.9"], "label": 1},
                {"patient_id": "p1", "codes": ["414.01"], "label": 0},
            ]
        )
        model = LLMCodeTransfer(ds, self._vecs(), embed_dim=16, depth=1, num_heads=4)
        emb_tensor = torch.randn(2, 3, 4)
        out = model.forward_from_embedding(
            {"codes": emb_tensor},
            masks={"codes": torch.tensor([[True, True, False], [True, False, False]])},
        )
        assert out["logit"].shape == (2, 1)

        out4d = model.forward_from_embedding(torch.randn(2, 2, 3, 4))
        assert out4d["logit"].shape == (2, 1)

        with pytest.raises(KeyError):
            model.forward_from_embedding({"wrong_key": emb_tensor})

    def test_zero_shot_cross_coding_system_transfer_and_trainer(self):
        torch.manual_seed(7)
        # Disjoint vocabularies sharing latent semantic clusters
        src_embs = {
            "401.9": torch.tensor([1.0, 1.0, -1.0, -1.0]),
            "414.01": torch.tensor([1.0, 0.8, -0.9, -1.0]),
            "486": torch.tensor([-1.0, -1.0, 1.0, 1.0]),
            "496": torch.tensor([-0.9, -1.0, 0.8, 1.0]),
        }
        tgt_embs = {
            "I10": torch.tensor([1.0, 1.0, -1.0, -1.0]),
            "I25.10": torch.tensor([0.9, 1.0, -1.0, -0.8]),
            "J18.9": torch.tensor([-1.0, -0.9, 1.0, 1.0]),
            "J44.9": torch.tensor([-1.0, -1.0, 0.9, 0.9]),
        }

        src_samples = [
            {
                "patient_id": f"src_{i}",
                "codes": ["401.9", "414.01"] if i % 2 == 0 else ["486", "496"],
                "label": int(i % 2 == 0),
            }
            for i in range(24)
        ]
        tgt_samples = [
            {
                "patient_id": f"tgt_{i}",
                "codes": ["I10", "I25.10"] if i % 2 == 0 else ["J18.9", "J44.9"],
                "label": int(i % 2 == 0),
            }
            for i in range(16)
        ]

        src_ds = _make_seq_dataset(src_samples)
        tgt_ds = _make_seq_dataset(tgt_samples)

        model = LLMCodeTransfer(
            dataset=src_ds,
            code_embeddings=src_embs,
            embed_dim=16,
            depth=2,
            num_heads=4,
            drop_path_rate=0.0,
        )
        train_loader = get_dataloader(src_ds, batch_size=8, shuffle=True)
        trainer = Trainer(model=model, metrics=["accuracy"])
        trainer.train(
            train_dataloader=train_loader,
            epochs=15,
            optimizer_params={"lr": 5e-3},
        )

        model.eval()
        transferred = model.transfer_to_dataset(tgt_ds, tgt_embs)
        assert transferred is not model
        assert transferred.training is False
        assert transferred.code_embeddings["codes"].coverage_ratio == 1.0

        # Evaluate zero-shot without any gradient updates on target data
        tgt_loader = get_dataloader(tgt_ds, batch_size=8, shuffle=False)
        metrics = Trainer(model=transferred, metrics=["accuracy"]).evaluate(tgt_loader)
        assert metrics["accuracy"] >= 0.9

    def test_validation_errors(self):
        ds = _make_seq_dataset(
            [
                {"patient_id": "p0", "codes": ["401.9"], "label": 1},
                {"patient_id": "p1", "codes": ["250.00"], "label": 0},
            ]
        )
        vecs = self._vecs()

        with pytest.raises(ValueError, match="classifier_feature"):
            LLMCodeTransfer(ds, vecs, embed_dim=16, num_heads=4, classifier_feature="bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="drop_path_type"):
            LLMCodeTransfer(ds, vecs, embed_dim=16, num_heads=4, drop_path_type="bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="divisible"):
            LLMCodeTransfer(ds, vecs, embed_dim=10, num_heads=4)
        with pytest.raises(ValueError, match="embed_dim must be positive"):
            LLMCodeTransfer(ds, vecs, embed_dim=0, num_heads=4)
        with pytest.raises(ValueError, match="num_heads must be positive"):
            LLMCodeTransfer(ds, vecs, embed_dim=16, num_heads=0)
        with pytest.raises(ValueError, match="depth must be non-negative"):
            LLMCodeTransfer(ds, vecs, embed_dim=16, num_heads=4, depth=-1)
        with pytest.raises(ValueError, match="unknown feature keys"):
            LLMCodeTransfer(
                ds, {"codes": vecs, "typo": vecs}, embed_dim=16, num_heads=4
            )
        multi_ds = create_sample_dataset(
            samples=[
                {"patient_id": "p0", "diag": ["401.9"], "drug": ["250.00"], "label": 1},
                {"patient_id": "p1", "diag": ["414.01"], "drug": ["486"], "label": 0},
            ],
            input_schema={"diag": "sequence", "drug": "sequence"},
            output_schema={"label": "binary"},
        )
        with pytest.raises(ValueError, match="missing entries"):
            LLMCodeTransfer(multi_ds, {"diag": vecs}, embed_dim=16, num_heads=4)
        with pytest.raises(ValueError, match="layer_scale_type"):
            LLMCodeTransfer(ds, vecs, embed_dim=16, num_heads=4, layer_scale_type="bad")  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="age_key"):
            LLMCodeTransfer(ds, vecs, embed_dim=16, num_heads=4, age_key="missing")
        with pytest.raises(ValueError, match="value_key"):
            LLMCodeTransfer(ds, vecs, embed_dim=16, num_heads=4, value_key="missing")

        tensor_only_ds = create_sample_dataset(
            samples=[
                {"patient_id": "p0", "x": [1.0, 2.0], "label": 1},
                {"patient_id": "p1", "x": [3.0, 4.0], "label": 0},
            ],
            input_schema={"x": "tensor"},
            output_schema={"label": "binary"},
        )
        with pytest.raises(TypeError, match="Unsupported processor"):
            LLMCodeTransfer(tensor_only_ds, vecs, embed_dim=16, num_heads=4)

        no_code_ds = create_sample_dataset(
            samples=[
                {"patient_id": "p0", "ages": [50.0], "label": 1},
                {"patient_id": "p1", "ages": [60.0], "label": 0},
            ],
            input_schema={"ages": "tensor"},
            output_schema={"label": "binary"},
        )
        with pytest.raises(ValueError, match="at least one code feature"):
            LLMCodeTransfer(no_code_ds, vecs, embed_dim=16, num_heads=4, age_key="ages")

        model = LLMCodeTransfer(ds, vecs, embed_dim=16, num_heads=4)
        multiclass_ds = _make_seq_dataset(
            [
                {"patient_id": "p0", "codes": ["401.9"], "label": 0},
                {"patient_id": "p1", "codes": ["250.00"], "label": 1},
                {"patient_id": "p2", "codes": ["414.01"], "label": 2},
            ],
            task_type="multiclass",
        )
        with pytest.raises(ValueError, match="output_size"):
            model.transfer_to_dataset(multiclass_ds, vecs)
