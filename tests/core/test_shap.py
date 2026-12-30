import itertools
import math
import unittest
from typing import Dict
import tempfile
import pickle
import shutil
import warnings

import torch
import torch.nn as nn
import litdata

from pyhealth.datasets import SampleDataset, get_dataloader
from pyhealth.datasets.sample_dataset import SampleBuilder
from pyhealth.models import MLP, StageNet, BaseModel
from pyhealth.interpret.api import Interpretable
from pyhealth.interpret.methods import ShapExplainer
from pyhealth.interpret.methods.base_interpreter import BaseInterpreter


# ---------------------------------------------------------------------------
# Mock helpers to satisfy the SHAP API's dataset/processor requirements
# ---------------------------------------------------------------------------

class _MockProcessor:
    """Mock feature processor with configurable schema."""

    def __init__(self, schema_tuple=("value",)):
        self._schema = schema_tuple

    def schema(self):
        return self._schema

    def is_token(self):
        return False


class _MockDataset:
    """Lightweight stand-in for SampleDataset in unit tests."""

    def __init__(self, input_schema, output_schema, processors=None):
        self.input_schema = input_schema
        self.output_schema = output_schema
        self.input_processors = processors or {
            k: _MockProcessor() for k in input_schema
        }


# ---------------------------------------------------------------------------
# Test model helpers
# ---------------------------------------------------------------------------

class _SimpleShapModel(BaseModel, Interpretable):
    """Minimal model for testing SHAP with continuous inputs."""

    def __init__(self):
        dataset = _MockDataset(
            input_schema={"x": "tensor"},
            output_schema={"y": "binary"},
        )
        super().__init__(dataset=dataset)

        self.linear1 = nn.Linear(3, 4, bias=True)
        self.linear2 = nn.Linear(4, 1, bias=True)

    def forward(self, **kwargs) -> dict:
        x = kwargs["x"]
        if isinstance(x, tuple):
            x = x[0]
        y = kwargs.get("y", None)

        hidden = torch.relu(self.linear1(x))
        logit = self.linear2(hidden)
        y_prob = torch.sigmoid(logit)

        result = {
            "logit": logit,
            "y_prob": y_prob,
            "loss": torch.zeros((), device=y_prob.device),
        }
        if y is not None:
            result["y_true"] = y.to(y_prob.device)
        return result

    def forward_from_embedding(self, **kwargs) -> dict:
        return self.forward(**kwargs)

    def get_embedding_model(self):
        return None


class _SimpleEmbeddingModel(nn.Module):
    """Simple embedding module mapping integer tokens to vectors."""

    def __init__(self, vocab_size: int = 20, embedding_dim: int = 4):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return {key: self.embedding(value.long()) for key, value in inputs.items()}


class _EmbeddingForwardModel(BaseModel, Interpretable):
    """Toy model exposing forward_from_embedding for discrete features."""

    def __init__(self, schema=("value",)):
        dataset = _MockDataset(
            input_schema={"seq": "sequence"},
            output_schema={"label": "binary"},
            processors={"seq": _MockProcessor(schema)},
        )
        super().__init__(dataset=dataset)

        self.embedding_model = _SimpleEmbeddingModel()
        self.linear = nn.Linear(4, 1, bias=True)

    def forward(self, **kwargs) -> dict:
        seq = kwargs["seq"]
        if isinstance(seq, tuple):
            schema = self.dataset.input_processors["seq"].schema()
            seq_val = seq[schema.index("value")]
        else:
            seq_val = seq

        embedded = self.embedding_model({"seq": seq_val})["seq"]
        pooled = embedded.mean(dim=1)
        logits = self.linear(pooled)
        y_prob = torch.sigmoid(logits)

        return {
            "logit": logits,
            "y_prob": y_prob,
            "loss": torch.zeros((), device=logits.device),
        }

    def forward_from_embedding(self, **kwargs) -> dict:
        seq = kwargs["seq"]
        if isinstance(seq, tuple):
            schema = self.dataset.input_processors["seq"].schema()
            seq_emb = seq[schema.index("value")]
        else:
            seq_emb = seq

        pooled = seq_emb.mean(dim=1)
        logits = self.linear(pooled)
        y_prob = torch.sigmoid(logits)

        return {
            "logit": logits,
            "y_prob": y_prob,
            "loss": torch.zeros((), device=logits.device),
        }

    def get_embedding_model(self):
        return self.embedding_model


class _MultiFeatureModel(BaseModel, Interpretable):
    """Model with multiple feature inputs for testing multi-feature SHAP."""

    def __init__(self):
        dataset = _MockDataset(
            input_schema={"x1": "tensor", "x2": "tensor"},
            output_schema={"y": "binary"},
        )
        super().__init__(dataset=dataset)

        self.linear1 = nn.Linear(2, 3, bias=True)
        self.linear2 = nn.Linear(2, 3, bias=True)
        self.linear_out = nn.Linear(6, 1, bias=True)

    def forward(self, **kwargs) -> dict:
        x1 = kwargs["x1"]
        x2 = kwargs["x2"]
        if isinstance(x1, tuple):
            x1 = x1[0]
        if isinstance(x2, tuple):
            x2 = x2[0]
        y = kwargs.get("y", None)

        h1 = torch.relu(self.linear1(x1))
        h2 = torch.relu(self.linear2(x2))
        combined = torch.cat([h1, h2], dim=-1)
        logit = self.linear_out(combined)
        y_prob = torch.sigmoid(logit)

        result = {
            "logit": logit,
            "y_prob": y_prob,
            "loss": torch.zeros((), device=y_prob.device),
        }
        if y is not None:
            result["y_true"] = y.to(y_prob.device)
        return result

    def forward_from_embedding(self, **kwargs) -> dict:
        return self.forward(**kwargs)

    def get_embedding_model(self):
        return None


class TestShapExplainerBasic(unittest.TestCase):
    """Basic tests for ShapExplainer functionality."""

    def setUp(self):
        self.model = _SimpleShapModel()
        self.model.eval()

        # Set deterministic weights
        with torch.no_grad():
            self.model.linear1.weight.copy_(
                torch.tensor([
                    [0.5, -0.3, 0.2],
                    [0.1, 0.4, -0.1],
                    [-0.2, 0.3, 0.5],
                    [0.3, -0.1, 0.2],
                ])
            )
            self.model.linear1.bias.copy_(torch.tensor([0.1, -0.1, 0.2, 0.0]))
            self.model.linear2.weight.copy_(torch.tensor([[0.4, -0.3, 0.2, 0.1]]))
            self.model.linear2.bias.copy_(torch.tensor([0.05]))

        self.labels = torch.zeros((1, 1))
        self.explainer = ShapExplainer(
            self.model, 
            use_embeddings=False,
            n_background_samples=50,
            max_coalitions=100,
            random_seed=42,
        )

    def test_inheritance(self):
        """ShapExplainer should inherit from BaseInterpreter."""
        self.assertIsInstance(self.explainer, BaseInterpreter)

    def test_shap_initialization(self):
        """Test that ShapExplainer initializes correctly."""
        explainer = ShapExplainer(self.model, use_embeddings=False)
        self.assertIsInstance(explainer, ShapExplainer)
        self.assertEqual(explainer.model, self.model)
        self.assertFalse(explainer.use_embeddings)
        self.assertEqual(explainer.n_background_samples, 100)
        self.assertEqual(explainer.max_coalitions, 1000)

    def test_attribute_returns_dict(self):
        """Attribute method should return dictionary of SHAP values."""
        inputs = torch.tensor([[1.0, 0.5, -0.3]])
        
        attributions = self.explainer.attribute(
            x=inputs,
            y=self.labels,
        )

        self.assertIsInstance(attributions, dict)
        self.assertIn("x", attributions)
        self.assertEqual(attributions["x"].shape, inputs.shape)

    def test_shap_values_are_tensors(self):
        """SHAP values should be PyTorch tensors."""
        inputs = torch.tensor([[0.8, -0.2, 0.5]])
        
        attributions = self.explainer.attribute(
            x=inputs,
            y=self.labels,
        )

        self.assertIsInstance(attributions["x"], torch.Tensor)
        self.assertFalse(attributions["x"].requires_grad)

    def test_baseline_generation(self):
        """Should generate baseline automatically if not provided."""
        inputs = torch.tensor([[1.0, 0.5, -0.3], [0.5, 1.0, 0.2]])
        
        attributions = self.explainer.attribute(
            x=inputs,
            y=torch.zeros((2, 1)),
        )

        self.assertEqual(attributions["x"].shape, inputs.shape)

    def test_custom_baseline(self):
        """Should accept custom baseline dictionary."""
        inputs = torch.tensor([[1.0, 0.5, -0.3]])
        baseline = {"x": torch.zeros_like(inputs)}
        
        attributions = self.explainer.attribute(
            baseline=baseline,
            x=inputs,
            y=self.labels,
        )

        self.assertEqual(attributions["x"].shape, inputs.shape)

    def test_zero_input_produces_small_attributions(self):
        """Zero input should produce near-zero attributions with zero baseline."""
        inputs = torch.zeros((1, 3))
        baseline = {"x": torch.zeros_like(inputs)}
        
        attributions = self.explainer.attribute(
            baseline=baseline,
            x=inputs,
            y=self.labels,
        )

        # Attributions should be very small (not exactly zero due to sampling)
        self.assertTrue(torch.all(torch.abs(attributions["x"]) < 0.1))

    def test_target_class_idx_none(self):
        """Should handle None target class index (max prediction)."""
        inputs = torch.tensor([[1.0, 0.5, -0.3]])
        
        attributions = self.explainer.attribute(
            x=inputs,
            y=self.labels,
            target_class_idx=None,
        )

        self.assertIn("x", attributions)
        self.assertEqual(attributions["x"].shape, inputs.shape)

    def test_target_class_idx_specified(self):
        """For binary (single logit), target_class_idx is a no-op."""
        inputs = torch.tensor([[1.0, 0.5, -0.3]])
        
        attr_class_0 = self.explainer.attribute(
            x=inputs,
            y=self.labels,
            target_class_idx=0,
        )
        
        attr_class_1 = self.explainer.attribute(
            x=inputs,
            y=self.labels,
            target_class_idx=1,
        )

        # Single-logit binary: target_class_idx is a no-op, both should match
        self.assertTrue(torch.allclose(attr_class_0["x"], attr_class_1["x"], atol=0.01))

    def test_attribution_values_are_finite(self):
        """Test that attribution values are finite (no NaN or Inf)."""
        inputs = torch.tensor([[1.0, 0.5, -0.3]])
        
        attributions = self.explainer.attribute(
            x=inputs,
            y=self.labels,
        )

        self.assertTrue(torch.isfinite(attributions["x"]).all())

    def test_multiple_samples(self):
        """Test attribution on batch with multiple samples."""
        inputs = torch.tensor([[1.0, 0.5, -0.3], [0.5, 1.0, 0.2], [-0.5, 0.3, 0.8]])
        
        attributions = self.explainer.attribute(
            x=inputs,
            y=torch.zeros((3, 1)),
        )

        # Check batch dimension
        self.assertEqual(attributions["x"].shape[0], 3)
        self.assertEqual(attributions["x"].shape, inputs.shape)

    def test_callable_interface(self):
        """ShapExplainer instances should be callable via BaseInterpreter.__call__."""
        inputs = torch.tensor([[0.3, -0.4, 0.5]])
        kwargs = {"x": inputs, "y": self.labels}

        from_attribute = self.explainer.attribute(**kwargs)
        from_call = self.explainer(**kwargs)

        # Use relaxed tolerances since SHAP is a stochastic approximation method
        # and minor variations can occur across different Python/PyTorch versions
        torch.testing.assert_close(
            from_call["x"], 
            from_attribute["x"],
            rtol=1e-3,  # 0.1% relative tolerance
            atol=1e-4   # absolute tolerance
        )

    def test_different_n_background_samples(self):
        """Test with different numbers of background samples."""
        inputs = torch.tensor([[1.0, 0.5, -0.3]])
        
        # Few background samples
        explainer_few = ShapExplainer(
            self.model, 
            use_embeddings=False,
            n_background_samples=20,
            max_coalitions=50,
        )
        attr_few = explainer_few.attribute(x=inputs, y=self.labels)

        # More background samples
        explainer_many = ShapExplainer(
            self.model, 
            use_embeddings=False,
            n_background_samples=100,
            max_coalitions=50,
        )
        attr_many = explainer_many.attribute(x=inputs, y=self.labels)

        # Both should produce valid output
        self.assertEqual(attr_few["x"].shape, inputs.shape)
        self.assertEqual(attr_many["x"].shape, inputs.shape)
        self.assertTrue(torch.isfinite(attr_few["x"]).all())
        self.assertTrue(torch.isfinite(attr_many["x"]).all())


class TestShapExplainerEmbedding(unittest.TestCase):
    """Tests for ShapExplainer with embedding-based models."""

    def setUp(self):
        self.model = _EmbeddingForwardModel()
        self.model.eval()

        # Set deterministic weights
        with torch.no_grad():
            self.model.linear.weight.copy_(torch.tensor([[0.4, -0.3, 0.2, 0.1]]))
            self.model.linear.bias.copy_(torch.tensor([0.05]))

        self.labels = torch.zeros((1, 1))
        self.explainer = ShapExplainer(
            self.model,
            use_embeddings=True,
            n_background_samples=30,
            max_coalitions=50,
        )

    def test_embedding_initialization(self):
        """Test that ShapExplainer initializes with embedding mode."""
        self.assertTrue(self.explainer.use_embeddings)
        self.assertTrue(hasattr(self.model, "forward_from_embedding"))

    def test_attribute_with_embeddings(self):
        """Test attribution computation in embedding mode."""
        seq_inputs = torch.tensor([[1, 2, 3]])
        
        attributions = self.explainer.attribute(
            seq=seq_inputs,
            label=self.labels,
        )

        self.assertIn("seq", attributions)
        self.assertEqual(attributions["seq"].shape, seq_inputs.shape)

    def test_embedding_attributions_are_finite(self):
        """Test that embedding-based attributions are finite."""
        seq_inputs = torch.tensor([[5, 10, 15]])
        
        attributions = self.explainer.attribute(
            seq=seq_inputs,
            label=self.labels,
        )

        self.assertTrue(torch.isfinite(attributions["seq"]).all())

    def test_embedding_with_time_info(self):
        """Test attribution with time information (temporal data)."""
        # Create a model with time-aware schema ("time", "value")
        model = _EmbeddingForwardModel(schema=("time", "value"))
        model.eval()
        with torch.no_grad():
            model.linear.weight.copy_(torch.tensor([[0.4, -0.3, 0.2, 0.1]]))
            model.linear.bias.copy_(torch.tensor([0.05]))

        explainer = ShapExplainer(
            model, use_embeddings=True, n_background_samples=30, max_coalitions=50,
        )

        time_tensor = torch.tensor([[0.0, 1.5, 3.0]])
        seq_tensor = torch.tensor([[1, 2, 3]])

        attributions = explainer.attribute(
            seq=(time_tensor, seq_tensor),
            label=self.labels,
        )

        self.assertIn("seq", attributions)
        self.assertEqual(attributions["seq"].shape, seq_tensor.shape)

    def test_embedding_with_custom_baseline(self):
        """Test embedding-based SHAP with custom baseline."""
        seq_inputs = torch.tensor([[1, 2, 3]])
        # Custom baseline should match raw input shape
        baseline = {"seq": torch.zeros_like(seq_inputs)}
        
        attributions = self.explainer.attribute(
            baseline=baseline,
            seq=seq_inputs,
            label=self.labels,
        )

        self.assertEqual(attributions["seq"].shape, seq_inputs.shape)

    def test_embedding_model_without_forward_from_embedding_fails(self):
        """Test that using embeddings without forward_from_embedding raises error."""
        # Use a plain nn.Module that does NOT inherit from BaseModel and
        # therefore does not have forward_from_embedding.
        class _BareModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.feature_keys = ["x"]
                self.label_keys = ["y"]
                self.linear = nn.Linear(3, 1)

        model = _BareModel()
        with self.assertRaises((AssertionError, ValueError)):
            ShapExplainer(model, use_embeddings=True)


class TestShapExplainerMultiFeature(unittest.TestCase):
    """Tests for ShapExplainer with multiple feature inputs."""

    def setUp(self):
        self.model = _MultiFeatureModel()
        self.model.eval()

        # Set deterministic weights
        with torch.no_grad():
            self.model.linear1.weight.copy_(
                torch.tensor([[0.5, -0.3], [0.1, 0.4], [-0.2, 0.3]])
            )
            self.model.linear2.weight.copy_(
                torch.tensor([[0.3, -0.1], [0.2, 0.5], [0.4, -0.2]])
            )
            self.model.linear_out.weight.copy_(
                torch.tensor([[0.1, 0.2, -0.1, 0.3, -0.2, 0.15]])
            )

        self.labels = torch.zeros((1, 1))
        self.explainer = ShapExplainer(
            self.model,
            use_embeddings=False,
            n_background_samples=40,
            max_coalitions=60,
        )

    def test_multi_feature_attribution(self):
        """Test attribution with multiple feature inputs."""
        x1 = torch.tensor([[1.0, 0.5]])
        x2 = torch.tensor([[-0.3, 0.8]])

        attributions = self.explainer.attribute(
            x1=x1,
            x2=x2,
            y=self.labels,
        )

        self.assertIn("x1", attributions)
        self.assertIn("x2", attributions)
        self.assertEqual(attributions["x1"].shape, x1.shape)
        self.assertEqual(attributions["x2"].shape, x2.shape)

    def test_multi_feature_with_custom_baselines(self):
        """Test multi-feature attribution with custom baselines."""
        x1 = torch.tensor([[1.0, 0.5]])
        x2 = torch.tensor([[-0.3, 0.8]])
        baseline = {
            "x1": torch.zeros_like(x1),
            "x2": torch.ones_like(x2) * 0.5,
        }

        attributions = self.explainer.attribute(
            baseline=baseline,
            x1=x1,
            x2=x2,
            y=self.labels,
        )

        self.assertEqual(attributions["x1"].shape, x1.shape)
        self.assertEqual(attributions["x2"].shape, x2.shape)

    def test_multi_feature_finite_values(self):
        """Test that multi-feature attributions are finite."""
        # Test with single sample to avoid baseline batch size issues
        x1 = torch.tensor([[1.0, 0.5]])
        x2 = torch.tensor([[-0.3, 0.8]])

        attributions = self.explainer.attribute(
            x1=x1,
            x2=x2,
            y=torch.zeros((1, 1)),
        )

        self.assertTrue(torch.isfinite(attributions["x1"]).all())
        self.assertTrue(torch.isfinite(attributions["x2"]).all())

    def test_attributions_go_to_the_right_input(self):
        """An input the model ignores gets zero, the other one its exact values."""
        with torch.no_grad():
            self.model.linear1.weight.zero_()
            self.model.linear2.bias.fill_(1.0)  # keeps the ReLU linear here

        attributions = self.explainer.attribute(
            baseline={"x1": torch.zeros(1, 2), "x2": torch.zeros(1, 2)},
            x1=torch.tensor([[1.0, 0.5]]),
            x2=torch.tensor([[-0.3, 0.8]]),
        )

        for key, expected in (("x1", [[0.0, 0.0]]), ("x2", [[-0.033, -0.128]])):
            torch.testing.assert_close(
                attributions[key], torch.tensor(expected), atol=1e-4, rtol=0
            )


class TestShapExplainerMLP(unittest.TestCase):
    """Test cases for SHAP with MLP model on real dataset."""

    def setUp(self):
        """Set up test data and model."""
        self.samples = [
            {
                "patient_id": "patient-0",
                "visit_id": "visit-0",
                "conditions": ["cond-33", "cond-86", "cond-80", "cond-12"],
                "procedures": [1.0, 2.0, 3.5, 4],
                "label": 0,
            },
            {
                "patient_id": "patient-1",
                "visit_id": "visit-1",
                "conditions": ["cond-33", "cond-86", "cond-80"],
                "procedures": [5.0, 2.0, 3.5, 4],
                "label": 1,
            },
            {
                "patient_id": "patient-2",
                "visit_id": "visit-2",
                "conditions": ["cond-55", "cond-12"],
                "procedures": [2.0, 3.0, 1.5, 5],
                "label": 1,
            },
        ]

        # Define input and output schemas
        self.input_schema = {
            "conditions": "sequence",
            "procedures": "tensor",
        }
        self.output_schema = {"label": "binary"}

        # Create temporary directory for dataset
        self.temp_dir = tempfile.mkdtemp()
        
        # Create dataset using SampleBuilder
        builder = SampleBuilder(self.input_schema, self.output_schema)
        builder.fit(self.samples)
        builder.save(f"{self.temp_dir}/schema.pkl")
        
        # Optimize samples into dataset format
        def sample_generator():
            for sample in self.samples:
                yield {"sample": pickle.dumps(sample)}
        
        litdata.optimize(
            fn=builder.transform,
            inputs=list(sample_generator()),
            output_dir=self.temp_dir,
            num_workers=1,
            chunk_bytes="64MB",
        )
        
        # Create dataset
        self.dataset = SampleDataset(
            path=self.temp_dir,
            dataset_name="test_shap",
        )

        # Create model
        self.model = MLP(
            dataset=self.dataset,
            embedding_dim=32,
            hidden_dim=32,
            n_layers=2,
        )
        self.model.eval()

        # Create dataloader
        self.test_loader = get_dataloader(self.dataset, batch_size=1, shuffle=False)

    def tearDown(self):
        """Clean up temporary directory."""
        if hasattr(self, 'temp_dir'):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_shap_mlp_basic_attribution(self):
        """Test basic SHAP attribution computation with MLP."""
        explainer = ShapExplainer(
            self.model,
            use_embeddings=True,
            n_background_samples=20,
            max_coalitions=50,
        )
        data_batch = next(iter(self.test_loader))

        # Compute attributions
        attributions = explainer.attribute(**data_batch)

        # Check output structure
        self.assertIn("conditions", attributions)
        self.assertIn("procedures", attributions)

        # Check shapes match input shapes
        self.assertEqual(
            attributions["conditions"].shape, data_batch["conditions"].shape
        )
        self.assertEqual(
            attributions["procedures"].shape, data_batch["procedures"].shape
        )

        # Check that attributions are tensors
        self.assertIsInstance(attributions["conditions"], torch.Tensor)
        self.assertIsInstance(attributions["procedures"], torch.Tensor)

    def test_shap_mlp_with_target_class(self):
        """For binary (single logit), target_class_idx is a no-op."""
        explainer = ShapExplainer(self.model)
        data_batch = next(iter(self.test_loader))

        # Compute attributions for class 0
        attr_class_0 = explainer.attribute(**data_batch, target_class_idx=0)

        # Compute attributions for class 1
        attr_class_1 = explainer.attribute(**data_batch, target_class_idx=1)

        # Single-logit binary: target_class_idx is a no-op, both should match
        self.assertTrue(
            torch.allclose(attr_class_0["conditions"], attr_class_1["conditions"], atol=0.01)
        )

    def test_shap_mlp_values_finite(self):
        """Test that SHAP values are finite (no NaN or Inf)."""
        explainer = ShapExplainer(
            self.model,
            use_embeddings=True,
            n_background_samples=20,
            max_coalitions=50,
        )
        data_batch = next(iter(self.test_loader))

        attributions = explainer.attribute(**data_batch)

        # Check no NaN or Inf
        self.assertTrue(torch.isfinite(attributions["conditions"]).all())
        self.assertTrue(torch.isfinite(attributions["procedures"]).all())

    def test_shap_mlp_multiple_samples(self):
        """Test SHAP on batch with multiple samples."""
        explainer = ShapExplainer(
            self.model,
            use_embeddings=True,
            n_background_samples=20,
            max_coalitions=50,
        )

        # Use batch size > 1
        test_loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        data_batch = next(iter(test_loader))

        attributions = explainer.attribute(**data_batch)

        # Check batch dimension
        self.assertEqual(attributions["conditions"].shape[0], 2)
        self.assertEqual(attributions["procedures"].shape[0], 2)

    def test_shap_mlp_different_coalitions(self):
        """Test SHAP with different numbers of coalitions."""
        data_batch = next(iter(self.test_loader))

        # Few coalitions
        explainer_few = ShapExplainer(
            self.model,
            use_embeddings=True,
            n_background_samples=10,
            max_coalitions=20,
        )
        attr_few = explainer_few.attribute(**data_batch)

        # More coalitions
        explainer_many = ShapExplainer(
            self.model,
            use_embeddings=True,
            n_background_samples=10,
            max_coalitions=100,
        )
        attr_many = explainer_many.attribute(**data_batch)

        # Both should produce valid output
        self.assertIn("conditions", attr_few)
        self.assertIn("conditions", attr_many)
        self.assertEqual(attr_few["conditions"].shape, attr_many["conditions"].shape)


class TestShapExplainerStageNet(unittest.TestCase):
    """Test cases for SHAP with StageNet model.

    Note: StageNet tests demonstrate SHAP working with temporal/sequential data.
    """

    def setUp(self):
        """Set up test data and StageNet model."""
        self.samples = [
            {
                "patient_id": "patient-0",
                "visit_id": "visit-0",
                "codes": ([0.0, 2.0, 1.3], ["505800458", "50580045810", "50580045811"]),
                "procedures": (
                    [0.0, 1.5],
                    [["A05B", "A05C", "A06A"], ["A11D", "A11E"]],
                ),
                "lab_values": (None, [[1.0, 2.55, 3.4], [4.1, 5.5, 6.0]]),
                "label": 1,
            },
            {
                "patient_id": "patient-1",
                "visit_id": "visit-1",
                "codes": (
                    [0.0, 2.0, 1.3, 1.0, 2.0],
                    [
                        "55154191800",
                        "551541928",
                        "55154192800",
                        "705182798",
                        "70518279800",
                    ],
                ),
                "procedures": ([0.0], [["A04A", "B035", "C129"]]),
                "lab_values": (
                    None,
                    [
                        [1.4, 3.2, 3.5],
                        [4.1, 5.9, 1.7],
                        [4.5, 5.9, 1.7],
                    ],
                ),
                "label": 0,
            },
        ]

        # Define input and output schemas
        self.input_schema = {
            "codes": "stagenet",
            "procedures": "stagenet",
            "lab_values": "stagenet_tensor",
        }
        self.output_schema = {"label": "binary"}

        # Create temporary directory for dataset
        self.temp_dir = tempfile.mkdtemp()
        
        # Create dataset using SampleBuilder
        builder = SampleBuilder(self.input_schema, self.output_schema)
        builder.fit(self.samples)
        builder.save(f"{self.temp_dir}/schema.pkl")
        
        # Optimize samples into dataset format
        def sample_generator():
            for sample in self.samples:
                yield {"sample": pickle.dumps(sample)}
        
        litdata.optimize(
            fn=builder.transform,
            inputs=list(sample_generator()),
            output_dir=self.temp_dir,
            num_workers=1,
            chunk_bytes="64MB",
        )
        
        # Create dataset
        self.dataset = SampleDataset(
            path=self.temp_dir,
            dataset_name="test_stagenet_shap",
        )

        # Create StageNet model
        self.model = StageNet(
            dataset=self.dataset,
            embedding_dim=32,
            chunk_size=16,
            levels=2,
        )
        self.model.eval()

        # Create dataloader
        self.test_loader = get_dataloader(self.dataset, batch_size=1, shuffle=False)

    def tearDown(self):
        """Clean up temporary directory."""
        if hasattr(self, 'temp_dir'):
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def test_shap_initialization_stagenet(self):
        """Test that ShapExplainer works with StageNet."""
        explainer = ShapExplainer(
            self.model,
            use_embeddings=True,
            n_background_samples=10,
            max_coalitions=30,
        )
        self.assertIsInstance(explainer, ShapExplainer)
        self.assertEqual(explainer.model, self.model)

    @unittest.skip("StageNet with discrete codes requires special handling for SHAP")
    def test_shap_basic_attribution_stagenet(self):
        """Test basic SHAP attribution computation with StageNet."""
        explainer = ShapExplainer(
            self.model,
            use_embeddings=True,
            n_background_samples=10,
            max_coalitions=30,
        )
        data_batch = next(iter(self.test_loader))

        # Compute attributions
        attributions = explainer.attribute(**data_batch)

        # Check output structure
        self.assertIn("codes", attributions)
        self.assertIn("procedures", attributions)
        self.assertIn("lab_values", attributions)

        # Check that attributions are tensors
        self.assertIsInstance(attributions["codes"], torch.Tensor)
        self.assertIsInstance(attributions["procedures"], torch.Tensor)
        self.assertIsInstance(attributions["lab_values"], torch.Tensor)

    @unittest.skip("StageNet with discrete codes requires special handling for SHAP")
    def test_shap_attribution_shapes_stagenet(self):
        """Test that attribution shapes match input shapes for StageNet."""
        explainer = ShapExplainer(
            self.model,
            use_embeddings=True,
            n_background_samples=10,
            max_coalitions=30,
        )
        data_batch = next(iter(self.test_loader))

        attributions = explainer.attribute(**data_batch)

        # For StageNet, inputs are tuples (time, values)
        # Attributions should match the values part
        _, codes_values = data_batch["codes"]
        _, procedures_values = data_batch["procedures"]
        _, lab_values = data_batch["lab_values"]

        self.assertEqual(attributions["codes"].shape, codes_values.shape)
        self.assertEqual(attributions["procedures"].shape, procedures_values.shape)
        self.assertEqual(attributions["lab_values"].shape, lab_values.shape)

    @unittest.skip("StageNet with discrete codes requires special handling for SHAP")
    def test_shap_values_finite_stagenet(self):
        """Test that StageNet SHAP values are finite."""
        explainer = ShapExplainer(
            self.model,
            use_embeddings=True,
            n_background_samples=10,
            max_coalitions=30,
        )
        data_batch = next(iter(self.test_loader))

        attributions = explainer.attribute(**data_batch)

        # Check no NaN or Inf
        self.assertTrue(torch.isfinite(attributions["codes"]).all())
        self.assertTrue(torch.isfinite(attributions["procedures"]).all())
        self.assertTrue(torch.isfinite(attributions["lab_values"]).all())


class TestShapExplainerEdgeCases(unittest.TestCase):
    """Test edge cases and error handling for ShapExplainer."""

    def setUp(self):
        self.model = _SimpleShapModel()
        self.model.eval()
        self.labels = torch.zeros((1, 1))

    def test_discrete_feature_background_generation(self):
        """Test background generation for discrete (integer) features."""
        explainer = ShapExplainer(
            self.model,
            use_embeddings=False,
            n_background_samples=30,
        )
        
        # Use integer inputs
        inputs = torch.tensor([[1, 2, 3]], dtype=torch.long)
        
        # Generate background
        background = explainer._generate_background_samples({"x": inputs})
        
        self.assertIn("x", background)
        # Background has same shape as input (not n_background_samples)
        self.assertEqual(background["x"].shape, inputs.shape)
        # Note: zeros_like + 1e-2 promotes long to float
        self.assertTrue(background["x"].dtype in [torch.long, torch.float32])

    def test_continuous_feature_background_generation(self):
        """Test background generation for continuous features."""
        explainer = ShapExplainer(
            self.model,
            use_embeddings=False,
            n_background_samples=40,
        )
        
        # Use continuous inputs
        inputs = torch.tensor([[1.5, -0.3, 0.8]])
        
        # Generate background
        background = explainer._generate_background_samples({"x": inputs})
        
        self.assertIn("x", background)
        # Background has same shape as input
        self.assertEqual(background["x"].shape, inputs.shape)
        self.assertTrue(background["x"].dtype in [torch.float32, torch.float64])

    def test_empty_feature_dict(self):
        """Test handling of empty feature dictionary."""
        explainer = ShapExplainer(
            self.model,
            use_embeddings=False,
        )
        
        # This should not crash
        background = explainer._generate_background_samples({})
        self.assertEqual(len(background), 0)

    def test_kernel_weight_computation_edge_cases(self):
        """Test kernel weight computation for edge cases."""
        # Empty coalition (size = 0)
        weight_empty = ShapExplainer._compute_kernel_weight(0, 5)
        self.assertEqual(weight_empty.item(), math.inf)
        
        # Full coalition (size = n_features)
        weight_full = ShapExplainer._compute_kernel_weight(5, 5)
        self.assertEqual(weight_full.item(), math.inf)
        
        # Partial coalition
        weight_partial = ShapExplainer._compute_kernel_weight(2, 5)
        self.assertTrue(weight_partial.item() > 0)
        self.assertTrue(torch.isfinite(weight_partial))

    def test_target_prediction_extraction_binary(self):
        """Test target prediction for binary classification via gather."""
        # Single logit (binary classification)
        logits_binary = torch.tensor([[0.5], [1.0], [-0.3]])
        target_indices = torch.zeros(3, dtype=torch.long)
        pred = logits_binary.gather(1, target_indices.unsqueeze(1)).squeeze(1)
        self.assertEqual(pred.shape, (3,))
        torch.testing.assert_close(pred, torch.tensor([0.5, 1.0, -0.3]))

    def test_shape_mapping_simple(self):
        """Test mapping SHAP values back to input shapes."""
        shap_values = {"x": torch.randn(2, 3)}
        input_shapes = {"x": (2, 3)}
        
        mapped = ShapExplainer._map_to_input_shapes(shap_values, input_shapes)
        self.assertEqual(mapped["x"].shape, (2, 3))

    def test_shape_mapping_expansion(self):
        """Test shape expansion when needed."""
        shap_values = {"x": torch.randn(2, 3)}
        input_shapes = {"x": (2, 3, 1)}
        
        mapped = ShapExplainer._map_to_input_shapes(shap_values, input_shapes)
        self.assertEqual(mapped["x"].shape, (2, 3, 1))

    def test_n_features_determination_2d(self):
        """Test feature count determination for 2D tensors."""
        raw_x = {"x": torch.randn(4, 5)}
        
        n_features = ShapExplainer._determine_n_features(raw_x)
        self.assertEqual(n_features["x"], 5)

    def test_n_features_determination_3d(self):
        """Test feature count determination for 3D tensors."""
        raw_x = {"x": torch.randn(2, 6, 4)}
        
        n_features = ShapExplainer._determine_n_features(raw_x)
        self.assertEqual(n_features["x"], 6)

    def test_regularization_parameter(self):
        """Test different regularization parameters."""
        explainer_small_reg = ShapExplainer(
            self.model,
            use_embeddings=False,
            regularization=1e-8,
        )
        self.assertEqual(explainer_small_reg.regularization, 1e-8)
        
        explainer_large_reg = ShapExplainer(
            self.model,
            use_embeddings=False,
            regularization=1e-4,
        )
        self.assertEqual(explainer_large_reg.regularization, 1e-4)

    def test_max_coalitions_capping(self):
        """Test that coalition count is properly capped."""
        explainer = ShapExplainer(
            self.model,
            use_embeddings=False,
            max_coalitions=50,
        )
        self.assertEqual(explainer.max_coalitions, 50)
        
        # For 3 features, 2^3 = 8 < 50, so it should use 8
        # For 10 features, 2^10 = 1024 > 50, so it should use 50


class _CoalitionGame(BaseModel):
    """Model whose logit is an arbitrary function of the present features.

    With ``x`` all ones and an all-zero baseline, a perturbed input *is* its
    coalition vector, so ``value`` is directly the game being explained.
    """

    def __init__(self, value):
        super().__init__(
            dataset=_MockDataset(
                input_schema={"x": "tensor"}, output_schema={"y": "binary"}
            )
        )
        self.value = value
        self.evaluated = []

    def forward(self, **kwargs) -> dict:
        x = kwargs["x"][0]
        self.evaluated.append(x)
        return {"logit": self.value(x).reshape(-1, 1)}


def _explain(value, x, device="cpu", **kwargs):
    """Attributions of the game ``value`` against an all-zero baseline."""
    model = _CoalitionGame(value).to(device)
    explainer = ShapExplainer(model, use_embeddings=False, **kwargs)
    x = x.to(device)
    return explainer.attribute(baseline={"x": torch.zeros_like(x)}, x=x)["x"].cpu()


def _exact_shapley(value, x):
    """Shapley values of one sample from their definition, over all subsets."""
    m = x.shape[1]
    phi = torch.zeros(1, m, dtype=torch.float64)
    for i in range(m):
        others = [j for j in range(m) if j != i]
        for size in range(m):
            weight = 1 / (m * math.comb(m - 1, size))
            for subset in itertools.combinations(others, size):
                without = torch.zeros_like(x)
                without[:, list(subset)] = x[:, list(subset)]
                with_i = without.clone()
                with_i[:, i] = x[:, i]
                phi[0, i] += weight * (value(with_i) - value(without)).item()
    return phi.float()


def _interacting_game(x):
    """Baseline output -4; features 0 and 1 are symmetric, feature 3 is a dummy."""
    return (
        -4.0
        + 4.0 * x[:, 0] * x[:, 1]
        - 3.0 * x[:, 0] * x[:, 1] * x[:, 2]
        + 5.0 * x[:, 2]
        + 0.0 * x[:, 3]
    )


class TestShapExplainerCorrectness(unittest.TestCase):
    """Attributions must satisfy the defining properties of Shapley values."""

    device = "cpu"

    def explain(self, value, x, **kwargs):
        return _explain(value, x, device=self.device, **kwargs)

    def assert_close(self, actual, expected, atol=1e-4):
        torch.testing.assert_close(actual, expected, atol=atol, rtol=0)

    def test_constant_model_has_zero_attributions(self):
        """A model that ignores its input attributes nothing to any feature."""
        for m in (1, 4, 30):
            phi = self.explain(lambda x: 0.0 * x.sum(1) + 7.0, torch.ones(1, m))
            self.assert_close(phi, torch.zeros(1, m))

    def test_additive_model_recovers_coefficients(self):
        """f(x) = 10 + 2 x1 + 3 x2 + 5 x3 has Shapley values 2, 3 and 5."""
        coef = torch.tensor([2.0, 3.0, 5.0], device=self.device)
        phi = self.explain(lambda x: 10.0 + x @ coef, torch.ones(1, 3))
        self.assert_close(phi, coef.cpu().unsqueeze(0))

    def test_constant_shift_leaves_attributions_unchanged(self):
        """Adding a constant to the output changes no Shapley value."""
        x = torch.ones(1, 4)
        original = self.explain(_interacting_game, x)
        shifted = self.explain(lambda x: _interacting_game(x) + 10.0, x)
        self.assert_close(shifted, original)

    def test_many_distinct_features_are_recovered(self):
        """Additive models are recovered feature by feature at any size."""
        for m in (30, 50, 200):
            coef = torch.linspace(-1.0, 2.0, m, device=self.device)
            for bias in (0.0, 5.0):
                with self.subTest(n_features=m, bias=bias):
                    with warnings.catch_warnings():
                        # This budget determines all features: no warning is due.
                        warnings.filterwarnings("error", ".*max_coalitions")
                        phi = self.explain(
                            lambda x, b=bias, c=coef: b + x @ c, torch.ones(1, m)
                        )
                    self.assert_close(phi, coef.cpu().unsqueeze(0), atol=1e-3)

    def test_sum_equals_difference_from_baseline(self):
        """Also when the model is far from additive and has many features."""
        for m in (4, 200):
            half = m // 2
            phi = self.explain(
                lambda x, h=half: 5.0 + x[:, :h].sum(1) * x[:, h:].sum(1) / h,
                torch.ones(1, m),
            )
            self.assert_close(phi.sum(), torch.tensor(float(half)), atol=1e-2)

    def test_single_feature_gets_the_whole_difference(self):
        phi = self.explain(lambda x: 3.0 + 4.0 * x[:, 0], torch.ones(1, 1))
        self.assert_close(phi, torch.tensor([[4.0]]))

    def test_no_features(self):
        """An input without any feature gives an empty attribution."""
        phi = self.explain(lambda x: x.sum(1) + 1.0, torch.ones(2, 0))
        self.assertEqual(phi.shape, (2, 0))

    def test_interacting_model_matches_exact_shapley_values(self):
        """Exact when the budget covers all coalitions, dummy and symmetry too."""
        x = torch.ones(1, 4)
        phi = self.explain(_interacting_game, x)
        self.assert_close(phi, _exact_shapley(_interacting_game, x))
        self.assert_close(phi, torch.tensor([[1.0, 1.0, 4.0, 0.0]]))

    def test_batch_items_are_explained_independently(self):
        """Every item of a batch gets its own exact values."""
        x = torch.tensor([[1.0, 2.0, -1.0, 3.0], [0.5, -1.0, 2.0, 1.0]])
        phi = self.explain(_interacting_game, x)
        for i in range(len(x)):
            expected = _exact_shapley(_interacting_game, x[i : i + 1])
            self.assert_close(phi[i : i + 1], expected)

    def test_all_coalitions_are_evaluated_once_when_affordable(self):
        """2^M coalitions within the budget are enumerated, not sampled."""
        model = _CoalitionGame(_interacting_game).to(self.device)
        explainer = ShapExplainer(model, use_embeddings=False, max_coalitions=16)
        x = torch.ones(1, 4, device=self.device)
        explainer.attribute(baseline={"x": torch.zeros_like(x)}, x=x)
        # The first call is the original prediction, made before any coalition.
        coalitions = [tuple(z[0].tolist()) for z in model.evaluated[1:]]
        self.assertEqual(len(coalitions), 16)
        self.assertEqual(len(set(coalitions)), 16)

    def test_sampled_sizes_follow_the_shapley_kernel(self):
        """A size s must be drawn in proportion to 1 / (s * (M - s))."""
        m = 20
        model = _CoalitionGame(lambda x: x.sum(1)).to(self.device)
        explainer = ShapExplainer(model, use_embeddings=False, max_coalitions=20002)
        x = torch.ones(1, m, device=self.device)
        explainer.attribute(baseline={"x": torch.zeros_like(x)}, x=x)
        # Skip the original prediction and the empty and full coalitions.
        drawn = torch.cat(model.evaluated[3:]).sum(1).long().cpu()
        observed = torch.bincount(drawn, minlength=m + 1)[1:m] / len(drawn)
        sizes = torch.arange(1, m)
        expected = 1 / (sizes * (m - sizes))
        self.assert_close(observed, expected / expected.sum(), atol=0.02)

    def test_sampling_approximates_exact_shapley_values(self):
        """Sampled coalitions must follow the Shapley kernel.

        The tolerance is about twice the sampling error. Uniform coalitions, or
        kernel weights on top of kernel sampling, miss by 0.7 or more.
        """

        def value(x):
            return 5.0 + 8.0 * x[:, :4].prod(1) + x[:, 4:].sum(1)

        phi = self.explain(value, torch.ones(1, 12), max_coalitions=4000)
        expected = torch.tensor([[2.0] * 4 + [1.0] * 8])
        self.assert_close(phi, expected, atol=0.5)

    def test_model_calls_stay_within_budget(self):
        for m, budget in ((3, 1000), (30, 50), (30, 2)):
            model = _CoalitionGame(lambda x: x.sum(1)).to(self.device)
            explainer = ShapExplainer(
                model, use_embeddings=False, max_coalitions=budget
            )
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                explainer.attribute(x=torch.ones(1, m, device=self.device))
            self.assertEqual(len(model.evaluated), 1 + min(2**m, budget))

    def test_same_seed_gives_same_attributions(self):
        def value(x):
            return x[:, :10].prod(1) + x[:, 5:].amax(1)

        x = torch.ones(1, 20)
        first, second, other = (
            self.explain(value, x, max_coalitions=100, random_seed=seed)
            for seed in (1, 1, 2)
        )
        self.assertTrue(torch.equal(first, second))
        self.assertFalse(torch.equal(first, other))

    def test_insufficient_budget_warns_and_keeps_the_sum(self):
        """Too few coalitions: finite values, exact total, and a warning."""
        coef = torch.linspace(-1.0, 2.0, 50, device=self.device)
        for regularization in (1e-6, 0.0):
            with self.assertWarnsRegex(UserWarning, "max_coalitions"):
                phi = self.explain(
                    lambda x: 5.0 + x @ coef,
                    torch.ones(1, 50),
                    max_coalitions=20,
                    regularization=regularization,
                )
            self.assertTrue(torch.isfinite(phi).all())
            self.assert_close(phi.sum(), coef.sum().cpu())
            self.assertLess(phi.norm(), coef.norm().cpu())

    def test_solver_finds_what_the_coalitions_determine(self):
        """M - 1 independent coalitions suffice, even if one weighs little."""
        coef = torch.tensor([[1.0], [2.0], [3.0], [6.0]], device=self.device)
        explainer = ShapExplainer(
            _CoalitionGame(None), use_embeddings=False, regularization=0.0
        )

        def solve(n_coalitions):
            coalitions = torch.eye(4, device=self.device)[:n_coalitions]
            weights = torch.tensor([1e-8, 1.0, 1.0], device=self.device)
            return explainer._solve_weighted_least_squares(
                coalitions,
                5.0 + coalitions @ coef,
                weights[:n_coalitions],
                empty_pred=torch.tensor([5.0], device=self.device),
                full_pred=5.0 + coef.sum(0),
            )

        with warnings.catch_warnings():
            warnings.filterwarnings("error", ".*max_coalitions")
            phi = solve(3)
        self.assert_close(phi, coef.T, atol=0.05)
        with self.assertWarnsRegex(UserWarning, "only 2 of the 3"):
            solve(2)

    def test_no_budget_splits_the_difference_evenly(self):
        """With only the two required coalitions no feature can be told apart."""
        with self.assertWarnsRegex(UserWarning, "max_coalitions"):
            phi = self.explain(
                lambda x: 5.0 + 8.0 * x[:, 0], torch.ones(1, 4), max_coalitions=2
            )
        self.assert_close(phi, torch.full((1, 4), 2.0))

    def test_regularization_shrinks_symmetrically_to_the_even_split(self):
        """The penalty covers every feature alike and never breaks the sum.

        With all coalitions of 3 features, both nonzero squared singular values
        of the centered design are 1/3, so an additive model's deviations from
        the even split shrink by (1/3) / (1/3 + regularization).
        """
        coef = torch.tensor([2.0, 3.0, 7.0], device=self.device)
        phi = self.explain(
            lambda x: 10.0 + x @ coef, torch.ones(1, 3), regularization=1 / 3
        )
        self.assert_close(phi, torch.tensor([[3.0, 3.5, 5.5]]))


@unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
class TestShapExplainerCorrectnessCuda(TestShapExplainerCorrectness):
    """The same properties on CUDA, and agreement with the CPU."""

    device = "cuda"

    def test_matches_cpu(self):
        """One seed gives one answer on both devices, full rank or not."""
        x = torch.ones(1, 30)
        coef = torch.linspace(-1.0, 2.0, 30)

        def value(x):
            return 5.0 + x @ coef.to(x.device) + x[:, :3].prod(1)

        for budget in (1000, 20):
            for regularization in (1e-6, 0.0):
                kwargs = {"max_coalitions": budget, "regularization": regularization}
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    on_cpu = _explain(value, x, **kwargs)
                    on_cuda = _explain(value, x, device="cuda", **kwargs)
                self.assert_close(on_cuda, on_cpu)


class TestShapExplainerStateManagement(unittest.TestCase):
    """Test state management and repeated calls."""

    def setUp(self):
        self.model = _SimpleShapModel()
        self.model.eval()
        self.labels = torch.zeros((1, 1))
        self.explainer = ShapExplainer(
            self.model,
            use_embeddings=False,
            n_background_samples=20,
            max_coalitions=30,
        )

    def test_repeated_calls_consistency(self):
        """Test that repeated calls with same input produce similar results."""
        inputs = torch.tensor([[1.0, 0.5, -0.3]])
        
        # Set random seed for reproducibility
        torch.manual_seed(42)
        attr_1 = self.explainer.attribute(x=inputs, y=self.labels)
        
        torch.manual_seed(42)
        attr_2 = self.explainer.attribute(x=inputs, y=self.labels)
        
        # Results should be very similar (allowing for minor numerical differences)
        torch.testing.assert_close(attr_1["x"], attr_2["x"], atol=1e-4, rtol=1e-3)

    def test_different_inputs_different_outputs(self):
        """Test that different inputs produce different attributions."""
        input_1 = torch.tensor([[1.0, 0.5, -0.3]])
        input_2 = torch.tensor([[0.5, 1.0, 0.2]])
        
        attr_1 = self.explainer.attribute(x=input_1, y=self.labels)
        attr_2 = self.explainer.attribute(x=input_2, y=self.labels)
        
        # Attributions should be different
        self.assertFalse(torch.allclose(attr_1["x"], attr_2["x"], atol=0.01))

    def test_model_eval_mode_preserved(self):
        """Test that model stays in eval mode after attribution."""
        self.model.eval()
        inputs = torch.tensor([[1.0, 0.5, -0.3]])
        
        self.explainer.attribute(x=inputs, y=self.labels)
        
        # Model should still be in eval mode
        self.assertFalse(self.model.training)

    def test_gradient_cleanup(self):
        """Test that gradients are properly cleaned up."""
        inputs = torch.tensor([[1.0, 0.5, -0.3]])
        
        # Ensure inputs don't require gradients
        self.assertFalse(inputs.requires_grad)
        
        attributions = self.explainer.attribute(x=inputs, y=self.labels)
        
        # Attributions should not require gradients
        self.assertFalse(attributions["x"].requires_grad)


class TestShapExplainerDeviceHandling(unittest.TestCase):
    """Test device handling (CPU/CUDA compatibility)."""

    def setUp(self):
        self.model = _SimpleShapModel()
        self.model.eval()
        self.labels = torch.zeros((1, 1))

    def test_cpu_device(self):
        """Test SHAP computation on CPU."""
        self.model.to("cpu")
        explainer = ShapExplainer(
            self.model,
            use_embeddings=False,
            n_background_samples=10,
            max_coalitions=20,
        )
        
        inputs = torch.tensor([[1.0, 0.5, -0.3]])
        attributions = explainer.attribute(x=inputs, y=self.labels)
        
        self.assertEqual(attributions["x"].device.type, "cpu")

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    def test_cuda_device(self):
        """Test SHAP computation on CUDA."""
        self.model.to("cuda")
        explainer = ShapExplainer(
            self.model,
            use_embeddings=False,
            n_background_samples=10,
            max_coalitions=20,
        )
        
        inputs = torch.tensor([[1.0, 0.5, -0.3]], device="cuda")
        labels = self.labels.to("cuda")
        attributions = explainer.attribute(x=inputs, y=labels)
        
        self.assertEqual(attributions["x"].device.type, "cuda")

    @unittest.skipIf(not torch.cuda.is_available(), "CUDA not available")
    def test_mixed_device_handling(self):
        """Test that inputs on CUDA produce CUDA attributions."""
        self.model.to("cuda")
        explainer = ShapExplainer(
            self.model,
            use_embeddings=False,
            n_background_samples=10,
            max_coalitions=20,
        )
        
        # Move inputs to CUDA
        inputs = torch.tensor([[1.0, 0.5, -0.3]], device="cuda")
        labels = self.labels.to("cuda")
        
        attributions = explainer.attribute(x=inputs, y=labels)
        
        # Output should be on CUDA
        self.assertEqual(attributions["x"].device.type, "cuda")


class TestShapExplainerDocumentation(unittest.TestCase):
    """Test that docstrings and examples are accurate."""

    def test_docstring_exists(self):
        """Test that main class has docstring."""
        self.assertIsNotNone(ShapExplainer.__doc__)
        self.assertGreater(len(ShapExplainer.__doc__), 100)

    def test_init_docstring_exists(self):
        """Test that __init__ has docstring."""
        self.assertIsNotNone(ShapExplainer.__init__.__doc__)

    def test_attribute_docstring_exists(self):
        """Test that attribute method has docstring."""
        self.assertIsNotNone(ShapExplainer.attribute.__doc__)

    def test_public_methods_have_docstrings(self):
        """Test that all public methods have docstrings."""
        public_methods = [
            method for method in dir(ShapExplainer)
            if not method.startswith('_') and callable(getattr(ShapExplainer, method))
        ]
        
        for method_name in public_methods:
            method = getattr(ShapExplainer, method_name)
            if method_name not in ['train', 'eval', 'parameters']:  # Inherited methods
                self.assertIsNotNone(
                    method.__doc__,
                    f"Method {method_name} missing docstring"
                )


if __name__ == "__main__":
    unittest.main()
