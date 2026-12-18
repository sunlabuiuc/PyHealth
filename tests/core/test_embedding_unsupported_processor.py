"""EmbeddingModel must fail fast on processors it cannot embed (#865).

Previously an unsupported processor only printed a warning, the field was
passed through unembedded, and training failed later with a cryptic
shape/type error. Processors that are intentionally not embedded (raw,
ignore, modality-specific, nested multi-hot) must keep passing through.
"""

import unittest
from datetime import datetime, timedelta

from pyhealth.datasets import create_sample_dataset
from pyhealth.models import EmbeddingModel, MLP
from pyhealth.processors import IgnoreProcessor, ImageProcessor

_T0 = datetime(2020, 1, 1)  # noqa: DTZ001 - PyHealth timestamps are naive


def _samples(values):
    return [
        {"patient_id": f"p{i}", "x": value, "label": i % 2}
        for i, value in enumerate(values)
    ]


def _dataset(values, schema="text"):
    return create_sample_dataset(
        _samples(values),
        {"x": schema},
        {"label": "binary"},
        dataset_name=f"test_embedding_unsupported_{schema}",
    )


class TestUnsupportedProcessorRaises(unittest.TestCase):
    def test_text_processor_raises_at_construction(self):
        dataset = _dataset(["a b c"] * 4, schema="text")
        with self.assertRaises(ValueError) as ctx:
            EmbeddingModel(dataset, embedding_dim=8)
        message = str(ctx.exception)
        # The message names the field and processor and points at the fix.
        self.assertIn("'x'", message)
        self.assertIn("TextProcessor", message)
        self.assertIn("RawProcessor", message)

    def test_tuple_time_text_without_tokenizer_raises(self):
        values = [(["note a", "note b"], [0.0, 1.0])] * 4
        dataset = _dataset(values, schema="tuple_time_text")
        with self.assertRaisesRegex(ValueError, "TupleTimeTextProcessor"):
            EmbeddingModel(dataset, embedding_dim=8)

    def test_temporal_timeseries_raises(self):
        values = [
            (
                [_T0 + timedelta(hours=k) for k in range(2)],
                [[0.0, 1.0], [1.0, 1.0]],
            )
        ] * 4
        dataset = _dataset(values, schema="temporal_timeseries")
        with self.assertRaisesRegex(ValueError, "TemporalTimeseriesProcessor"):
            EmbeddingModel(dataset, embedding_dim=8)

    def test_mlp_with_text_field_fails_at_construction(self):
        # The user-facing symptom from #865: pairing an incompatible
        # processor with a general model used to fail deep in forward().
        dataset = _dataset(["a b c"] * 4, schema="text")
        with self.assertRaisesRegex(ValueError, "TextProcessor"):
            MLP(dataset, embedding_dim=8, hidden_dim=16)


class TestPassthroughProcessorsStillConstruct(unittest.TestCase):
    def test_raw_processor_passes_through(self):
        dataset = _dataset([["a", "b"]] * 4, schema="raw")
        model = EmbeddingModel(dataset, embedding_dim=8)
        self.assertNotIn("x", model.embedding_layers)

    def test_ignore_processor_passes_through(self):
        samples = [
            {"patient_id": f"p{i}", "x": i, "y": [1.0, 2.0], "label": i % 2}
            for i in range(4)
        ]
        dataset = create_sample_dataset(
            samples,
            {"x": "ignore", "y": "tensor"},
            {"label": "binary"},
            dataset_name="test_embedding_unsupported_ignore",
        )
        # create_sample_dataset drops ignored fields from input_processors;
        # EmbeddingModel must construct either way.
        dataset.input_processors["x"] = IgnoreProcessor()
        model = EmbeddingModel(dataset, embedding_dim=8)
        self.assertNotIn("x", model.embedding_layers)
        self.assertIn("y", model.embedding_layers)

    def test_nested_multihot_passes_through(self):
        # ConCare/GRASP consume nested multi-hot at vocabulary width (see
        # the processor compatibility table), so no layer is built for it.
        dataset = _dataset([[["a", "b"], ["c"]]] * 4, schema="nested_multihot")
        model = EmbeddingModel(dataset, embedding_dim=8)
        self.assertNotIn("x", model.embedding_layers)

    def test_image_processor_passes_through(self):
        # CNN builds an EmbeddingModel over image datasets and reads the
        # (passed-through) image tensors itself.
        dataset = _dataset([[1.0, 2.0]] * 4, schema="tensor")
        dataset.input_processors["x"] = ImageProcessor()
        model = EmbeddingModel(dataset, embedding_dim=8)
        self.assertNotIn("x", model.embedding_layers)


if __name__ == "__main__":
    unittest.main()
