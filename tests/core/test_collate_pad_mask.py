"""Collators emit {field}__pad_mask for legacy tuple fields."""

import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.datasets.collate import collate_temporal, pad_stack
from pyhealth.datasets.utils import PAD_MASK_SUFFIX, collate_fn_dict_with_padding
from pyhealth.models import StageNet


class TestCollatePadMask(unittest.TestCase):
    def test_temporal_collator_marks_time_padding(self):
        batch = [
            {"labs": {"value": torch.ones(3, 2), "time": torch.tensor([0.0, 1.0, 2.0])}},
            {"labs": {"value": torch.ones(1, 2), "time": torch.tensor([0.0])}},
        ]
        out = collate_temporal(batch)
        self.assertEqual(out["labs"]["value"].shape, (2, 3, 2))
        self.assertEqual(
            out["labs"]["pad_mask"].tolist(),
            [[True, True, True], [True, False, False]],
        )

    def test_dict_collator_emits_suffix_mask(self):
        batch = [
            {"notes": (torch.ones(3, 4, dtype=torch.long), torch.ones(3, 4))},
            {"notes": (torch.ones(1, 4, dtype=torch.long), torch.ones(1, 4))},
        ]
        collated = collate_fn_dict_with_padding(batch)
        self.assertEqual(tuple(collated["notes"][1].shape), (2, 3, 4))
        self.assertEqual(
            collated[f"notes{PAD_MASK_SUFFIX}"].tolist(),
            [[True, True, True], [True, False, False]],
        )

    def test_equal_shapes_emit_no_mask(self):
        batch = [
            {"labs": (torch.tensor([0.0, 1.0]), torch.ones(2, 2))},
            {"labs": (torch.tensor([0.0, 2.0]), torch.ones(2, 2))},
        ]
        collated = collate_fn_dict_with_padding(batch)
        self.assertNotIn(f"labs{PAD_MASK_SUFFIX}", collated)

    def test_collator_keys_skip_padding_and_mask(self):
        batch = [{"x": torch.tensor([1, 2])}, {"x": torch.tensor([3])}]
        out = collate_fn_dict_with_padding(batch, collators={"x": len})
        self.assertEqual(out["x"], 2)
        self.assertNotIn(f"x{PAD_MASK_SUFFIX}", out)

    def test_all_empty_pair_keeps_one_padded_step(self):
        batch = [{"labs": (torch.zeros(0), torch.zeros(0, 3))} for _ in range(2)]
        out = collate_fn_dict_with_padding(batch)
        time, value = out["labs"]
        self.assertEqual(tuple(time.shape), (2, 1))
        self.assertEqual(tuple(value.shape), (2, 1, 3))
        self.assertEqual(value.abs().sum().item(), 0.0)
        self.assertEqual(out[f"labs{PAD_MASK_SUFFIX}"].tolist(), [[False], [False]])

    def test_missing_time_is_dropped(self):
        no_time = [{"x": (None, torch.ones(2))}, {"x": (None, torch.ones(1))}]
        time, value = collate_fn_dict_with_padding(no_time)["x"]
        self.assertIsNone(time)
        self.assertEqual(value.tolist(), [[1.0, 1.0], [1.0, 0.0]])

        partial = [{"x": (torch.zeros(1), torch.ones(1))}, {"x": (None, torch.ones(1))}]
        time, value = collate_fn_dict_with_padding(partial)["x"]
        self.assertIsNone(time)
        self.assertEqual(tuple(value.shape), (2, 1))

    def test_scalar_and_non_tensor_positions(self):
        batch = [
            {"x": (torch.tensor(1.0), "note")},
            {"x": (torch.tensor(2.0), "note")},
        ]
        out = collate_fn_dict_with_padding(batch)
        self.assertEqual(out["x"][0].tolist(), [1.0, 2.0])
        self.assertEqual(out["x"][1], ["note", "note"])
        self.assertNotIn(f"x{PAD_MASK_SUFFIX}", out)

    def test_plain_tensors_pad_every_dimension(self):
        batch = [{"x": torch.ones(1, 3)}, {"x": torch.ones(2, 2)}]
        out = collate_fn_dict_with_padding(batch)
        self.assertEqual(tuple(out["x"].shape), (2, 2, 3))
        self.assertEqual(out["x"].sum(dim=(1, 2)).tolist(), [3.0, 4.0])

    def test_pad_stack_rejects_mixed_ranks(self):
        with self.assertRaisesRegex(ValueError, "differing rank"):
            pad_stack([torch.ones(1), torch.ones(1, 1)])


class TestStageNetAllEmptyBatch(unittest.TestCase):
    """A batch in which no sample has events must still run forward."""

    @staticmethod
    def _dataset():
        full = {
            "codes": ([0.0, 1.0], ["a", "b"]),
            "visits": ([0.0, 1.0], [["a", "b"], ["c"]]),
            "labs": ([0.0, 1.0], [[1.0, 2.0], [3.0, 4.0]]),
        }
        empty = {field: ([], []) for field in full}
        rows = [full, full, empty, empty]
        return create_sample_dataset(
            samples=[
                {"patient_id": f"p{i}", "visit_id": f"v{i}", "label": i % 2, **row}
                for i, row in enumerate(rows)
            ],
            input_schema={
                "codes": "stagenet",
                "visits": "stagenet",
                "labs": "stagenet_tensor",
            },
            output_schema={"label": "binary"},
            dataset_name="empty_stagenet",
        )

    def test_forward_and_backward(self):
        dataset = self._dataset()
        model = StageNet(dataset=dataset, embedding_dim=8, chunk_size=4, levels=2)
        batches = list(get_dataloader(dataset, batch_size=2, shuffle=False))
        self.assertEqual(
            batches[1][f"codes{PAD_MASK_SUFFIX}"].tolist(), [[False], [False]]
        )
        for batch in batches:
            out = model(**batch)
            self.assertTrue(torch.isfinite(out["logit"]).all())
            out["loss"].backward()

    def test_single_empty_sample(self):
        dataset = self._dataset()
        model = StageNet(dataset=dataset, embedding_dim=8, chunk_size=4, levels=2)
        model.eval()
        empty = list(get_dataloader(dataset, batch_size=1, shuffle=False))[-1]
        self.assertTrue(torch.isfinite(model(**empty)["y_prob"]).all())


if __name__ == "__main__":
    unittest.main()
