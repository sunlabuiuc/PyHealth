"""Unit tests for surgical aggregation (synthetic data only, no downloads)."""

import os
import unittest

import torch

from pyhealth.datasets import ChestXray14Dataset, create_sample_dataset, get_dataloader
from pyhealth.models import SurgicalAggregationModel
from pyhealth.models.surgical_aggregation import (
    aggregate_state_dicts,
    average_heads,
    average_state_dicts,
    build_owned_mask,
    masked_bce_with_logits,
    surgical_aggregate,
)
from pyhealth.processors import MultiLabelProcessor

IMAGE_PATH = os.path.join(
    os.path.dirname(__file__), "../../test-resources/core/cameraman.tif"
)
CLASSES = list(ChestXray14Dataset.classes)


class TestAggregationFunctions(unittest.TestCase):
    """Pure tensor tests of the aggregation and the masked loss."""

    def setUp(self):
        torch.manual_seed(0)
        self.w = [torch.randn(4, 5) for _ in range(3)]
        self.b = [torch.randn(4) for _ in range(3)]
        self.owned = torch.tensor(
            [
                [True, True, True, False],
                [True, True, False, False],
                [True, False, False, True],
            ]
        )

    def test_class_is_averaged_over_owners_only(self):
        agg_w, agg_b = surgical_aggregate(self.w, self.b, self.owned)
        torch.testing.assert_close(agg_w[0], sum(w[0] for w in self.w) / 3)
        torch.testing.assert_close(agg_w[1], (self.w[0][1] + self.w[1][1]) / 2)
        torch.testing.assert_close(agg_b[1], (self.b[0][1] + self.b[1][1]) / 2)

    def test_unique_class_keeps_its_owner_parameters(self):
        agg_w, agg_b = surgical_aggregate(self.w, self.b, self.owned)
        torch.testing.assert_close(agg_w[2], self.w[0][2])
        torch.testing.assert_close(agg_b[2], self.b[0][2])
        torch.testing.assert_close(agg_w[3], self.w[2][3])
        torch.testing.assert_close(agg_b[3], self.b[2][3])

    def test_non_owner_values_are_ignored(self):
        """Changing a non-owner's row must not change the aggregate."""
        base_w, base_b = surgical_aggregate(self.w, self.b, self.owned)
        w2 = [w.clone() for w in self.w]
        b2 = [b.clone() for b in self.b]
        w2[1][2] += 100.0
        b2[2][1] -= 100.0
        new_w, new_b = surgical_aggregate(w2, b2, self.owned)
        torch.testing.assert_close(new_w, base_w)
        torch.testing.assert_close(new_b, base_b)

    def test_all_owned_equals_plain_mean(self):
        """With every class shared, all three methods coincide (the s=14 case)."""
        owned = torch.ones(3, 4, dtype=torch.bool)
        s_w, s_b = surgical_aggregate(self.w, self.b, owned)
        m_w, m_b = average_heads(self.w, self.b)
        torch.testing.assert_close(s_w, m_w)
        torch.testing.assert_close(s_b, m_b)
        torch.testing.assert_close(m_w, torch.stack(self.w).mean(0))

    def test_plain_mean_dilutes_a_class_with_few_owners(self):
        """The partial-loss head mean scales a class's update by owners / clients."""
        init = torch.zeros(2, 1)
        trained = torch.ones(2, 1)
        owned = torch.tensor([[True, True], [False, True]])
        ws = [trained, init]
        bs = [torch.ones(2), torch.zeros(2)]
        s_w, _ = surgical_aggregate(ws, bs, owned)
        m_w, _ = average_heads(ws, bs)
        self.assertEqual(s_w[0].item(), 1.0)
        self.assertEqual(m_w[0].item(), 0.5)

    def test_weights_are_renormalized_over_owners(self):
        weights = [1.0, 3.0, 100.0]
        agg_w, _ = surgical_aggregate(self.w, self.b, self.owned, weights)
        expected = (1.0 * self.w[0][1] + 3.0 * self.w[1][1]) / 4.0
        torch.testing.assert_close(agg_w[1], expected)
        full = (1.0 * self.w[0][0] + 3.0 * self.w[1][0] + 100.0 * self.w[2][0]) / 104.0
        torch.testing.assert_close(agg_w[0], full)
        uniform, _ = surgical_aggregate(self.w, self.b, self.owned)
        equal, _ = surgical_aggregate(self.w, self.b, self.owned, [2.0, 2.0, 2.0])
        torch.testing.assert_close(equal, uniform)

    def test_client_order_invariance(self):
        base_w, base_b = surgical_aggregate(self.w, self.b, self.owned)
        perm = [2, 0, 1]
        new_w, new_b = surgical_aggregate(
            [self.w[i] for i in perm],
            [self.b[i] for i in perm],
            self.owned[perm],
        )
        torch.testing.assert_close(new_w, base_w)
        torch.testing.assert_close(new_b, base_b)

    def test_class_order_is_carried_by_the_mask(self):
        """Permuting classes in the heads and the mask permutes the output."""
        base_w, _ = surgical_aggregate(self.w, self.b, self.owned)
        perm = [3, 1, 0, 2]
        new_w, _ = surgical_aggregate(
            [w[perm] for w in self.w], [b[perm] for b in self.b], self.owned[:, perm]
        )
        torch.testing.assert_close(new_w, base_w[perm])

    def test_invalid_inputs(self):
        no_owner = self.owned.clone()
        no_owner[:, 3] = False
        with self.assertRaises(ValueError):
            surgical_aggregate(self.w, self.b, no_owner)
        with self.assertRaises(ValueError):
            surgical_aggregate(self.w, self.b, self.owned[:2])
        with self.assertRaises(ValueError):
            surgical_aggregate(self.w, self.b, self.owned[:, :3])
        with self.assertRaises(ValueError):
            surgical_aggregate(self.w, self.b, self.owned, [1.0, 1.0])
        with self.assertRaises(ValueError):
            surgical_aggregate(self.w, self.b, self.owned, [-1.0, 1.0, 1.0])
        with self.assertRaises(ValueError):
            surgical_aggregate(self.w, self.b, self.owned, [1.0, 1.0, 0.0])
        with self.assertRaises(ValueError):
            average_heads([], [])

    def test_build_owned_mask(self):
        owned = build_owned_mask(["a", "b", "c"], [["a", "b"], ["c", "b"]])
        expected = torch.tensor([[True, True, False], [False, True, True]])
        self.assertTrue(torch.equal(owned, expected))
        with self.assertRaises(ValueError):
            build_owned_mask(["a", "b"], [["a", "z"]])
        with self.assertRaises(ValueError):
            build_owned_mask(["a", "b"], [["a"]])
        with self.assertRaises(ValueError):
            build_owned_mask(["a", "a"], [["a"]])

    def test_average_state_dicts_handles_batch_norm_buffers(self):
        s1 = {
            "w": torch.zeros(2),
            "bn.running_mean": torch.zeros(2),
            "bn.num_batches_tracked": torch.tensor(3),
        }
        s2 = {
            "w": torch.ones(2) * 2,
            "bn.running_mean": torch.ones(2) * 4,
            "bn.num_batches_tracked": torch.tensor(7),
        }
        avg = average_state_dicts([s1, s2])
        torch.testing.assert_close(avg["w"], torch.ones(2))
        torch.testing.assert_close(avg["bn.running_mean"], torch.ones(2) * 2)
        self.assertEqual(avg["bn.num_batches_tracked"].item(), 7)
        self.assertEqual(avg["bn.num_batches_tracked"].dtype, torch.int64)
        weighted = average_state_dicts([s1, s2], weights=[3.0, 1.0])
        torch.testing.assert_close(weighted["w"], torch.ones(2) * 0.5)
        torch.testing.assert_close(s1["w"], torch.zeros(2))

    def test_aggregate_state_dicts_methods(self):
        states = [
            {
                "b.x": torch.zeros(1),
                "fc.weight": self.w[i][:, :1] * 0 + i,
                "fc.bias": torch.full((4,), float(i)),
            }
            for i in range(3)
        ]
        surgical = aggregate_state_dicts(states, self.owned, "fc", "surgical")
        partial = aggregate_state_dicts(states, self.owned, "fc", "partial_loss")
        vanilla = aggregate_state_dicts(states, self.owned, "fc", "vanilla")
        for out in (surgical, partial, vanilla):
            torch.testing.assert_close(out["b.x"], torch.zeros(1))
        self.assertEqual(surgical["fc.bias"][3].item(), 2.0)
        self.assertEqual(partial["fc.bias"][3].item(), 1.0)
        torch.testing.assert_close(partial["fc.bias"], vanilla["fc.bias"])
        with self.assertRaises(ValueError):
            aggregate_state_dicts(states, self.owned, "fc", "bogus")

    def test_masked_loss_ignores_unowned_entries(self):
        logits = torch.randn(3, 4, requires_grad=True)
        targets = torch.randint(0, 2, (3, 4)).float()
        owned = torch.tensor([True, False, True, False])
        loss = masked_bce_with_logits(logits, targets, owned)
        expected = torch.nn.functional.binary_cross_entropy_with_logits(
            logits[:, owned], targets[:, owned]
        )
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(torch.all(logits.grad[:, ~owned] == 0))
        self.assertTrue(torch.any(logits.grad[:, owned] != 0))

    def test_masked_loss_with_no_owned_class_is_zero(self):
        logits = torch.randn(2, 3, requires_grad=True)
        loss = masked_bce_with_logits(
            logits, torch.ones(2, 3), torch.zeros(3, dtype=torch.bool)
        )
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        self.assertTrue(torch.all(logits.grad == 0))


class TestSurgicalAggregationModel(unittest.TestCase):
    """The model on a tiny synthetic 14-class multilabel image dataset."""

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(0)
        label_sets = [
            ["cardiomegaly", "effusion"],
            ["hernia"],
            [],
            ["effusion", "pneumonia"],
        ]
        samples = [
            {
                "patient_id": f"p{i}",
                "visit_id": "v0",
                "image": IMAGE_PATH,
                "labels": labels,
            }
            for i, labels in enumerate(label_sets)
        ]
        cls.dataset = create_sample_dataset(
            samples=samples,
            input_schema={"image": "image"},
            output_schema={"labels": "multilabel"},
            output_processors={"labels": MultiLabelProcessor(labels=CLASSES)},
            dataset_name="surgical_test",
        )
        cls.batch = next(iter(get_dataloader(cls.dataset, batch_size=4, shuffle=False)))

    def _model(self, **kwargs):
        torch.manual_seed(1)
        return SurgicalAggregationModel(
            self.dataset, model_config={"weights": None}, **kwargs
        )

    def test_forward_outputs_and_class_order(self):
        model = self._model().eval()
        self.assertEqual(model.class_names, CLASSES)
        with torch.no_grad():
            out = model(**self.batch)
        self.assertEqual(set(out), {"loss", "y_prob", "y_true", "logit"})
        self.assertEqual(out["logit"].shape, (4, 14))
        self.assertEqual(out["y_true"].shape, (4, 14))
        torch.testing.assert_close(out["y_prob"], torch.sigmoid(out["logit"]))
        self.assertEqual(out["loss"].dim(), 0)

    def test_imagenet_normalization_is_applied(self):
        model = self._model().eval()
        x = self.batch["image"]
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        with torch.no_grad():
            expected = model.model((x.repeat(1, 3, 1, 1) - mean) / std)
            out = model(**self.batch)
        torch.testing.assert_close(out["logit"], expected)

    def test_embed_flag(self):
        model = self._model().eval()
        with torch.no_grad():
            out = model(**self.batch, embed=True)
        self.assertEqual(out["embed"].shape, (4, model.hidden_dim))

    def test_default_owns_every_class(self):
        self.assertTrue(self._model().owned.all())

    def test_owned_classes_validation(self):
        with self.assertRaises(ValueError):
            self._model(owned_classes=["not_a_class"])
        with self.assertRaises(ValueError):
            self._model(owned_classes=[])
        with self.assertRaises(ValueError):
            self._model(loss_mode="bogus")
        with self.assertRaises(ValueError):
            SurgicalAggregationModel(
                self.dataset, model_name="vit_b_16", model_config={"weights": None}
            )

    def test_masked_loss_gives_unowned_head_rows_zero_gradient(self):
        owned = ["cardiomegaly", "effusion", "pneumonia"]
        model = self._model(owned_classes=owned).train()
        model(**self.batch)["loss"].backward()
        weight = model.model.classifier.weight
        bias = model.model.classifier.bias
        own_idx = [CLASSES.index(c) for c in owned]
        other_idx = [i for i in range(14) if i not in own_idx]
        self.assertTrue(torch.all(weight.grad[other_idx] == 0))
        self.assertTrue(torch.all(bias.grad[other_idx] == 0))
        self.assertTrue(torch.any(weight.grad[own_idx] != 0))

    def test_vanilla_loss_treats_unowned_labels_as_negative(self):
        """Vanilla FL trains unowned rows (towards negative); masked FL does not."""
        owned = ["cardiomegaly", "effusion"]
        model = self._model(owned_classes=owned, loss_mode="vanilla").train()
        out = model(**self.batch)
        out["loss"].backward()
        hernia = CLASSES.index("hernia")
        self.assertTrue(torch.any(model.model.classifier.weight.grad[hernia] != 0))
        logits = out["logit"].detach()
        targets = out["y_true"] * model.owned.float()
        expected = torch.nn.functional.binary_cross_entropy_with_logits(logits, targets)
        torch.testing.assert_close(out["loss"].detach(), expected)

    def test_all_owned_masked_and_vanilla_losses_coincide(self):
        masked = self._model(loss_mode="masked").eval()
        vanilla = self._model(loss_mode="vanilla").eval()
        with torch.no_grad():
            a = masked(**self.batch)["loss"]
            b = vanilla(**self.batch)["loss"]
        torch.testing.assert_close(a, b)

    def test_aggregate_across_client_models(self):
        a = self._model(owned_classes=["cardiomegaly", "effusion", "hernia"])
        b = self._model(
            owned_classes=[c for c in CLASSES if c not in ("cardiomegaly", "hernia")]
        )
        with torch.no_grad():
            for p in a.parameters():
                p.add_(1.0)
            for p in b.parameters():
                p.sub_(1.0)
        wa, ba = a.get_head()
        wb, bb = b.get_head()
        state = SurgicalAggregationModel.aggregate([a, b], method="surgical")
        key_w, key_b = "model.classifier.weight", "model.classifier.bias"
        i = CLASSES.index
        torch.testing.assert_close(
            state[key_w][i("effusion")], (wa[i("effusion")] + wb[i("effusion")]) / 2
        )
        torch.testing.assert_close(state[key_w][i("hernia")], wa[i("hernia")])
        torch.testing.assert_close(state[key_b][i("pneumonia")], bb[i("pneumonia")])
        k = "model.features.conv0.weight"
        torch.testing.assert_close(
            state[k], (a.state_dict()[k] + b.state_dict()[k]) / 2
        )
        mean_state = SurgicalAggregationModel.aggregate([a, b], method="partial_loss")
        torch.testing.assert_close(mean_state[key_b], (ba + bb) / 2)
        self.assertNotIn("owned", state)

    def test_forward_from_embedding_matches_forward(self):
        model = self._model(owned_classes=["cardiomegaly", "effusion"]).eval()
        with torch.no_grad():
            full = model(**self.batch)
            embed = model(**self.batch, embed=True)["embed"]
            out = model.forward_from_embedding(embed, **self.batch)
        self.assertEqual(set(out), {"loss", "y_prob", "y_true", "logit"})
        torch.testing.assert_close(out["logit"], full["logit"])
        torch.testing.assert_close(out["loss"], full["loss"])
        expected = masked_bce_with_logits(out["logit"], out["y_true"], model.owned)
        torch.testing.assert_close(out["loss"], expected)

    def test_loading_the_global_state_keeps_client_ownership(self):
        a = self._model(owned_classes=["cardiomegaly"])
        b = self._model(owned_classes=[c for c in CLASSES if c != "cardiomegaly"])
        owned_before = a.owned.clone()
        state = SurgicalAggregationModel.aggregate([a, b])
        a.load_state_dict(state, strict=False)
        self.assertTrue(torch.equal(a.owned, owned_before))
        self.assertEqual(a.get_head()[0].shape, (14, a.hidden_dim))

    def test_all_methods_agree_when_all_classes_are_shared(self):
        """H1 sanity check, s=14: the three aggregation rules give the same model."""
        a = self._model()
        b = self._model()
        with torch.no_grad():
            for p in b.parameters():
                p.add_(0.5)
        results = [
            SurgicalAggregationModel.aggregate([a, b], method=m)
            for m in ("surgical", "partial_loss", "vanilla")
        ]
        for other in results[1:]:
            for key in results[0]:
                torch.testing.assert_close(results[0][key], other[key])


if __name__ == "__main__":
    unittest.main()
