"""Synthetic CPU tests for the SAC-GRU reinforcement learning model."""

import unittest

import torch

from pyhealth.models.sac_gru import SACGRU, ActorNetwork, QNetwork


class TestSACGRU(unittest.TestCase):
    """Test state handling, action selection, losses, and training updates."""

    def setUp(self):
        torch.manual_seed(1)
        # Set uo smaller networks and use smaller synthetic data for fast computation
        self.model = SACGRU(hidden_size=8, num_layers=1, device="cpu")
        self.state = torch.randn(2, 48, 2)
        self.next_state = torch.randn(2, 48, 2)
        self.action = torch.tensor([[0.2], [0.7]])
        self.reward = torch.tensor([[-2.0], [-4.0]])
        self.done = torch.tensor([[0.0], [1.0]])

    def test_model_initialization(self):
        self.assertEqual(self.model.device, torch.device("cpu"))
        self.assertEqual(self.model.discount_factor, 0.99)
        self.assertAlmostEqual(self.model.entropy_alpha.item(), 1.0)

        value_network_params = list(self.model.value.parameters())
        target_value_network_params = list(self.model.target_value.parameters())

        self.assertEqual(len(value_network_params), len(target_value_network_params))

        for i in range(len(value_network_params)):
            torch.testing.assert_close(
                value_network_params[i], target_value_network_params[i]
            )
            self.assertTrue(value_network_params[i].requires_grad)
            self.assertFalse(target_value_network_params[i].requires_grad)
            self.assertNotEqual(
                value_network_params[i].data_ptr(),
                target_value_network_params[i].data_ptr(),
            )

    def test_prepare_state(self):
        # Flattened observations contain 48 glucose values followed by
        # 48 insulin values, not interleaved channels.
        flat_incoming_data = torch.arange(96, dtype=torch.float32)
        expected = torch.stack(
            (flat_incoming_data[:48], flat_incoming_data[48:]), dim=1
        )
        torch.testing.assert_close(
            self.model.prepare_state(flat_incoming_data.tolist()), expected.unsqueeze(0)
        )
        torch.testing.assert_close(
            self.model.prepare_state(
                torch.stack((flat_incoming_data, flat_incoming_data))
            ),
            expected.unsqueeze(0).repeat(2, 1, 1),
        )
        torch.testing.assert_close(
            self.model.prepare_state(expected), expected.unsqueeze(0)
        )
        torch.testing.assert_close(self.model.prepare_state(self.state), self.state)

    def test_invalid_state(self):
        invalid_shapes = [(95,), (2, 95), (2, 47, 2), (2, 48, 3), (2, 1, 48, 2)]
        for shape in invalid_shapes:
            with (
                self.subTest(shape=shape),
                self.assertRaisesRegex(ValueError, "Invalid state shape"),
            ):
                self.model.prepare_state(torch.zeros(shape))

    def test_forward(self):
        output = self.model(state=self.state)
        self.assertEqual(set(output), {"action_mean", "action_std", "action_log_std"})
        for value in output.values():
            self.assertEqual(value.shape, (2, 1))
            self.assertTrue(torch.isfinite(value).all())
        self.assertTrue((output["action_std"] > 0).all())
        torch.testing.assert_close(output["action_std"], output["action_log_std"].exp())

    def test_actor_log_std_clamping(self):
        actor = ActorNetwork(hidden_size=8, num_layers=1)

        with torch.no_grad():
            actor.fc_log_std.weight.zero_()

            actor.fc_log_std.bias.fill_(100.0)
            _, _, log_std = actor(self.state)
            self.assertTrue((log_std == 2.0).all())

            actor.fc_log_std.bias.fill_(-100.0)
            _, _, log_std = actor(self.state)
            self.assertTrue((log_std == -20.0).all())

    def test_select_action(self):
        deterministic_action = self.model.select_action(self.state, deterministic=True)

        stochastic_action = self.model.select_action(self.state, deterministic=False)

        for action in [deterministic_action, stochastic_action]:
            self.assertEqual(action.shape, (2, 1))
            self.assertTrue(torch.isfinite(action).all())
            self.assertTrue((action >= -1).all())
            self.assertTrue((action <= 1).all())
            self.assertFalse(action.requires_grad)

        expected_action = self.model(state=self.state)["action_mean"].tanh()

        torch.testing.assert_close(deterministic_action, expected_action)

        torch.testing.assert_close(
            deterministic_action,
            self.model.select_action(self.state, deterministic=True),
        )

    def test_actor_sampling(self):
        sample = self.model.actor.sample_action(self.state, return_all=True)
        self.assertEqual(len(sample), 5)
        action, log_prob, mean, log_std, z = sample
        for value in sample:
            self.assertEqual(value.shape, (2, 1))
            self.assertTrue(torch.isfinite(value).all())
        torch.testing.assert_close(action, z.tanh())
        expected = torch.distributions.Normal(mean, log_std.exp()).log_prob(z)
        expected = (expected - torch.log(1 - action.square() + 1e-6)).sum(
            dim=1, keepdim=True
        )
        torch.testing.assert_close(log_prob, expected)
        action, log_prob = self.model.actor.sample_action(self.state)
        self.assertEqual(action.shape, (2, 1))
        self.assertEqual(log_prob.shape, (2, 1))

    def test_q_network_shapes(self):
        q = QNetwork(hidden_size=8, num_layers=1)
        self.assertEqual(q(self.state, self.action).shape, (2, 1))
        for bad_state in (torch.zeros(2, 96), torch.zeros(2, 48, 3)):
            with self.assertRaisesRegex(ValueError, "Expected state shape"):
                q(bad_state, self.action)
        with self.assertRaisesRegex(ValueError, "Expected action shape"):
            q(self.state, torch.zeros(2))

    def test_q_loss(self):
        loss = self.model.q_network_loss(
            self.state, self.action, self.reward, self.next_state, self.done
        )
        with torch.no_grad():
            q = self.model.q(self.state, self.action)
            next_value = self.model.target_value(self.next_state)
            target = self.reward.clone()
            # Only the non-terminal transition is bootstrapped.
            target[0] += self.model.discount_factor * next_value[0]
            expected = torch.nn.functional.smooth_l1_loss(q, target)
        torch.testing.assert_close(loss, expected)

    def test_value_loss(self):
        loss = self.model.value_network_loss(self.state)
        self.assertTrue(torch.isfinite(loss))
        action, log_prob = self.model.actor.sample_action(self.state)
        q_pred = self.model.q(self.state, action)
        loss = self.model.value_network_loss(self.state, log_prob, q_pred)
        expected = torch.nn.functional.smooth_l1_loss(
            self.model.value(self.state),
            q_pred.detach() - self.model.entropy_alpha * log_prob.detach(),
        )
        torch.testing.assert_close(loss, expected)
        for kwargs in ({"log_prob": log_prob}, {"q_pred_actor": q_pred}):
            with self.assertRaisesRegex(ValueError, "Provide both"):
                self.model.value_network_loss(self.state, **kwargs)

    def test_actor_loss(self):
        self.assertTrue(torch.isfinite(self.model.actor_network_loss(self.state)))
        sample = self.model.actor.sample_action(self.state, return_all=True)
        q_pred = self.model.q_pred_for_actor(self.state, sample[0])
        loss = self.model.actor_network_loss(self.state, sample, q_pred)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(
            torch.isfinite(self.model.actor_network_loss(self.state, sample))
        )
        with self.assertRaisesRegex(ValueError, "policy_sample must be provided"):
            self.model.actor_network_loss(
                self.state,
                q_pred_actor=torch.zeros(2, 1),
            )

    def test_alpha_loss(self):
        with torch.no_grad():
            self.model.log_alpha.fill_(0.5)

        log_prob = torch.tensor([[-2.0], [-4.0]])

        loss = self.model.alpha_loss(self.state, log_prob=log_prob)

        self.assertAlmostEqual(loss.item(), 2.0, places=6)

        # Verify the path where log_prob is not provided.
        loss = self.model.alpha_loss(self.state)

        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(loss.requires_grad)

    def test_target_value_update(self):
        self.model.target_value_tau = 0.1

        with torch.no_grad():
            for param in self.model.value.parameters():
                param.fill_(3.0)

            for param in self.model.target_value.parameters():
                param.fill_(1.0)

        self.model.update_target_value_network()

        for param in self.model.target_value.parameters():
            self.assertTrue(torch.allclose(param, torch.full_like(param, 1.2)))

        for param in self.model.value.parameters():
            self.assertTrue((param == 3.0).all())

    def test_training_step(self):
        networks = [
            self.model.actor,
            self.model.q,
            self.model.value,
            self.model.target_value,
        ]

        # Save parameters before training.
        old_params = [
            [p.detach().clone() for p in network.parameters()] for network in networks
        ]

        old_log_alpha = self.model.log_alpha.detach().clone()

        losses = self.model.training_step(
            self.state,
            self.action,
            self.reward,
            self.next_state,
            self.done,
        )

        # Check returned losses.
        self.assertEqual(
            set(losses.keys()),
            {"q_loss", "value_loss", "actor_loss", "alpha_loss", "alpha"},
        )

        for loss in losses.values():
            self.assertTrue(torch.isfinite(torch.tensor(loss)))

        # Verify that each network has updated.
        for i in range(len(networks)):
            new_params = list(networks[i].parameters())

            changed = any(
                not torch.equal(old_params[i][j], new_params[j])
                for j in range(len(new_params))
            )

            self.assertTrue(changed)

        # Verify entropy temperature update.
        self.assertFalse(torch.equal(old_log_alpha, self.model.log_alpha))
