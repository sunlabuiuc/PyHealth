"""Recurrent soft actor-critic for simulated closed-loop glucose control.

Contributed by Joyeeta Sharma (jsharma66@gatech.edu) and Sushmit Mallik (smallik3@gatech.edu).
Reproduction of Fox et al. (2020), Deep Reinforcement Learning for
Closed-Loop Blood Glucose Control.
https://proceedings.mlr.press/v126/fox20a.html
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import torch
from numpy.typing import ArrayLike
from torch import nn
from torch.distributions import Normal

from .base_model import BaseModel

if TYPE_CHECKING:
    from pyhealth.datasets import SampleDataset

LOG_SIG_MAX = 2
LOG_SIG_MIN = -20
LOG_PROB_EPSILON = 1e-6


class GRU(nn.Module):
    """Encode a sequence using its final GRU output.

    Args:
        input_size: Number of input features per time step.
        hidden_size: Number of hidden units per GRU layer.
        num_layers: Number of stacked GRU layers.

    Examples:
        >>> import torch
        >>> from pyhealth.models.sac_gru import GRU
        >>> encoder = GRU(hidden_size=8, num_layers=1)
        >>> encoder(torch.zeros(2, 48, 2)).shape
        torch.Size([2, 8])
    """

    def __init__(
        self, input_size: int = 2, hidden_size: int = 128, num_layers: int = 2
    ) -> None:
        super().__init__()

        self.gru = nn.GRU(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return final hidden output of shape (batch, hidden_size)."""
        x, _ = self.gru(x)
        x = x[:, -1, :]

        return x


class ValueNetwork(nn.Module):
    """Estimate the state value from a recurrent observation.

    Args:
        input_size: Number of state features per time step.
        hidden_size: Number of hidden units per GRU layer.
        num_layers: Number of stacked GRU layers.
        output_size: Number of value outputs.

    Examples:
        >>> import torch
        >>> from pyhealth.models.sac_gru import ValueNetwork
        >>> network = ValueNetwork(hidden_size=8, num_layers=1)
        >>> network(torch.zeros(2, 48, 2)).shape
        torch.Size([2, 1])
    """

    def __init__(
        self,
        input_size: int = 2,
        hidden_size: int = 128,
        num_layers: int = 2,
        output_size: int = 1,
    ) -> None:
        super().__init__()
        self.gru = GRU(
            input_size=input_size, hidden_size=hidden_size, num_layers=num_layers
        )
        self.fc = nn.Linear(hidden_size, output_size)
        nn.init.uniform_(self.fc.weight, -0.003, 0.003)
        nn.init.uniform_(self.fc.bias, -0.003, 0.003)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return state values for a batch of recurrent observations."""
        x = self.gru(x)
        x = self.fc(x)

        return x


class QNetwork(nn.Module):
    """Estimate the value of a state-action pair.

    The scalar action is repeated across the time dimension and concatenated
    before the two state features at each time step.

    Args:
        input_size: GRU input width (three for two state features and one action).
        hidden_size: Number of hidden units per GRU layer.
        num_layers: Number of stacked GRU layers.
        output_size: Number of Q-value outputs.

    Examples:
        >>> import torch
        >>> from pyhealth.models.sac_gru import QNetwork
        >>> network = QNetwork(hidden_size=8, num_layers=1)
        >>> network(torch.zeros(2, 48, 2), torch.zeros(2, 1)).shape
        torch.Size([2, 1])
    """

    def __init__(
        self,
        input_size: int = 3,
        hidden_size: int = 128,
        num_layers: int = 2,
        output_size: int = 1,
    ) -> None:
        super().__init__()

        self.gru = GRU(
            input_size=input_size, hidden_size=hidden_size, num_layers=num_layers
        )

        self.fc = nn.Linear(hidden_size, output_size)
        nn.init.uniform_(self.fc.weight, -0.003, 0.003)
        nn.init.uniform_(self.fc.bias, -0.003, 0.003)

    def forward(self, x: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Return Q-values for states of shape (batch, time, 2).

        Actions must have shape (batch, 1). Invalid input shapes raise
        ValueError.
        """
        if x.ndim != 3 or x.shape[2] != 2:
            raise ValueError(
                f"Expected state shape (batch, time, 2), but received {x.shape}"
            )

        if action.shape != (x.shape[0], 1):
            raise ValueError(
                f"Expected action shape ({x.shape[0]}, 1), but received {action.shape}"
            )

        action = action.unsqueeze(1).repeat(1, x.shape[1], 1)
        x = torch.cat((action, x), dim=2)
        x = self.gru(x)
        x = self.fc(x)

        return x


class ActorNetwork(nn.Module):
    """Parameterize a Gaussian policy with a recurrent encoder.

    The log standard deviation is clamped before exponentiation. Sampled
    Gaussian actions are squashed by tanh into the interval [-1, 1].

    Args:
        input_size: Number of state features per time step.
        hidden_size: Number of hidden units per GRU layer.
        num_layers: Number of stacked GRU layers.
        output_size: Number of action dimensions.

    Examples:
        >>> import torch
        >>> from pyhealth.models.sac_gru import ActorNetwork
        >>> actor = ActorNetwork(hidden_size=8, num_layers=1)
        >>> action, log_prob = actor.sample_action(torch.zeros(2, 48, 2))
        >>> action.shape, log_prob.shape
        (torch.Size([2, 1]), torch.Size([2, 1]))
    """

    def __init__(
        self,
        input_size: int = 2,
        hidden_size: int = 128,
        num_layers: int = 2,
        output_size: int = 1,
    ) -> None:
        super().__init__()

        self.gru = GRU(
            input_size=input_size, hidden_size=hidden_size, num_layers=num_layers
        )
        self.fc_mean = nn.Linear(hidden_size, output_size)
        self.fc_log_std = nn.Linear(hidden_size, output_size)
        nn.init.uniform_(self.fc_mean.weight, -0.001, 0.001)
        nn.init.uniform_(self.fc_mean.bias, -0.001, 0.001)
        nn.init.uniform_(self.fc_log_std.weight, -0.001, 0.001)
        nn.init.uniform_(self.fc_log_std.bias, -0.001, 0.001)

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the Gaussian mean, standard deviation, and log standard deviation."""
        x = self.gru(x)
        mean = self.fc_mean(x)
        log_std = self.fc_log_std(x)
        log_std = torch.clamp(log_std, LOG_SIG_MIN, LOG_SIG_MAX)
        std = torch.exp(log_std)

        return mean, std, log_std

    def sample_action(
        self, x: torch.Tensor, return_all: bool = False
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        """Sample a reparameterized Gaussian action and correct its log probability.

        Args:
            x: State tensor of shape (batch, time, input_size).
            return_all: Also return the mean, log standard deviation and
                pre-tanh Gaussian sample when True.

        Returns:
            Squashed action and corrected log probability, followed by the
            three intermediate tensors if return_all is True.
        """
        mean, std, log_std = self.forward(x)
        gaussian_dist = Normal(loc=mean, scale=std)
        z = gaussian_dist.rsample()
        action = torch.tanh(z)

        # Log prob correction
        log_prob = gaussian_dist.log_prob(z)
        log_prob = log_prob - torch.log(1 - action**2 + LOG_PROB_EPSILON)
        log_prob = log_prob.sum(dim=1, keepdim=True)

        if return_all:
            return action, log_prob, mean, log_std, z

        return action, log_prob

    def sample_action_eval(self, x: torch.Tensor) -> torch.Tensor:
        """Return the deterministic action obtained by applying tanh to the mean."""
        mean, _, _ = self.forward(x)
        action = torch.tanh(mean)

        return action


class SACGRU(BaseModel):
    """Soft actor-critic with GRU encoders for glucose-control simulations.

    This reproduction of Fox et al. (2020) uses a Gaussian actor, a single
    Q-network, a value network, and a softly (slowly) updated target
    value network. The model learns an entropy temperature in addition
    to network parameters. Its observation is a four-hour history
    at five-minute intervals, with 48 glucose values followed by
    48 insulin values in flattened form.

    This model provides a custom reinforcement-learning training step rather
    than a supervised loss for the standard PyHealth trainer.

    Args:
        hidden_size: Number of hidden units per GRU layer.
        num_layers: Number of stacked GRU layers.
        target_value_tau: Soft target value update coefficient.
        discount_factor: Future reward discount factor.
        entropy_alpha: Initial positive entropy temperature.
        actor_loss_mean_reg_weight: Weight of the squared policy mean penalty.
        actor_loss_std_reg_weight: Weight of the squared log standard deviation
            penalty.
        actor_loss_pre_activation_weight: Weight of the squared pre-tanh sample
            penalty.
        actor_lr: Learning rate for the actor and entropy temperature.
        q_lr: Learning rate for the Q-network.
        value_lr: Learning rate for the value network.
        dataset: Optional PyHealth sample dataset passed to BaseModel.
        device: PyTorch device for the model parameters and observations.

    Examples:
        >>> import torch
        >>> from pyhealth.models.sac_gru import SACGRU
        >>> model = SACGRU(hidden_size=8, num_layers=1, device="cpu")
        >>> state = torch.zeros(2, 96)
        >>> model.select_action(state, deterministic=True).shape
        torch.Size([2, 1])
        >>> losses = model.training_step(
        ...     state=state,
        ...     action=torch.zeros(2, 1),
        ...     reward=-torch.ones(2, 1),
        ...     next_state=state,
        ...     done=torch.zeros(2, 1),
        ... )
        >>> sorted(losses)
        ['actor_loss', 'alpha', 'alpha_loss', 'q_loss', 'value_loss']

    References:
        Fox et al. (2020). Deep Reinforcement Learning for Closed-Loop Blood
        Glucose Control. Proceedings of Machine Learning Research, 126.
        https://proceedings.mlr.press/v126/fox20a.html
    """

    def __init__(
        self,
        hidden_size: int = 128,
        num_layers: int = 2,
        target_value_tau: float = 0.005,
        discount_factor: float = 0.99,
        entropy_alpha: float = 1.0,
        actor_loss_mean_reg_weight: float = 1e-3,
        actor_loss_std_reg_weight: float = 1e-3,
        actor_loss_pre_activation_weight: float = 0.0,
        actor_lr: float = 3e-4,
        q_lr: float = 3e-4,
        value_lr: float = 3e-4,
        dataset: SampleDataset | None = None,
        device: str | torch.device = "cpu",
    ) -> None:
        super().__init__(dataset=dataset)

        self.target_value_tau = target_value_tau
        self.discount_factor = discount_factor
        self.actor_loss_mean_reg_weight = actor_loss_mean_reg_weight
        self.actor_loss_std_reg_weight = actor_loss_std_reg_weight
        self.actor_loss_pre_activation_weight = actor_loss_pre_activation_weight
        self.target_entropy = -1.0
        self.log_alpha = nn.Parameter(
            torch.log(torch.tensor([entropy_alpha], dtype=torch.float32))
        )
        self.loss_function = nn.SmoothL1Loss()
        self.actor_lr = actor_lr
        self.q_lr = q_lr
        self.value_lr = value_lr

        self.actor = ActorNetwork(
            hidden_size=hidden_size,
            num_layers=num_layers,
        )
        self.q = QNetwork(
            hidden_size=hidden_size,
            num_layers=num_layers,
        )
        self.value = ValueNetwork(
            hidden_size=hidden_size,
            num_layers=num_layers,
        )

        self.target_value = copy.deepcopy(self.value)
        self.target_value.requires_grad_(False)

        self.to(device)

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(), lr=self.actor_lr
        )
        self.q_optimizer = torch.optim.Adam(self.q.parameters(), lr=self.q_lr)
        self.value_optimizer = torch.optim.Adam(
            self.value.parameters(), lr=self.value_lr
        )
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=self.actor_lr)

    def prepare_state(self, state: torch.Tensor | ArrayLike) -> torch.Tensor:
        """Convert observations to float32 tensors of shape (batch, 48, 2).

        Accepts shapes (96,), (batch, 96), (48, 2), or (batch, 48, 2).
        Flattened inputs store the two channels consecutively. Invalid
        shapes raise ValueError.
        """
        state = torch.as_tensor(state, dtype=torch.float32, device=self.device)

        # Single flattened observation: (96,)
        if state.ndim == 1:
            state = state.unsqueeze(0)

        # Batched flattened observations: (B, 96)
        if state.ndim == 2 and state.shape[-1] == 96:
            state = state.reshape(-1, 2, 48)
            state = state.transpose(1, 2)

        # Single recurrent observation: (48, 2)
        elif state.ndim == 2 and state.shape == (48, 2):
            state = state.unsqueeze(0)

        if state.ndim != 3 or state.shape[1:] != (48, 2):
            raise ValueError(f"Invalid state shape: {state.shape}")

        return state

    def forward(self, **kwargs: torch.Tensor | ArrayLike) -> dict[str, torch.Tensor]:
        """Return policy distribution parameters for the supplied state keyword.

        The result contains action_mean, action_std, and action_log_std.
        These are Gaussian parameters before tanh squashing.
        """
        state = self.prepare_state(kwargs["state"])

        mean, std, log_std = self.actor(state)

        return {"action_mean": mean, "action_std": std, "action_log_std": log_std}

    @torch.no_grad()
    def select_action(
        self, state: torch.Tensor | ArrayLike, deterministic: bool = False
    ) -> torch.Tensor:
        """Select a normalized policy action without tracking gradients.

        Args:
            state: Flattened or recurrent observation (single or batched).
            deterministic: Use tanh of the mean instead of stochastic sampling.

        Returns:
            Tensor of shape (batch, 1) with values in [-1, 1].
        """
        state = self.prepare_state(state)

        state = state.to(self.device)

        if deterministic:
            action = self.actor.sample_action_eval(state)
        else:
            action, _ = self.actor.sample_action(state)

        return action

    @torch.no_grad()
    def update_target_value_network(self) -> None:
        """Interpolate target parameters toward the current value network in place."""
        for target_value_params, value_params in zip(
            self.target_value.parameters(), self.value.parameters(), strict=True
        ):
            target_value_params.lerp_(value_params, self.target_value_tau)

    def q_network_loss(
        self,
        state: torch.Tensor,
        action: torch.Tensor,
        reward: torch.Tensor,
        next_state: torch.Tensor,
        done: torch.Tensor,
    ) -> torch.Tensor:
        """Compute the smooth L1 loss against the Bellman target.

        State tensors have shape (batch, 48, 2). Actions, rewards and
        terminal indicators have shape (batch, 1). Terminal transitions
        (done=1) do not bootstrap from the target value network.
        """
        q_pred = self.q(state, action)

        with torch.no_grad():
            target_value = self.target_value(next_state)
            y_q = reward + (1 - done) * self.discount_factor * target_value

        q_loss = self.loss_function(q_pred, y_q)

        return q_loss

    def value_network_loss(
        self,
        state: torch.Tensor,
        log_prob: torch.Tensor | None = None,
        q_pred_actor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute the smooth L1 loss against an entropy-adjusted Q-value.

        Provide both policy log probabilities and policy Q-values, or neither.
        If neither is provided, sample the policy internally. The target is
        computed without gradient tracking.
        """
        value_pred = self.value(state)

        with torch.no_grad():
            if log_prob is None and q_pred_actor is None:
                new_action, log_prob = self.actor.sample_action(state)
                q_pred_actor = self.q(state, new_action)
            elif log_prob is None or q_pred_actor is None:
                raise ValueError("Provide both log_prob and q_pred_actor, or neither.")

            y_value = q_pred_actor - (self.entropy_alpha * log_prob)

        value_loss = self.loss_function(value_pred, y_value)

        return value_loss

    def q_pred_for_actor(
        self, state: torch.Tensor, action: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate Q while allowing action gradients but freezing Q parameters.

        Q-network parameter gradients are re-enabled after the forward pass.
        """
        self.q.requires_grad_(False)

        try:
            q_pred_actor = self.q(state, action)
        finally:
            self.q.requires_grad_(True)

        return q_pred_actor

    def actor_network_loss(
        self,
        state: torch.Tensor,
        policy_sample: (
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
            | None
        ) = None,
        q_pred_actor: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute the entropy-regularized actor loss with optional penalties.

        The optional policy sample is the five-tensor output of
        ActorNetwork.sample_action(return_all=True). A precomputed Q-value
        must be accompanied by the corresponding policy sample.
        """
        if policy_sample is None:
            if q_pred_actor is not None:
                raise ValueError("policy_sample must be provided with q_pred_actor.")

            policy_sample = self.actor.sample_action(state, return_all=True)

        new_action, log_prob, mean, log_std, z = policy_sample

        if q_pred_actor is None:
            q_pred_actor = self.q_pred_for_actor(state, new_action)

        mean_reg_loss = self.actor_loss_mean_reg_weight * (mean**2).mean()
        std_reg_loss = self.actor_loss_std_reg_weight * (log_std**2).mean()
        pre_activation_loss = (
            self.actor_loss_pre_activation_weight * (z**2).sum(dim=1).mean()
        )

        total_reg_loss = mean_reg_loss + std_reg_loss + pre_activation_loss

        policy_loss = (self.entropy_alpha * log_prob - q_pred_actor).mean()

        actor_loss = policy_loss + total_reg_loss

        return actor_loss

    @property
    def entropy_alpha(self) -> torch.Tensor:
        """Return the positive entropy temperature detached from its gradient graph."""
        return self.log_alpha.exp().detach()

    def alpha_loss(
        self, state: torch.Tensor, log_prob: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Compute the entropy temperature loss against the target entropy.

        If log_prob is omitted, sample the policy without gradient tracking.
        Policy log probabilities are detached from the actor graph.
        """
        if log_prob is None:
            with torch.no_grad():
                _, log_prob = self.actor.sample_action(state)

        alpha_loss = -(
            self.log_alpha * (log_prob.detach() + self.target_entropy)
        ).mean()

        return alpha_loss

    def training_step(
        self,
        state: torch.Tensor | ArrayLike,
        action: torch.Tensor,
        reward: torch.Tensor,
        next_state: torch.Tensor | ArrayLike,
        done: torch.Tensor,
    ) -> dict[str, float]:
        """Perform one SAC optimization step on a batch of replay transitions.

        Args:
            state: Current flattened or recurrent observations.
            action: Replay actions of shape (batch, 1), on the model device.
            reward: Replay rewards of shape (batch, 1), on the model device.
            next_state: Next flattened or recurrent observations.
            done: Terminal indicators of shape (batch, 1), on the model
                device. Use zero for time-limit truncations that bootstrap.

        Returns:
            Python floats for q_loss, value_loss, actor_loss, alpha_loss,
            and the updated entropy temperature alpha.
        """
        state = self.prepare_state(state)
        next_state = self.prepare_state(next_state)

        # Sample action once for reuse later
        policy_sample = self.actor.sample_action(state, return_all=True)
        new_action, log_prob = policy_sample[:2]

        # Alpha update
        self.alpha_optimizer.zero_grad()
        alpha_loss = self.alpha_loss(state, log_prob)
        alpha_loss.backward()
        self.alpha_optimizer.step()

        # Shared Q prediction
        q_pred_actor = self.q_pred_for_actor(state, new_action)

        # Calculate all losses before updating networks
        q_loss = self.q_network_loss(state, action, reward, next_state, done)
        value_loss = self.value_network_loss(state, log_prob, q_pred_actor)
        actor_loss = self.actor_network_loss(state, policy_sample, q_pred_actor)

        # Clear gradients
        self.q_optimizer.zero_grad()
        self.value_optimizer.zero_grad()
        self.actor_optimizer.zero_grad()

        # Backpropagation
        q_loss.backward()
        value_loss.backward()
        actor_loss.backward()

        # Update network parameters
        self.q_optimizer.step()
        self.value_optimizer.step()
        self.actor_optimizer.step()

        # Target Value network update
        self.update_target_value_network()

        return {
            "q_loss": q_loss.item(),
            "value_loss": value_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha_loss": alpha_loss.item(),
            "alpha": self.entropy_alpha.item(),
        }
