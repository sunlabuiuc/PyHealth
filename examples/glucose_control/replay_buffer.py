"""Experience replay storage for glucose control training."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


class ReplayBuffer:
    """Fixed-capacity circular buffer storing transitions as float32 arrays.

    Both expert-generated and agent-generated experiences use the same
    storage. When capacity is reached, new transitions overwrite the oldest
    entries. Sampling is uniform with replacement.
    """

    def __init__(
        self, capacity: int = 1_000_000, state_dim: int = 96, action_dim: int = 1
    ) -> None:
        """Allocate arrays for the requested number of transitions."""
        self.capacity = capacity
        self.state_dim = state_dim
        self.action_dim = action_dim

        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rewards = np.zeros((capacity, 1), dtype=np.float32)
        self.dones = np.zeros((capacity, 1), dtype=np.float32)
        self.truncated = np.zeros((capacity, 1), dtype=np.float32)

        self.position = 0
        self.size = 0

    def __len__(self) -> int:
        """Return the number of stored transitions."""
        return self.size

    def add(
        self,
        state: ArrayLike,
        action: ArrayLike,
        reward: ArrayLike,
        next_state: ArrayLike,
        done: ArrayLike,
        truncated: ArrayLike = False,
    ) -> None:
        """Store one transition and advance the circular write position."""
        self.states[self.position] = state
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_states[self.position] = next_state
        self.dones[self.position] = done
        self.truncated[self.position] = truncated

        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> dict[str, NDArray[np.float32]]:
        """Sample a minibatch uniformly with replacement from stored entries."""
        if self.size == 0:
            raise ValueError("Replay buffer is empty.")

        indices = np.random.randint(0, self.size, batch_size)

        return {
            "state": self.states[indices],
            "action": self.actions[indices],
            "reward": self.rewards[indices],
            "next_state": self.next_states[indices],
            "done": self.dones[indices],
            "truncated": self.truncated[indices],
        }
