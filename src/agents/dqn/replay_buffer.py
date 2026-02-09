"""Experience replay buffer for DQN."""

from typing import Tuple
import numpy as np
from numpy.typing import NDArray
import torch


class ReplayBuffer:
    """
    Circular buffer storing experience transitions for off-policy RL.

    Stores (state, action, reward, next_state, done) tuples and provides
    random sampling for breaking temporal correlations in training.
    """

    def __init__(self, capacity: int):
        """
        Initialize replay buffer.

        Args:
            capacity: Maximum number of transitions to store
        """
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(
        self,
        state: NDArray[np.int8],
        action: int,
        reward: float,
        next_state: NDArray[np.int8],
        done: bool
    ) -> None:
        """
        Add transition to buffer.

        Uses FIFO eviction when buffer is full (circular buffer behavior).

        Args:
            state: Current board state (6, 7)
            action: Action taken (0-6)
            reward: Reward received
            next_state: Resulting board state (6, 7)
            done: Whether episode terminated
        """
        transition = (state, action, reward, next_state, done)

        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.position] = transition

        self.position = (self.position + 1) % self.capacity

    def sample(
        self, batch_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample random batch of transitions.

        Args:
            batch_size: Number of transitions to sample

        Returns:
            Tuple of tensors (states, actions, rewards, next_states, dones):
            - states: shape (batch_size, 6, 7)
            - actions: shape (batch_size,)
            - rewards: shape (batch_size,)
            - next_states: shape (batch_size, 6, 7)
            - dones: shape (batch_size,)
        """
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]

        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            torch.tensor(np.array(states), dtype=torch.float32),
            torch.tensor(actions, dtype=torch.long),
            torch.tensor(rewards, dtype=torch.float32),
            torch.tensor(np.array(next_states), dtype=torch.float32),
            torch.tensor(dones, dtype=torch.float32),
        )

    def __len__(self) -> int:
        """Return current buffer size."""
        return len(self.buffer)
