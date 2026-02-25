"""Experience replay buffer for DQN."""

from typing import Tuple
import numpy as np
import torch


class ReplayBuffer:
    """
    Circular buffer storing experience transitions for off-policy RL.

    Pre-allocates five contiguous numpy arrays (one per field) at construction
    time. Sampling is a single vectorized numpy fancy-index slice per field,
    wrapped with torch.from_numpy() — no per-sample Python overhead or
    intermediate list objects.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self._states      = np.zeros((capacity, 6, 7), dtype=np.float32)
        self._actions     = np.zeros(capacity, dtype=np.int64)
        self._rewards     = np.zeros(capacity, dtype=np.float32)
        self._next_states = np.zeros((capacity, 6, 7), dtype=np.float32)
        self._dones       = np.zeros(capacity, dtype=np.float32)
        self._pos  = 0
        self._size = 0

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        self._states[self._pos]      = state
        self._actions[self._pos]     = action
        self._rewards[self._pos]     = reward
        self._next_states[self._pos] = next_state
        self._dones[self._pos]       = done
        self._pos  = (self._pos + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

    def sample(
        self, batch_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample random batch of transitions.

        Returns:
            Tuple of tensors (states, actions, rewards, next_states, dones)
        """
        indices = np.random.choice(self._size, batch_size, replace=False)
        return (
            torch.from_numpy(self._states[indices]),
            torch.from_numpy(self._actions[indices]),
            torch.from_numpy(self._rewards[indices]),
            torch.from_numpy(self._next_states[indices]),
            torch.from_numpy(self._dones[indices]),
        )

    def __len__(self) -> int:
        return self._size
