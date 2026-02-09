"""Feedforward neural network for Q-learning."""

from typing import Sequence
import torch
import torch.nn as nn
from .q_network import QNetwork


class FeedforwardQNetwork(QNetwork):
    """
    Simple MLP Q-network for Connect Four.

    Architecture:
    - Flatten 6x7 board to 42-dimensional vector
    - Two hidden layers with ReLU activation
    - Output layer produces 7 Q-values (one per column)

    Provides baseline performance for comparing against more complex architectures.
    """

    def __init__(self, hidden_sizes: Sequence[int] = (128, 128)):
        """
        Initialize feedforward Q-network.

        Args:
            hidden_sizes: Sequence of hidden layer sizes (default: [128, 128])
        """
        super().__init__()

        input_size = 6 * 7
        output_size = 7

        layers = []
        prev_size = input_size

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            prev_size = hidden_size

        layers.append(nn.Linear(prev_size, output_size))

        self.network = nn.Sequential(*layers)

    def forward(self, state):
        """
        Compute Q-values for all actions.

        Args:
            state: Board state(s) as tensor
                   Single: shape (6, 7) or (1, 6, 7)
                   Batch: shape (batch_size, 6, 7)

        Returns:
            Q-values for each action
            Single: shape (7,) or (1, 7)
            Batch: shape (batch_size, 7)
        """
        # Handle single state without batch dimension
        if state.dim() == 2:
            state = state.unsqueeze(0)
            flatten = state.flatten(start_dim=1)
            q_values = self.network(flatten)
            return q_values.squeeze(0)

        # Handle batched states
        flatten = state.flatten(start_dim=1)
        return self.network(flatten)
