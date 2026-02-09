"""Abstract base class for Q-networks."""

from abc import ABC, abstractmethod
import torch.nn as nn


class QNetwork(nn.Module, ABC):
    """
    Abstract base class for Q-value networks.

    All Q-networks must implement forward() to compute Q-values for actions.
    Supports both single states and batched inputs for training efficiency.
    """

    @abstractmethod
    def forward(self, state):
        """
        Compute Q-values for all actions given state(s).

        Args:
            state: Board state(s) as tensor
                   Single: shape (6, 7) or (1, 6, 7)
                   Batch: shape (batch_size, 6, 7)

        Returns:
            Q-values for each action as tensor
            Single: shape (7,) or (1, 7)
            Batch: shape (batch_size, 7)
        """
        pass

    def get_input_shape(self):
        """
        Return expected input shape for Connect Four.

        Returns:
            Tuple (6, 7) representing board dimensions
        """
        return (6, 7)

    def get_output_size(self):
        """
        Return number of possible actions for Connect Four.

        Returns:
            Integer 7 (number of columns)
        """
        return 7
