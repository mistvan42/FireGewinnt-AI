"""Abstract base class for all Connect Four agents."""

from abc import ABC, abstractmethod
from typing import Optional
import numpy as np
from numpy.typing import NDArray


class BaseAgent(ABC):
    """
    Abstract base class for all Connect Four agents.

    All agents must implement select_action() for choosing moves.
    Learning agents additionally implement update() for training.
    """

    def __init__(self, name: str):
        """
        Initialize agent.

        Args:
            name: Identifier for this agent (e.g., "random", "heuristic", "dqn")
        """
        self.name = name

    @abstractmethod
    def select_action(
        self,
        observation: NDArray[np.int8],
        action_mask: NDArray[np.int8]
    ) -> int:
        """
        Select an action given the current observation.

        Args:
            observation: Board state (6x7 array with values 0/1/2)
            action_mask: Valid actions (length 7, 1=valid, 0=invalid)

        Returns:
            Column index (0-6) to play
        """
        pass

    def update(self, *args, **kwargs) -> dict:
        """
        Update agent based on experience (for learning agents).

        Non-learning agents (random, heuristic) return empty dict.
        Learning agents override this to perform training updates.

        Returns:
            Dictionary of training metrics (loss, etc.)
        """
        return {}

    def save(self, path: str) -> None:
        """
        Save agent state to disk (for learning agents).

        Args:
            path: File path to save agent state
        """
        pass

    def load(self, path: str) -> None:
        """
        Load agent state from disk (for learning agents).

        Args:
            path: File path to load agent state from
        """
        pass

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}')"
