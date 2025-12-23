"""Random agent for Connect Four."""

from typing import Optional
import numpy as np
from numpy.typing import NDArray
from .base_agent import BaseAgent


class RandomAgent(BaseAgent):
    """
    Agent that selects random valid actions uniformly.

    Provides weakest performance baseline. Useful for:
    - Initial RL training (exploration-heavy opponent)
    - Lower bound on expected performance
    - Sanity checks (any decent agent should beat random)
    """

    def __init__(self, name: str = "random", seed: Optional[int] = None):
        """
        Initialize random agent.

        Args:
            name: Agent identifier
            seed: Random seed for reproducibility (None = random)
        """
        super().__init__(name)
        self.rng = np.random.default_rng(seed)

    def select_action(
        self,
        observation: NDArray[np.int8],
        action_mask: NDArray[np.int8]
    ) -> int:
        """
        Select random valid action.

        Args:
            observation: Board state (unused by random agent)
            action_mask: Valid actions

        Returns:
            Randomly chosen valid column
        """
        valid_actions = np.where(action_mask == 1)[0]
        return self.rng.choice(valid_actions)
