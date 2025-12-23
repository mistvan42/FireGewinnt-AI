"""Heuristic agent for Connect Four."""

from typing import Optional
import numpy as np
from numpy.typing import NDArray
from .base_agent import BaseAgent


class HeuristicAgent(BaseAgent):
    """
    Agent using simple Connect Four heuristics.

    Decision priority:
    1. Win immediately if possible
    2. Block opponent's winning move
    3. Prefer center column
    4. Random among remaining valid moves

    Provides mid-level baseline stronger than random but weaker than RL.
    """

    def __init__(self, name: str = "heuristic", seed: Optional[int] = None):
        """
        Initialize heuristic agent.

        Args:
            name: Agent identifier
            seed: Random seed for tiebreaking
        """
        super().__init__(name)
        self.rng = np.random.default_rng(seed)

    def select_action(
        self,
        observation: NDArray[np.int8],
        action_mask: NDArray[np.int8]
    ) -> int:
        """
        Select action using heuristic rules.

        Args:
            observation: Board state (6x7 array)
            action_mask: Valid actions

        Returns:
            Chosen column based on heuristic priorities
        """
        valid_actions = np.where(action_mask == 1)[0]

        current_player = self._identify_player(observation)
        opponent = 3 - current_player

        # Priority 1: Win if possible
        for action in valid_actions:
            if self._is_winning_move(observation, action, current_player):
                return action

        # Priority 2: Block opponent's win
        for action in valid_actions:
            if self._is_winning_move(observation, action, opponent):
                return action

        # Priority 3: Prefer center column if valid
        if 3 in valid_actions:
            return 3

        # Priority 4: Random among remaining
        return self.rng.choice(valid_actions)

    def _identify_player(self, observation: NDArray[np.int8]) -> int:
        """
        Determine which player we are based on piece counts.

        Args:
            observation: Board state

        Returns:
            1 if we're player 1, 2 if we're player 2
        """
        count_1 = np.sum(observation == 1)
        count_2 = np.sum(observation == 2)
        return 1 if count_1 <= count_2 else 2

    def _is_winning_move(
        self,
        observation: NDArray[np.int8],
        column: int,
        player: int
    ) -> bool:
        """
        Check if playing column would win for player.

        Args:
            observation: Current board state
            column: Column to test
            player: Player number (1 or 2)

        Returns:
            True if move wins, False otherwise
        """
        row = self._get_landing_row(observation, column)
        if row is None:
            return False

        test_board = observation.copy()
        test_board[row, column] = player

        return self._check_win(test_board, row, column, player)

    def _get_landing_row(self, observation: NDArray[np.int8], column: int) -> Optional[int]:
        """
        Find row where piece would land in column.

        Args:
            observation: Board state
            column: Column index

        Returns:
            Row index where piece lands, or None if column full
        """
        for row in range(5, -1, -1):
            if observation[row, column] == 0:
                return row
        return None

    def _check_win(
        self,
        board: NDArray[np.int8],
        row: int,
        col: int,
        player: int
    ) -> bool:
        """
        Check if position (row, col) creates 4-in-a-row for player.

        Args:
            board: Board state
            row: Row to check
            col: Column to check
            player: Player number

        Returns:
            True if 4-in-a-row exists, False otherwise
        """
        directions = [
            (0, 1),
            (1, 0),
            (1, 1),
            (1, -1),
        ]

        for dr, dc in directions:
            count = 1
            count += self._count_direction(board, row, col, dr, dc, player)
            count += self._count_direction(board, row, col, -dr, -dc, player)

            if count >= 4:
                return True

        return False

    def _count_direction(
        self,
        board: NDArray[np.int8],
        row: int,
        col: int,
        dr: int,
        dc: int,
        player: int
    ) -> int:
        """
        Count consecutive pieces in a direction.

        Args:
            board: Board state
            row: Starting row
            col: Starting column
            dr: Row direction delta
            dc: Column direction delta
            player: Player number

        Returns:
            Count of consecutive pieces
        """
        count = 0
        r, c = row + dr, col + dc

        while 0 <= r < 6 and 0 <= c < 7 and board[r, c] == player:
            count += 1
            r += dr
            c += dc

        return count
