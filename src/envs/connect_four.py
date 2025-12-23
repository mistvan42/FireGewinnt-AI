"""Connect Four environment implementation using PettingZoo AEC API."""

from typing import Optional
import numpy as np
from numpy.typing import NDArray
from pettingzoo import AECEnv
from pettingzoo.utils.agent_selector import agent_selector
from gymnasium.spaces import Box, Discrete


class ConnectFourEnv(AECEnv):
    """
    Connect Four game environment implementing PettingZoo's AEC API.

    A turn-based two-player game where players drop tokens into a 6x7 grid.
    The first player to connect 4 tokens horizontally, vertically, or
    diagonally wins.

    Attributes:
        board: 6x7 numpy array representing game state (0=empty, 1=player1, 2=player2)
        agents: List of active agent identifiers
        agent_selection: Currently active agent
        num_moves: Total number of moves made in current game
    """
    metadata = {
        "name": "connect_four_v0",
        "is_parallelizable": False,
        "render_modes": ["human", "ansi"],
    }

    def __init__(self, render_mode: Optional[str] = None):
        """
        Initialize Connect Four environment.

        Args:
            render_mode: Rendering mode - "human" for console output, "ansi" for string return
        """
        super().__init__()

        self.possible_agents = ["player_1", "player_2"]
        self.agents = self.possible_agents[:]
        self._agent_selector = agent_selector(self.agents)

        self.observation_spaces = {
            agent: Box(low=0, high=2, shape=(6, 7), dtype=np.int8)
            for agent in self.possible_agents
        }

        self.action_spaces = {
            agent: Discrete(7)
            for agent in self.possible_agents
        }

        self.render_mode = render_mode
        self.reset()

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None) -> None:
        """
        Reset environment to initial state.

        Args:
            seed: Random seed (unused, for API compatibility)
            options: Additional options (unused, for API compatibility)
        """
        self.board = np.zeros((6, 7), dtype=np.int8)
        self.agents = self.possible_agents[:]
        self._agent_selector = agent_selector(self.agents)
        self.agent_selection = self._agent_selector.next()

        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.rewards = {agent: 0 for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}
        self._cumulative_rewards = {agent: 0 for agent in self.agents}

        self.num_moves = 0

    def observe(self, agent: str) -> NDArray[np.int8]:
        """
        Return observation for the specified agent.

        Args:
            agent: Agent identifier

        Returns:
            6x7 board state as numpy array
        """
        return self.board.copy()

    def step(self, action: int) -> None:
        """
        Execute one step of the environment.

        Args:
            action: Column index (0-6) where the current player drops their token
        """
        if self.terminations[self.agent_selection] or self.truncations[self.agent_selection]:
            return self._was_dead_step(action)

        agent = self.agent_selection
        player_num = self.agents.index(agent) + 1

        if not self.is_valid_move(action):
            self.terminations = {a: True for a in self.agents}
            self.rewards[agent] = -1
            self.rewards[self._get_opponent(agent)] = 1
            self.infos[agent] = {"invalid_move": True}
            self.agent_selection = self._agent_selector.next()
            self._accumulate_rewards()
            return

        row = self.make_move(action)
        self.num_moves += 1

        if self.check_win(row, action):
            self.terminations = {a: True for a in self.agents}
            self.rewards[agent] = 1
            self.rewards[self._get_opponent(agent)] = -1

        elif self.is_draw():
            self.terminations = {a: True for a in self.agents}
            self.rewards = {a: 0 for a in self.agents}

        else:
            self.rewards = {a: 0 for a in self.agents}

        self.agent_selection = self._agent_selector.next()
        self._accumulate_rewards()

    def is_valid_move(self, column: int) -> bool:
        """
        Check if a column has space for a new token.

        Args:
            column: Column index (0-6)

        Returns:
            True if column is valid and not full, False otherwise
        """
        if not (0 <= column < 7):
            return False
        return self.board[0, column] == 0

    def make_move(self, column: int) -> int:
        """
        Drop token in column, applying gravity.

        Args:
            column: Column index (0-6)

        Returns:
            Row index where token landed (0-5)

        Raises:
            ValueError: If column is full
        """
        for row in range(5, -1, -1):
            if self.board[row, column] == 0:
                player_num = self.agents.index(self.agent_selection) + 1
                self.board[row, column] = player_num
                return row
        raise ValueError(f"Column {column} is full")

    def check_win(self, row: int, col: int) -> bool:
        """
        Check if last move at (row, col) created a winning line.

        Args:
            row: Row index of last placed token (0-5)
            col: Column index of last placed token (0-6)

        Returns:
            True if move creates 4-in-a-row, False otherwise
        """
        player = self.board[row, col]

        directions = [
            (0, 1),
            (1, 0),
            (1, 1),
            (1, -1),
        ]

        for dr, dc in directions:
            count = 1
            count += self._count_direction(row, col, dr, dc, player)
            count += self._count_direction(row, col, -dr, -dc, player)

            if count >= 4:
                return True

        return False

    def _count_direction(self, row: int, col: int, dr: int, dc: int, player: int) -> int:
        """
        Count consecutive pieces in a given direction.

        Args:
            row: Starting row
            col: Starting column
            dr: Row direction delta (-1, 0, or 1)
            dc: Column direction delta (-1, 0, or 1)
            player: Player number to count (1 or 2)

        Returns:
            Number of consecutive pieces of the same player
        """
        count = 0
        r, c = row + dr, col + dc

        while 0 <= r < 6 and 0 <= c < 7 and self.board[r, c] == player:
            count += 1
            r += dr
            c += dc

        return count

    def is_draw(self) -> bool:
        """
        Check if board is full (no moves remaining).

        Returns:
            True if top row is completely filled, False otherwise
        """
        return np.all(self.board[0, :] != 0)

    def _get_opponent(self, agent: str) -> str:
        """
        Return the opponent agent.

        Args:
            agent: Current agent identifier

        Returns:
            Opponent agent identifier
        """
        return self.agents[1] if agent == self.agents[0] else self.agents[0]

    def action_mask(self) -> NDArray[np.int8]:
        """
        Return mask of valid actions.

        Returns:
            Array of length 7 where 1=valid move, 0=invalid move
        """
        return np.array([self.is_valid_move(col) for col in range(7)], dtype=np.int8)

    def render(self) -> Optional[str]:
        """
        Render the current board state.

        Returns:
            ASCII string if render_mode is "ansi", None if "human"
        """
        if self.render_mode == "ansi":
            return self._render_ansi()
        elif self.render_mode == "human":
            print(self._render_ansi())

    def _render_ansi(self) -> str:
        """
        Create ASCII representation of the board.

        Returns:
            Multi-line string showing board with column numbers and symbols
        """
        output = "  0 1 2 3 4 5 6\n"
        output += " ┌─────────────┐\n"

        symbols = {0: "·", 1: "X", 2: "O"}
        for row in range(6):
            output += f"{row}│"
            for col in range(7):
                output += symbols[self.board[row, col]] + " "
            output += "│\n"

        output += " └─────────────┘\n"
        return output

    def close(self) -> None:
        """Clean up environment resources."""
        pass
