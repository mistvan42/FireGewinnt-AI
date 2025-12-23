# Baseline Agents Implementation Plan

## Overview

This document details the implementation plan for baseline agents (random and heuristic), which completes Phase 1, Step 2 of the Fiergewinnt AI project. These agents provide performance baselines for evaluating future RL algorithms and serve as opponents during training.

## Goals

1. **Establish agent interface**: Create abstract base class defining standard agent API
2. **Random baseline**: Implement agent that selects random valid actions
3. **Heuristic baseline**: Implement simple rule-based agent with basic Connect Four strategy
4. **Enable comparison**: Provide consistent interface for fair algorithm evaluation

## Architecture Design

### File Structure

```
src/
├── __init__.py
└── agents/
    ├── __init__.py
    ├── base_agent.py       # Abstract base class
    ├── random_agent.py     # Random action selection
    └── heuristic_agent.py  # Rule-based strategy
```

### Design Decisions
**Why create an abstract base class?**
- **Consistency**: All agents (baseline and RL) share the same interface
- **Substitutability**: Can swap agents during evaluation without changing test code
- **Clarity**: Explicit contract defines what every agent must implement
- **Future-proof**: RL agents (DQN, PPO) will naturally fit the same pattern

**Why separate random and heuristic agents?**
- **Progressive baselines**: Random is weakest baseline, heuristic is stronger
- **Training opponents**: Random provides exploration, heuristic provides challenge
- **Performance bounds**: Establish lower (random) and mid-level (heuristic) performance benchmarks

**Agent state: Stateful vs Stateless?**
- **Decision**: Agents are **stateless** for action selection
- **Rationale**:
  - Random/heuristic agents don't need internal state
  - RL agents will maintain state externally (replay buffers, network weights)
  - Simpler testing and debugging
  - Enables parallel evaluation
- **Exception**: RL agents will have `update()` method for learning, but action selection remains stateless

---

## Implementation Details

### 1. Base Agent Interface

**Design**: Abstract base class with minimal required methods.

```python
# src/agents/base_agent.py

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
```

**Key Design Choices**:
- **action_mask parameter**: Explicitly passed to prevent invalid moves (agents must use it)
- **update() not abstract**: Non-learning agents don't need to override
- **save/load not abstract**: Only relevant for learned agents
- **Simple __repr__**: Useful for logging and debugging

---

### 2. Random Agent

**Strategy**: Uniformly sample from valid actions.

```python
# src/agents/random_agent.py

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
```

**Design Notes**:
- **np.random.default_rng**: Modern numpy random number generator (preferred over np.random.choice)
- **observation unused**: Documented explicitly - shows true random behavior
- **Seeded RNG**: Enables reproducible experiments
- **Minimal code**: ~15 lines for complete agent

---

### 3. Heuristic Agent

**Strategy**: Rule-based decision making with priority ordering:

1. **Win if possible**: If can win this turn, take winning move
2. **Block opponent win**: If opponent can win next turn, block them
3. **Center preference**: Prefer center column (column 3) - strongest strategic position
4. **Random tiebreak**: If multiple moves are equally good, choose randomly

```python
# src/agents/heuristic_agent.py

import numpy as np
from numpy.typing import NDArray
from typing import Optional, List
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

        # Determine which player we are (1 or 2)
        current_player = self._identify_player(observation)
        opponent = 3 - current_player  # Opponent is the other player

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

        # If equal counts or player 1 has fewer, we're player 1
        # Otherwise we're player 2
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
        # Find where piece would land
        row = self._get_landing_row(observation, column)
        if row is None:
            return False

        # Simulate placing the piece
        test_board = observation.copy()
        test_board[row, column] = player

        # Check if this creates 4-in-a-row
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
        for row in range(5, -1, -1):  # Bottom to top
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

        Mirrors environment's win detection logic.

        Args:
            board: Board state
            row: Row to check
            col: Column to check
            player: Player number

        Returns:
            True if 4-in-a-row exists, False otherwise
        """
        directions = [
            (0, 1),   # Horizontal
            (1, 0),   # Vertical
            (1, 1),   # Diagonal right
            (1, -1),  # Diagonal left
        ]

        for dr, dc in directions:
            count = 1  # Count the piece itself

            # Count in positive direction
            count += self._count_direction(board, row, col, dr, dc, player)

            # Count in negative direction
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
```

**Design Notes**:
- **Player identification**: Infers which player we are from piece counts (stateless)
- **Code reuse**: Win detection mirrors environment logic (could factor out later)
- **Conservative heuristic**: Simple rules, no lookahead beyond 1 move
- **Extensible**: Easy to add more heuristics (e.g., prefer lower positions, avoid edges)

**Why not more sophisticated?**
- **Baseline purpose**: Should be beatable by RL to demonstrate learning
- **Minimalist principle**: Keep it simple until proven insufficient
- **Future work**: Can add stronger heuristics (minimax, 2-ply lookahead) if needed

---

### 4. Package Initialization

```python
# src/agents/__init__.py

"""Agents for Connect Four gameplay."""

from .base_agent import BaseAgent
from .random_agent import RandomAgent
from .heuristic_agent import HeuristicAgent

__all__ = [
    "BaseAgent",
    "RandomAgent",
    "HeuristicAgent",
]
```

---

## Testing Strategy

### Unit Tests Structure

```python
# tests/test_agents.py

import numpy as np
import pytest
from src.agents import BaseAgent, RandomAgent, HeuristicAgent
from src.envs.connect_four import ConnectFourEnv


class TestBaseAgent:
    """Test abstract base agent."""

    def test_cannot_instantiate(self):
        """BaseAgent cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseAgent("test")

    def test_update_default(self):
        """Default update() returns empty dict."""
        # Test via concrete implementation
        agent = RandomAgent()
        assert agent.update() == {}


class TestRandomAgent:
    """Test random agent."""

    def test_initialization(self):
        """Random agent initializes correctly."""
        agent = RandomAgent(name="test_random")
        assert agent.name == "test_random"

    def test_seeded_reproducibility(self):
        """Same seed produces same action sequence."""
        obs = np.zeros((6, 7), dtype=np.int8)
        mask = np.ones(7, dtype=np.int8)

        agent1 = RandomAgent(seed=42)
        agent2 = RandomAgent(seed=42)

        actions1 = [agent1.select_action(obs, mask) for _ in range(10)]
        actions2 = [agent2.select_action(obs, mask) for _ in range(10)]

        assert actions1 == actions2

    def test_respects_action_mask(self):
        """Random agent only selects valid actions."""
        obs = np.zeros((6, 7), dtype=np.int8)

        # Only columns 2, 4, 6 valid
        mask = np.array([0, 0, 1, 0, 1, 0, 1], dtype=np.int8)

        agent = RandomAgent()
        for _ in range(20):
            action = agent.select_action(obs, mask)
            assert action in [2, 4, 6]

    def test_uniform_distribution(self):
        """Actions are roughly uniformly distributed."""
        obs = np.zeros((6, 7), dtype=np.int8)
        mask = np.ones(7, dtype=np.int8)

        agent = RandomAgent(seed=42)
        actions = [agent.select_action(obs, mask) for _ in range(700)]

        # Each action should appear ~100 times (with some variance)
        for col in range(7):
            count = actions.count(col)
            assert 60 < count < 140  # Within ~40% of expected


class TestHeuristicAgent:
    """Test heuristic agent."""

    def test_initialization(self):
        """Heuristic agent initializes correctly."""
        agent = HeuristicAgent(name="test_heuristic")
        assert agent.name == "test_heuristic"

    def test_takes_winning_move(self):
        """Agent takes immediate winning move."""
        agent = HeuristicAgent()

        # Set up board where player 1 can win by playing column 3
        # Bottom row: X X X _ O O O
        obs = np.zeros((6, 7), dtype=np.int8)
        obs[5, 0] = 1  # X
        obs[5, 1] = 1  # X
        obs[5, 2] = 1  # X
        obs[5, 4] = 2  # O
        obs[5, 5] = 2  # O
        obs[5, 6] = 2  # O

        mask = np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.int8)  # Only col 3 valid

        # Player 1's turn (fewer pieces)
        action = agent.select_action(obs, mask)
        assert action == 3

    def test_blocks_opponent_win(self):
        """Agent blocks opponent's winning move."""
        agent = HeuristicAgent()

        # Set up board where opponent (player 1) can win in column 3
        # Player 2's turn - should block
        obs = np.zeros((6, 7), dtype=np.int8)
        obs[5, 0] = 1
        obs[5, 1] = 1
        obs[5, 2] = 1
        obs[4, 0] = 2  # Player 2 has one extra piece (so it's player 2's turn)

        mask = np.ones(7, dtype=np.int8)

        action = agent.select_action(obs, mask)
        assert action == 3  # Must block column 3

    def test_prefers_center(self):
        """Agent prefers center column when no threats."""
        agent = HeuristicAgent()

        # Empty board
        obs = np.zeros((6, 7), dtype=np.int8)
        mask = np.ones(7, dtype=np.int8)

        action = agent.select_action(obs, mask)
        assert action == 3

    def test_player_identification(self):
        """Agent correctly identifies which player it is."""
        agent = HeuristicAgent()

        # Player 1's turn (equal pieces)
        obs = np.zeros((6, 7), dtype=np.int8)
        obs[5, 0] = 1
        obs[5, 1] = 2
        assert agent._identify_player(obs) == 1

        # Player 2's turn (player 1 has more)
        obs[5, 2] = 1
        assert agent._identify_player(obs) == 2

    def test_respects_action_mask(self):
        """Heuristic agent only selects valid actions."""
        agent = HeuristicAgent()

        obs = np.zeros((6, 7), dtype=np.int8)
        mask = np.array([1, 0, 1, 0, 1, 0, 1], dtype=np.int8)

        for _ in range(20):
            action = agent.select_action(obs, mask)
            assert mask[action] == 1


class TestAgentEnvironmentIntegration:
    """Test agents playing in actual environment."""

    def test_random_vs_random(self):
        """Two random agents can play a complete game."""
        env = ConnectFourEnv()
        env.reset()

        agent1 = RandomAgent(seed=42)
        agent2 = RandomAgent(seed=43)
        agents = {"player_1": agent1, "player_2": agent2}

        max_moves = 42
        moves = 0

        while not any(env.terminations.values()) and moves < max_moves:
            current = env.agent_selection
            obs = env.observe(current)
            mask = env.action_mask()

            action = agents[current].select_action(obs, mask)
            env.step(action)
            moves += 1

        # Game should end (win or draw)
        assert any(env.terminations.values())

    def test_heuristic_vs_random(self):
        """Heuristic agent can play against random."""
        env = ConnectFourEnv()
        env.reset()

        agent_h = HeuristicAgent(seed=42)
        agent_r = RandomAgent(seed=42)
        agents = {"player_1": agent_h, "player_2": agent_r}

        max_moves = 42
        moves = 0

        while not any(env.terminations.values()) and moves < max_moves:
            current = env.agent_selection
            obs = env.observe(current)
            mask = env.action_mask()

            action = agents[current].select_action(obs, mask)
            env.step(action)
            moves += 1

        assert any(env.terminations.values())

    def test_heuristic_winrate_vs_random(self):
        """Heuristic should win majority of games vs random."""
        wins = 0
        games = 20

        for seed in range(games):
            env = ConnectFourEnv()
            env.reset()

            agent_h = HeuristicAgent(seed=seed)
            agent_r = RandomAgent(seed=seed + 1000)
            agents = {"player_1": agent_h, "player_2": agent_r}

            while not any(env.terminations.values()):
                current = env.agent_selection
                obs = env.observe(current)
                mask = env.action_mask()
                action = agents[current].select_action(obs, mask)
                env.step(action)

            if env.rewards["player_1"] == 1:
                wins += 1

        # Heuristic should win > 50% as player 1
        assert wins > games * 0.5
```

**Testing Philosophy**:
- **Unit tests**: Test agent logic in isolation
- **Integration tests**: Test agents playing actual games
- **Statistical tests**: Verify expected behavior over multiple trials (reproducibility, win rates)

---

## Implementation Steps

Progressive refinement from foundation to completion.

### Step 1: Base Agent Interface
- [x] Create `src/agents/` directory
- [x] Create `src/agents/__init__.py`
- [x] Implement `src/agents/base_agent.py` with abstract methods
- [x] Add docstrings and type hints
- [x] Create `tests/test_agents.py`
- [x] Write tests for `BaseAgent` (instantiation, default methods)

**Verification**: ✅ `BaseAgent` cannot be instantiated; has correct abstract methods.

### Step 2: Random Agent
- [x] Implement `src/agents/random_agent.py`
- [x] Add constructor with optional seed parameter
- [x] Implement `select_action()` using `np.random.default_rng`
- [x] Add comprehensive docstrings
- [x] Write unit tests for `RandomAgent`
  - [x] Test initialization
  - [x] Test seeded reproducibility
  - [x] Test action mask respect
  - [x] Test uniform distribution

**Verification**: ✅ All random agent tests pass; agent produces reproducible action sequences.

### Step 3: Heuristic Agent - Foundation
- [x] Create `src/agents/heuristic_agent.py` with class structure
- [x] Implement `__init__()` and basic `select_action()` skeleton
- [x] Implement `_identify_player()` helper
- [x] Implement `_get_landing_row()` helper
- [x] Write tests for helper methods

**Verification**: ✅ Helper methods work correctly in isolation.

### Step 4: Heuristic Agent - Win Detection
- [x] Implement `_count_direction()` method
- [x] Implement `_check_win()` method
- [x] Implement `_is_winning_move()` method
- [x] Write tests for win detection logic

**Verification**: ✅ Win detection correctly identifies 4-in-a-row in all directions.

### Step 5: Heuristic Agent - Strategy
- [x] Implement full `select_action()` with priority logic:
  - [x] Priority 1: Take winning move
  - [x] Priority 2: Block opponent
  - [x] Priority 3: Prefer center
  - [x] Priority 4: Random tiebreak
- [x] Write tests for each priority level
- [x] Test complete strategy

**Verification**: ✅ Heuristic agent makes strategically sound decisions; tests confirm priority ordering.

### Step 6: Integration Testing
- [x] Write test for random vs random game
- [x] Write test for heuristic vs random game
- [x] Write statistical test for heuristic win rate
- [x] Run full test suite with `pytest`

**Verification**: ✅ Agents can complete games; heuristic beats random majority of time (100% in 20 games).

### Step 7: Package Exports
- [x] Update `src/agents/__init__.py` to export all agents
- [x] Verify clean imports: `from src.agents import RandomAgent, HeuristicAgent`
- [x] Add module docstring

**Verification**: ✅ Agents can be imported cleanly; package structure is correct.

### Step 8: Documentation and Demo
- [x] Create demo script `scripts/demo_agents.py` showing agent usage
- [x] Update `docs/STRUCTURE.md` to remove `( )` from agents section
- [x] Update `docs/plan/PLAN.md` to mark step 2 complete
- [x] Add agent usage examples to docstrings

**Verification**: ✅ Demo script runs successfully; all documentation updated; agents ready for use.

---

## Expected Outcomes

After completing this implementation:

1. **Agent Interface**: Clean, minimal abstract base class for all agents
2. **Random Baseline**: Reproducible random agent for lower-bound performance
3. **Heuristic Baseline**: Strategic rule-based agent for mid-level performance
4. **Testing**: Comprehensive test coverage including integration tests
5. **Ready for Phase 2**: Can use these agents as opponents for RL training
6. **Evaluation Infrastructure**: Can measure RL agent performance against known baselines

---

## Future Considerations

**Potential Enhancements** (defer until needed):
- **Stronger heuristics**:
  - 2-ply lookahead (consider opponent's response)
  - Position evaluation (avoid edges, prefer lower pieces)
  - Threat detection (count almost-wins)
- **Minimax agent**: Full game-tree search with alpha-beta pruning
- **MCTS baseline**: Monte Carlo Tree Search for stronger non-RL baseline
- **Agent configuration**: Pass strategy parameters to heuristic agent

**Performance Benchmarking** (for future experiments):
- Random vs Random: ~50/50 win rate
- Heuristic vs Random: Expected ~65-75% win rate for heuristic
- RL agents should exceed heuristic performance after training

Follow minimalist principle: implement only what's needed now, extend when requirements emerge.
