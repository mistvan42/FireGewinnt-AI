# Connect Four Environment Implementation Plan

## Overview

This document details the implementation plan for the Connect Four game environment, which serves as the foundation for Phase 1 of the Fiergewinnt AI project. The environment will implement PettingZoo's AEC (Agent Environment Cycle) API, which is the natural fit for turn-based two-player games.

## Game Rules Summary

- **Board**: 6 rows × 7 columns vertical grid
- **Players**: 2 (Player 1 and Player 2)
- **Gameplay**: Players alternate dropping tokens into columns; pieces fall to the lowest available position
- **Win Condition**: First player to connect 4 tokens horizontally, vertically, or diagonally wins
- **Draw Condition**: Board fills completely with no winner
- **Move Validation**: Players can only drop tokens in non-full columns (columns with available space in top row)

## Architecture Design

### File Structure

```
src/
├── __init__.py
└── envs/
    ├── __init__.py
    └── connect_four.py  # Complete environment implementation
```

### Design Decisions

**Why embed game logic in the environment?**
- **Simplicity**: For a single-game project, separating game logic adds unnecessary abstraction
- **Performance**: Direct access to game state without layer indirection
- **Maintainability**: All Connect Four logic in one place makes debugging and modifications easier
- **Standard Practice**: Most PettingZoo environments embed their game rules directly

**Why PettingZoo AEC API?**
- **Natural fit**: Turn-based two-player games align perfectly with AEC's agent cycling model
- **Self-play support**: Can train agents via self-play by having a single policy control both players
- **Simplicity**: Single interface reduces complexity; no need for wrapper layers
- **Multi-agent ready**: Future population-based training works out of the box

### Core Components

The environment will consist of:

1. **State Representation**: Internal game state tracking
2. **Game Logic**: Move validation, piece placement, win detection
3. **PettingZoo AEC API**: Multi-agent interface implementation
4. **Rendering**: Visual representation for debugging and human play

---

## Implementation Details

### 1. State Representation

**Board State**:
```python
# Internal representation: numpy array of shape (6, 7)
# Values: 0 (empty), 1 (player 1), 2 (player 2)
self.board = np.zeros((6, 7), dtype=np.int8)
```

**Game Metadata**:
```python
self.agents = ["player_1", "player_2"]  # Agent identifiers
self.current_agent_idx = 0              # Tracks whose turn it is
self.game_over = False                  # Terminal state flag
self.winner = None                      # None, "player_1", "player_2", or "draw"
```

**Why int8 and explicit player values?**
- Memory efficient: int8 uses 1 byte vs 8 bytes for default int64
- Clear semantics: 0/1/2 maps directly to empty/player1/player2
- RL-friendly: Can normalize to [-1, 0, 1] for neural network input

### 2. Game Logic Functions

#### Move Validation

```python
def is_valid_move(self, column: int) -> bool:
    """Check if a column has space for a new token."""
    if not (0 <= column < 7):
        return False
    return self.board[0, column] == 0  # Top row must be empty
```

#### Piece Placement

```python
def make_move(self, column: int) -> int:
    """Drop token in column, return row where it landed."""
    # Find lowest empty row in the column
    for row in range(5, -1, -1):  # Start from bottom (row 5)
        if self.board[row, column] == 0:
            player_num = self.current_agent_idx + 1  # Convert 0/1 to 1/2
            self.board[row, column] = player_num
            return row
    raise ValueError(f"Column {column} is full")  # Should never reach if validated
```

**Why search from bottom up?**
- Matches physical gravity behavior
- Efficient: exits on first empty cell found
- Returns landing position for immediate win-check optimization

#### Win Detection

Strategy: Check only around the last placed piece rather than scanning entire board.

```python
def check_win(self, row: int, col: int) -> bool:
    """Check if last move at (row, col) created a winning line."""
    player = self.board[row, col]

    # Define 4 directions to check: horizontal, vertical, diagonal-right, diagonal-left
    directions = [
        (0, 1),   # Horizontal: →
        (1, 0),   # Vertical: ↓
        (1, 1),   # Diagonal: ↘
        (1, -1),  # Diagonal: ↙
    ]

    for dr, dc in directions:
        count = 1  # Count the piece we just placed

        # Check positive direction
        count += self._count_direction(row, col, dr, dc, player)

        # Check negative direction
        count += self._count_direction(row, col, -dr, -dc, player)

        if count >= 4:
            return True

    return False

def _count_direction(self, row: int, col: int, dr: int, dc: int, player: int) -> int:
    """Count consecutive pieces in a given direction."""
    count = 0
    r, c = row + dr, col + dc

    while 0 <= r < 6 and 0 <= c < 7 and self.board[r, c] == player:
        count += 1
        r += dr
        c += dc

    return count
```

**Why directional counting?**
- **Efficiency**: O(4) checks instead of O(board_size)
- **Correctness**: Only needs to check from last move since that's the only new potential win
- **Clarity**: Explicit direction vectors make logic transparent

#### Draw Detection

```python
def is_draw(self) -> bool:
    """Check if board is full (no moves remaining)."""
    return np.all(self.board[0, :] != 0)  # Top row completely filled
```

### 3. PettingZoo AEC API Implementation

The AEC (Agent Environment Cycle) API requires specific methods and attributes:

```python
from pettingzoo import AECEnv
from pettingzoo.utils import agent_selector
from gymnasium.spaces import Box, Discrete  # PettingZoo uses gymnasium.spaces

class ConnectFourEnv(AECEnv):
    metadata = {
        "name": "connect_four_v0",
        "is_parallelizable": False,  # Turn-based game
        "render_modes": ["human", "ansi"],
    }

    def __init__(self, render_mode=None):
        super().__init__()

        # Agent management
        self.possible_agents = ["player_1", "player_2"]
        self.agents = self.possible_agents[:]
        self._agent_selector = agent_selector(self.agents)

        # Observation: 6x7 board, values 0/1/2
        self.observation_spaces = {
            agent: Box(low=0, high=2, shape=(6, 7), dtype=np.int8)
            for agent in self.possible_agents
        }

        # Action: choose column 0-6
        self.action_spaces = {
            agent: Discrete(7)
            for agent in self.possible_agents
        }

        self.render_mode = render_mode
        self.reset()

    def reset(self, seed=None, options=None):
        """Reset environment to initial state."""
        # Initialize game state
        self.board = np.zeros((6, 7), dtype=np.int8)
        self.agents = self.possible_agents[:]
        self._agent_selector = agent_selector(self.agents)
        self.agent_selection = self._agent_selector.next()

        # Reset tracking variables
        self.terminations = {agent: False for agent in self.agents}
        self.truncations = {agent: False for agent in self.agents}
        self.rewards = {agent: 0 for agent in self.agents}
        self.infos = {agent: {} for agent in self.agents}
        self._cumulative_rewards = {agent: 0 for agent in self.agents}

        self.num_moves = 0

    def observe(self, agent):
        """Return observation for the specified agent."""
        # Return board from current player's perspective
        # Could flip board encoding here if desired, but standard is raw board
        return self.board.copy()

    def step(self, action):
        """Execute one step of the environment."""
        if self.terminations[self.agent_selection] or self.truncations[self.agent_selection]:
            # Agent already terminated, just advance
            return self._was_dead_step(action)

        agent = self.agent_selection
        player_num = self.agents.index(agent) + 1  # 1 or 2

        # Validate move
        if not self.is_valid_move(action):
            # Invalid move loses the game
            self.terminations = {a: True for a in self.agents}
            self.rewards[agent] = -1
            self.rewards[self._get_opponent(agent)] = 1
            self.infos[agent] = {"invalid_move": True}
            self.agent_selection = self._agent_selector.next()
            self._accumulate_rewards()
            return

        # Make move
        row = self.make_move(action)
        self.num_moves += 1

        # Check win
        if self.check_win(row, action):
            self.terminations = {a: True for a in self.agents}
            self.rewards[agent] = 1  # Winner gets +1
            self.rewards[self._get_opponent(agent)] = -1  # Loser gets -1

        # Check draw
        elif self.is_draw():
            self.terminations = {a: True for a in self.agents}
            self.rewards = {a: 0 for a in self.agents}  # Draw: 0 for both

        # Continue game
        else:
            self.rewards = {a: 0 for a in self.agents}

        # Advance to next agent
        self.agent_selection = self._agent_selector.next()
        self._accumulate_rewards()

    def _get_opponent(self, agent):
        """Return the opponent agent."""
        return self.agents[1] if agent == self.agents[0] else self.agents[0]

    def action_mask(self):
        """Return mask of valid actions (1 = valid, 0 = invalid)."""
        return np.array([self.is_valid_move(col) for col in range(7)], dtype=np.int8)
```

**Key PettingZoo Concepts**:
- **agent_selector**: Manages turn order automatically
- **terminations/truncations**: Standard RL episode ending flags
- **_cumulative_rewards**: PettingZoo tracks cumulative rewards across steps
- **action_mask()**: Helps agents avoid invalid moves during training

**Self-play training with PettingZoo**:
For algorithms like DQN that train via self-play, a single policy controls both players. The training loop alternates between:
1. Observing current state from `env.observe(env.agent_selection)`
2. Selecting action using the policy
3. Stepping the environment with `env.step(action)`
4. Storing experience and updating when terminal state reached

This approach works seamlessly with PettingZoo's AEC API without needing additional wrappers.

### 4. Rendering

```python
def render(self):
    """Render the current board state."""
    if self.render_mode == "ansi":
        return self._render_ansi()
    elif self.render_mode == "human":
        print(self._render_ansi())

def _render_ansi(self) -> str:
    """Create ASCII representation of the board."""
    # Column numbers
    output = "  0 1 2 3 4 5 6\n"
    output += " ┌─────────────┐\n"

    # Board rows
    symbols = {0: "·", 1: "X", 2: "O"}
    for row in range(6):
        output += f"{row}│"
        for col in range(7):
            output += symbols[self.board[row, col]] + " "
        output += "│\n"

    output += " └─────────────┘\n"
    return output
```

**Example output**:
```
  0 1 2 3 4 5 6
 ┌─────────────┐
0│· · · · · · · │
1│· · · · · · · │
2│· · · X · · · │
3│· · O X · · · │
4│· X O X · · · │
5│O X O O · · · │
 └─────────────┘
```

---

## Testing Strategy

### Unit Tests Structure

```python
# tests/test_env.py

def test_initial_state():
    """Verify environment initializes correctly."""
    env = ConnectFourEnv()
    assert env.board.shape == (6, 7)
    assert np.all(env.board == 0)
    assert env.agent_selection == "player_1"

def test_valid_moves():
    """Test piece placement in empty columns."""
    env = ConnectFourEnv()
    env.reset()

    # Drop piece in column 3
    env.step(3)
    assert env.board[5, 3] == 1  # Bottom row, player 1

    # Drop piece in same column (player 2)
    env.step(3)
    assert env.board[4, 3] == 2  # One row up, player 2

def test_invalid_move():
    """Test that invalid moves are rejected properly."""
    env = ConnectFourEnv()
    env.reset()

    # Fill column 0
    for _ in range(6):
        env.step(0)
        if not env.terminations["player_1"]:
            env.step(0)

    # Try to play in full column
    # (Test will depend on how we handle invalid moves)

def test_horizontal_win():
    """Test horizontal win detection."""
    env = ConnectFourEnv()
    env.reset()

    # Player 1 plays: 0, 1, 2, 3 (bottom row)
    # Player 2 plays: 0, 1, 2 (row above)
    for col in range(3):
        env.step(col)  # Player 1
        env.step(col)  # Player 2

    env.step(3)  # Player 1 wins
    assert env.terminations["player_1"]
    assert env.rewards["player_1"] == 1

def test_vertical_win():
    """Test vertical win detection."""
    env = ConnectFourEnv()
    env.reset()

    # Player 1 plays column 3 four times, Player 2 plays column 4
    for _ in range(3):
        env.step(3)  # Player 1
        env.step(4)  # Player 2

    env.step(3)  # Player 1 wins
    assert env.terminations["player_1"]
    assert env.rewards["player_1"] == 1

def test_diagonal_win():
    """Test diagonal win detection."""
    # Set up a diagonal win scenario
    # This requires careful move sequencing

def test_draw():
    """Test draw detection when board fills."""
    # Fill board without creating four-in-a-row
    # Verify draw state

def test_action_mask():
    """Test action mask correctly identifies valid moves."""
    env = ConnectFourEnv()
    env.reset()

    mask = env.action_mask()
    assert np.all(mask == 1)  # All columns available initially

    # Fill column 0
    for _ in range(6):
        env.step(0)
        if env.terminations["player_1"]:
            break
        env.step(1)  # Alternate with column 1

    # Column 0 should now be invalid
    if not env.terminations["player_1"]:
        mask = env.action_mask()
        assert mask[0] == 0
```

### Integration Testing

```python
def test_pettingzoo_api_compliance():
    """Test PettingZoo API test suite."""
    from pettingzoo.test import api_test
    env = ConnectFourEnv()
    api_test(env, num_cycles=100, verbose_progress=False)

def test_full_game():
    """Simulate a complete game and verify consistency."""
    env = ConnectFourEnv()
    env.reset()

    move_sequence = [3, 4, 3, 4, 3, 4, 3]  # Player 1 wins vertically in column 3
    for i, move in enumerate(move_sequence):
        env.step(move)
        if env.terminations[env.agents[0]]:
            # Game should end after move 6 (index 6, player 1's 4th move)
            assert i == 6
            assert env.rewards["player_1"] == 1
            assert env.rewards["player_2"] == -1
            break

def test_random_game():
    """Play random valid game to completion."""
    env = ConnectFourEnv()
    env.reset()

    max_moves = 42  # 6 * 7 board size
    moves = 0

    while not any(env.terminations.values()) and moves < max_moves:
        # Get valid actions
        mask = env.action_mask()
        valid_actions = [i for i, valid in enumerate(mask) if valid]

        # Choose random valid action
        action = np.random.choice(valid_actions)
        env.step(action)
        moves += 1

    # Game must end (win or draw)
    assert any(env.terminations.values())
```

---

## Implementation Steps

Each step should produce a testable, reviewable unit of functionality.

### Step 1: Project Setup
- [ ] Create `src/` directory structure
- [ ] Create `src/__init__.py` and `src/envs/__init__.py`
- [ ] Create empty `src/envs/connect_four.py`
- [ ] Update `pyproject.toml` with dependencies: `pettingzoo`, `numpy`, `pytest`
- [ ] Install dependencies via `uv sync`

**Verification**: Can import the module structure without errors.

### Step 2: Core Game Logic (Internal Methods)
- [ ] Implement board initialization in `ConnectFourEnv.__init__()`
- [ ] Implement `is_valid_move(column)`
- [ ] Implement `make_move(column)` with gravity logic
- [ ] Implement `_count_direction()` helper
- [ ] Implement `check_win(row, col)` with directional checking
- [ ] Implement `is_draw()`

**Verification**: Write unit tests for each method; verify win detection in all 4 directions.

### Step 3: PettingZoo AEC Interface
- [ ] Implement `ConnectFourEnv` class inheriting from `AECEnv`
- [ ] Define `metadata`, `observation_spaces`, `action_spaces`
- [ ] Implement `reset(seed, options)`
- [ ] Implement `observe(agent)`
- [ ] Implement `step(action)` with reward assignment
- [ ] Implement `action_mask()`
- [ ] Add `_get_opponent()` helper

**Verification**:
- Run PettingZoo API test: `from pettingzoo.test import api_test; api_test(ConnectFourEnv())`
- Manually play a scripted game, verify state transitions

### Step 4: Rendering
- [ ] Implement `_render_ansi()` method
- [ ] Implement `render()` dispatching logic
- [ ] Test rendering at various game states

**Verification**: Visual inspection of rendered boards; compare against expected output.

### Step 5: Comprehensive Testing
- [ ] Create `tests/test_env.py`
- [ ] Write tests for initial state
- [ ] Write tests for move validation and placement
- [ ] Write tests for horizontal, vertical, and diagonal wins
- [ ] Write tests for draw detection
- [ ] Write tests for invalid move handling
- [ ] Write tests for action masking
- [ ] Write integration tests (PettingZoo API compliance, full games, random games)
- [ ] Run full test suite with `pytest`

**Verification**: All tests pass; 100% coverage of game logic.

### Step 6: Documentation and Polish
- [ ] Add docstrings to all public methods
- [ ] Add type hints throughout
- [ ] Update `src/envs/__init__.py` to export `ConnectFourEnv`
- [ ] Update `docs/STRUCTURE.md` to remove `( )` markers from implemented components
- [ ] Create example usage script in `scripts/` (optional, for manual testing)

**Verification**: Code is documented; imports work cleanly; documentation is updated.

---

## Expected Outcomes

After completing this implementation:

1. **Functional Environment**: Fully working Connect Four game adhering to PettingZoo AEC API
2. **Tested Core Logic**: All game rules validated through comprehensive test suite
3. **Ready for Phase 1 Next Steps**: Can proceed to implement baseline agents (random, heuristic)
4. **Self-play Ready**: Environment supports both multi-agent and self-play training without additional wrappers
5. **Extensible Foundation**: Clean implementation enables future enhancements (e.g., variable board sizes)

---

## Future Considerations

**Potential Enhancements** (out of scope for initial implementation):
- Configurable board dimensions (m, n, k parameters)
- Enhanced rendering modes (colors, Unicode pieces)
- Move history tracking for game replay
- Zobrist hashing for efficient state caching
- Optimized win detection using bitboards

**Defer until needed**: Follow minimalist principle—implement only what's necessary for current goals.
