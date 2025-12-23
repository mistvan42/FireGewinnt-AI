# Console UI Implementation Plan

## Overview

Build an interactive console-based UI that allows humans to play Connect Four against AI agents. This provides immediate manual testing capability for evaluating agent behavior and serves as the primary interactive interface before a graphical UI is developed.

## Requirements

**Core Functionality:**
- Allow human player to compete against any AI agent (Random, Heuristic, or future trained models)
- Display real-time board state after each move
- Accept and validate human input for column selection
- Support both human-first and AI-first play orders
- Provide clear feedback for invalid moves
- Show game outcome (win/loss/draw) with final board state

**User Experience:**
- Clean, intuitive console interface with clear prompts
- Column numbers visible for easy reference
- Move history display (optional, for game review)
- Ability to play multiple games in sequence
- Option to quit at any time

**Technical Constraints:**
- Minimal dependencies (standard library + existing project deps)
- Reuse existing environment rendering (`ConnectFourEnv.render()`)
- Integrate with existing agent interface (`BaseAgent.select_action()`)
- Follow project's minimalist coding style

---

## Architecture

### Component Breakdown

```
┌─────────────────────────────────────────────────────────────┐
│                      Console UI Module                      │
│                    (src/ui/console.py)                      │
└─────────────────────────────────────────────────────────────┘
                              │
                              │ uses
                              ▼
        ┌───────────────────────────────────────────┐
        │                                           │
        │  ┌─────────────────┐  ┌────────────────┐ │
        │  │  ConnectFourEnv │  │   BaseAgent    │ │
        │  │  - step()       │  │ - select_action│ │
        │  │  - render()     │  └────────────────┘ │
        │  │  - reset()      │                      │
        │  │  - observe()    │   RandomAgent        │
        │  │  - action_mask()│   HeuristicAgent     │
        │  └─────────────────┘   DQNAgent (future) │
        │                                           │
        └───────────────────────────────────────────┘
```

### Key Classes/Functions

**1. `ConsoleGame` class**
   - Main orchestrator for human vs AI gameplay
   - Manages game loop, input handling, display updates
   - Tracks game state and player roles

**2. `HumanAgent` class**
   - Implements `BaseAgent` interface for consistency
   - Handles console input for action selection
   - Validates moves using action mask
   - Provides retry logic for invalid inputs

**3. `play_interactive()` function**
   - Entry point for starting interactive games
   - Handles agent selection and setup
   - Manages multi-game sessions

---

## Implementation Details

### 1. HumanAgent Class

The `HumanAgent` implements the standard `BaseAgent` interface, allowing it to be used interchangeably with AI agents in the game loop.

**Key behaviors:**
- Prompt user for column input (0-6)
- Validate input is numeric and within range
- Check against action mask (column not full)
- Retry on invalid input with clear error messages
- Support 'q' or 'quit' commands to exit

**Pseudocode:**
```python
class HumanAgent(BaseAgent):
    def select_action(self, observation, action_mask):
        while True:
            # Display valid columns
            valid_cols = [i for i, valid in enumerate(action_mask) if valid]

            # Get user input
            user_input = input(f"Choose column {valid_cols}: ")

            # Handle quit command
            if user_input.lower() in ['q', 'quit']:
                raise KeyboardInterrupt

            # Validate and return
            try:
                action = int(user_input)
                if action_mask[action]:
                    return action
                else:
                    print("Column full! Try again.")
            except (ValueError, IndexError):
                print("Invalid input! Enter a number 0-6.")
```

### 2. ConsoleGame Class

Orchestrates the interactive game session, managing the environment and agents.

**Responsibilities:**
- Initialize environment and agents
- Run game loop until termination
- Coordinate turn-taking between human and AI
- Display board state and game progress
- Report final outcome

**Game Loop Flow:**
```
1. Reset environment
2. Render initial empty board
3. Loop until game ends:
   a. Get current agent
   b. Get observation and action mask
   c. If human: prompt for input
   d. If AI: call select_action()
   e. Execute step in environment
   f. Render updated board
   g. Check for termination
4. Display final result (winner/draw)
5. Ask if user wants to play again
```

**Pseudocode:**
```python
class ConsoleGame:
    def __init__(self, human_agent, ai_agent, human_plays_first=True):
        self.env = ConnectFourEnv(render_mode="human")
        self.human = human_agent
        self.ai = ai_agent

        # Map environment player IDs to agents
        if human_plays_first:
            self.agents = {"player_1": human, "player_2": ai}
            self.roles = {"player_1": "You", "player_2": ai.name}
        else:
            self.agents = {"player_1": ai, "player_2": human}
            self.roles = {"player_1": ai.name, "player_2": "You"}

    def play_game(self):
        self.env.reset()
        print("\nGame Start!")
        self.env.render()

        while not any(self.env.terminations.values()):
            current_player = self.env.agent_selection
            agent = self.agents[current_player]
            role = self.roles[current_player]

            obs = self.env.observe(current_player)
            mask = self.env.action_mask()

            print(f"\n{role}'s turn")
            action = agent.select_action(obs, mask)

            if self.agents[current_player] == self.ai:
                print(f"{self.ai.name} plays column {action}")

            self.env.step(action)
            self.env.render()

        # Display result
        self._show_result()

        return self._get_winner()

    def _show_result(self):
        if self.env.rewards["player_1"] == 1:
            winner_role = self.roles["player_1"]
        elif self.env.rewards["player_2"] == 1:
            winner_role = self.roles["player_2"]
        else:
            winner_role = None

        print("\n" + "="*40)
        if winner_role:
            print(f"Game Over! {winner_role} wins!")
        else:
            print("Game Over! It's a draw!")
        print("="*40)
```

### 3. Interactive Play Function

Entry point that handles game setup, agent selection, and multi-game sessions.

**Features:**
- Let user choose which AI opponent to face
- Choose who plays first (human or AI)
- Track statistics across multiple games
- Clean exit handling

**Pseudocode:**
```python
def play_interactive():
    print("Welcome to Connect Four!")
    print("="*40)

    # Choose opponent
    print("\nSelect opponent:")
    print("1. Random Agent")
    print("2. Heuristic Agent")
    choice = input("Enter choice (1-2): ")

    if choice == "1":
        ai = RandomAgent(name="Random")
    else:
        ai = HeuristicAgent(name="Heuristic")

    # Choose play order
    order = input("\nDo you want to play first? (y/n): ")
    human_first = order.lower() in ['y', 'yes']

    human = HumanAgent(name="Human")

    # Game session
    wins = 0
    losses = 0
    draws = 0

    while True:
        try:
            game = ConsoleGame(human, ai, human_plays_first=human_first)
            winner = game.play_game()

            # Update stats
            if winner == "human":
                wins += 1
            elif winner == "ai":
                losses += 1
            else:
                draws += 1

            # Show cumulative stats
            print(f"\nYour record: {wins}W - {losses}L - {draws}D")

            # Play again?
            again = input("\nPlay again? (y/n): ")
            if again.lower() not in ['y', 'yes']:
                break

        except KeyboardInterrupt:
            print("\n\nThanks for playing!")
            break

    print(f"\nFinal record: {wins}W - {losses}L - {draws}D")
    print("Goodbye!")
```

### 4. Integration with Existing Code

**No modifications needed to:**
- `ConnectFourEnv` - already provides `render()` method
- `BaseAgent` - interface works perfectly for human agents
- Existing AI agents - work as-is via polymorphism

**New files created:**
- `src/ui/__init__.py` - package initialization
- `src/ui/console.py` - console UI implementation
- `scripts/play.py` - executable entry point

---

## Error Handling

**Invalid Input:**
- Non-numeric input → show error, re-prompt
- Out-of-range column → show error, re-prompt
- Full column → show error, re-prompt
- Empty input → treat as invalid, re-prompt

**Graceful Exit:**
- Support Ctrl+C (KeyboardInterrupt) at any prompt
- Clean up environment resources
- Show statistics before exit

**Edge Cases:**
- Action mask has no valid moves → shouldn't happen in Connect Four, but environment handles it
- Environment step errors → let them propagate (indicates bug)

---

## Testing Strategy

**Manual Testing Checklist:**
1. Start game, verify board renders correctly
2. Play valid moves, verify board updates
3. Try invalid inputs (letters, out of range, full columns)
4. Complete a game to win condition
5. Complete a game to draw (full board)
6. Test quit command mid-game
7. Test Ctrl+C interrupt
8. Play multiple sequential games
9. Verify statistics tracking
10. Test both play order options (human first, AI first)

**Integration Testing:**
```python
# Test human agent in programmatic mode
def test_human_agent_programmatic():
    """Test HumanAgent can be used in automated tests."""
    agent = HumanAgent()

    # Mock stdin for testing
    with patch('builtins.input', return_value='3'):
        obs = np.zeros((6, 7), dtype=np.int8)
        mask = np.ones(7, dtype=np.int8)
        action = agent.select_action(obs, mask)
        assert action == 3
```

---

## Implementation Steps

### Step 1: Create UI Package Structure
- [x] Create `src/ui/` directory
- [x] Create `src/ui/__init__.py` with exports
- [x] Update `docs/STRUCTURE.md` to remove `( ui/ )` markers

### Step 2: Implement HumanAgent Class
- [x] Create `src/ui/console.py`
- [x] Implement `HumanAgent(BaseAgent)` class
- [x] Add `select_action()` with input validation
- [x] Add quit command support
- [x] Test manually with standalone script

### Step 3: Implement ConsoleGame Class
- [x] Add `ConsoleGame` class to `console.py`
- [x] Implement `__init__()` with agent assignment
- [x] Implement `play_game()` method with main loop
- [x] Implement `_show_result()` for game outcome display
- [x] Test with RandomAgent and HeuristicAgent

### Step 4: Implement Interactive Play Function
- [x] Add `play_interactive()` function
- [x] Implement agent selection menu
- [x] Implement play order selection
- [x] Add statistics tracking
- [x] Add multi-game loop with "play again" prompt
- [x] Handle KeyboardInterrupt gracefully

### Step 5: Create Executable Script
- [x] Create `scripts/play.py` as entry point
- [x] Add shebang and imports
- [x] Call `play_interactive()` from main
- [x] Test end-to-end user experience

### Step 6: Documentation and Polish
- [x] Update main `README.md` with usage instructions
- [x] Add docstrings to all classes and functions
- [x] Add inline comments for non-obvious logic
- [x] Update `docs/plan/PLAN.md` Phase 1 step 3 as complete
- [x] Update `docs/STRUCTURE.md` if needed

### Step 7: Final Testing
- [x] Complete manual testing checklist
- [x] Test against RandomAgent (easy opponent)
- [x] Test against HeuristicAgent (harder opponent)
- [x] Verify all error paths work correctly
- [x] Ensure clean exit in all scenarios

---

## Expected File Structure After Implementation

```
src/ui/
├── __init__.py           # Export HumanAgent, ConsoleGame, play_interactive
└── console.py            # Full implementation (~150-200 lines)

scripts/
└── play.py               # Entry point (~10-15 lines)
```

---

## Design Rationale

**Why HumanAgent inherits BaseAgent:**
- Enables polymorphic treatment of all players
- Simplifies game loop (no special casing)
- Makes testing easier (can mock input)
- Consistent with project architecture

**Why ConsoleGame is a class:**
- Encapsulates game state and configuration
- Allows easy extension (e.g., adding move history)
- Cleaner than passing many parameters to functions
- But kept minimal - no unnecessary abstraction

**Why not use external UI libraries:**
- Stick to stdlib for simplicity and zero extra dependencies
- Console I/O sufficient for testing purposes
- Easier to maintain and debug
- Faster implementation

**Why separate scripts/play.py:**
- Clear entry point for users
- Separates executable from library code
- Makes module importable for testing
- Follows project convention (see `scripts/demo_*.py`)

---

## Future Extensions

Once console UI is working, easy enhancements:

1. **Move History Display**: Show numbered list of past moves
2. **Undo Feature**: Allow human to take back last move(s)
3. **Hints**: Show suggested moves from heuristic agent
4. **Save/Load Games**: Persist game state to file
5. **Color Output**: Use ANSI codes for prettier display
6. **AI Thinking Time**: Add brief delay for AI moves (UX)

These should wait until Phase 5 (Polish) unless user requests earlier.

---

## Dependencies

**Required (already in project):**
- `numpy` - board state handling
- `pettingzoo` - environment
- Existing agents and environment

**Standard Library:**
- `sys` - stdin/stdout handling
- `typing` - type hints

**No new dependencies needed.**

---

## Completion Criteria

Phase 1, Step 3 is complete when:
- ✅ Human can play full game against AI via console
- ✅ All valid moves accepted and processed correctly
- ✅ Invalid moves rejected with clear feedback
- ✅ Board state clearly displayed after each move
- ✅ Game outcome correctly determined and shown
- ✅ Can play multiple games in one session
- ✅ Clean exit handling (quit command + Ctrl+C)
- ✅ Code follows project style (minimal, clean, modular)
- ✅ Documentation updated

This provides solid foundation for Phase 2 (Initial RL training), where trained agents can be evaluated interactively.

---

## Implementation Summary

**Status**: ✅ COMPLETE

**Files Created**:
- `src/ui/__init__.py` (6 lines)
- `src/ui/console.py` (239 lines)
- `scripts/play.py` (7 lines)
- `tests/test_console.py` (91 lines)

**Files Modified**:
- `docs/STRUCTURE.md` - Updated to reflect implemented UI module
- `docs/plan/PLAN.md` - Marked Phase 1 Step 3 as complete

**Test Results**:
- All 38 tests passing (6 new console UI tests + 32 existing tests)
- Zero regressions
- Full coverage of HumanAgent input validation and ConsoleGame flow

**Key Features Implemented**:
1. **HumanAgent** - Implements BaseAgent interface with console input handling
2. **ConsoleGame** - Orchestrates human vs AI gameplay with clean UI
3. **play_interactive()** - Entry point with agent selection and statistics tracking
4. **Comprehensive Error Handling** - Invalid input, full columns, quit commands
5. **Multi-game Sessions** - Play repeatedly with cumulative statistics

**Code Quality**:
- Minimal and focused (~250 lines total implementation)
- Clean docstrings on all public APIs
- No external dependencies beyond existing project stack
- Follows project's minimalist coding style

**Usage**:
```bash
uv run python scripts/play.py
```

The console UI is now ready for manual testing and evaluation of AI agents.
