# Fiergewinnt AI - Project Structure

## Project Overview

**Fiergewinnt AI** is a reinforcement learning research home-project focused on training AI agents to play Connect Four (Vier Gewinnt). The project serves as an experimental platform to compare different RL algorithms, neural network architectures, and training paradigms.

### Core Goals

1. **Algorithm Comparison**: Evaluate how different RL approaches learn the game:
   - Value-based: DQN, Double DQN, Dueling DQN
   - Policy-based: PPO, A3C
   - Evolutionary methods: Genetic algorithms, NEAT
   - Multi-agent: Self-play vs population-based training

2. **Architecture Exploration**: Test various neural network designs:
   - Feedforward networks (simple baseline)
   - Convolutional networks (spatial pattern recognition)
   - Transformers (attention-based learning)
   - NEAT (topology and weight evolution)

3. **Interactive Evaluation**: Provide interfaces for human-AI gameplay:
   - Console-based UI (initial implementation)
   - Graphical UI (future enhancement)
   - Tournament system for AI vs AI evaluation

---

## Repository Structure
( * ) indicates not yet implemented

```
fiergewinnt-ai/
│
├── docs/                          # Project documentation
│   ├── STRUCTURE.md              # This file - project overview and structure
│   ├── TODO.md                   # Known issues and deferred work items
│   ├── plan/                     # Development planning
│   │   ├── PLAN.md               # Development workflow and milestones
│   │   └── connect_four_environment.md  # Connect Four environment implementation plan
│   ├── ( ALGORITHMS.md )         # RL algorithm implementations and comparisons
│   └── ( EXPERIMENTS.md )        # Training logs, results, and insights
│
├── src/                          # Main source code
│   ├── __init__.py
│   │
│   ├── envs/                     # Game environment implementations
│   │   ├── __init__.py
│   │   └── connect_four.py      # PettingZoo/Gymnasium compatible environment with core game rules and state management
│   │
│   ├── agents/                   # Agent implementations
│   │   ├── __init__.py
│   │   ├── base_agent.py        # Abstract base class for all agents
│   │   ├── random_agent.py      # Baseline random player
│   │   ├── heuristic_agent.py   # Simple rule-based baseline player
│   │   ├── dqn/
│   │   │   ├── __init__.py
│   │   │   ├── agent.py         # DQN agent implementation
│   │   │   └── replay_buffer.py # Experience replay
│   │   ├── ( ppo/ )
│   │   │   ├── ( __init__.py )
│   │   │   └── ( agent.py )     # PPO agent implementation
│   │   └── ( evolutionary/ )
│   │       ├── ( __init__.py )
│   │       ├── ( genetic.py )   # Genetic algorithm
│   │       └── ( neat_agent.py ) # NEAT implementation
│   │
│   ├── networks/                  # Neural network architectures
│   │   ├── __init__.py
│   │   ├── q_network.py          # Abstract Q-network base class
│   │   ├── feedforward.py        # Simple MLP networks
│   │   ├── convolutional.py      # CNN for board patterns (2-channel binary input, 3×3 convs)
│   │   └── transformer.py        # Attention-based architecture (42-token sequence, encoder)
│   │
│   ├── training/                 # Training infrastructure
│   │   ├── __init__.py
│   │   ├── trainer.py           # SelfPlayTrainer: self-play loop, eval, checkpointing
│   │   ├── ( population.py )    # Population-based training
│   │   └── ( evaluator.py )     # Agent evaluation and benchmarking
│   │
│   ├── ui/                       # User interfaces
│   │   ├── __init__.py
│   │   ├── console.py            # Console-based game interface with HumanAgent, ConsoleGame, and play_interactive
│   │   └── ( graphics.py )       # [Future] Graphical UI
│   │
│   └── utils/                    # Utility functions
│       ├── __init__.py
│       ├── obs_utils.py         # normalize_obs: symmetric board representation
│       ├── metrics_utils.py     # MetricsTracker: buffers and exports training/eval CSVs
│       ├── ( checkpoint_utils.py ) # Model saving/loading
│       └── ( config_utils.py )  # Configuration management
│
├── ( configs/ )                  # Configuration files
│   ├── ( default.yaml )         # Default training configuration
│   ├── ( dqn.yaml )             # DQN-specific settings
│   └── ( ppo.yaml )             # PPO-specific settings
│
├── experiments/                  # Experiment outputs
│   ├── runs/                    # Training runs: {timestamp}/training.log + checkpoints/
│   └── grid_search/             # Grid search outputs: {timestamp}/{run_name}/checkpoints/ + results.csv + summary.md
│
├── tests/                        # Unit and integration tests
│   ├── __init__.py
│   ├── test_env.py               # Connect Four environment tests
│   ├── test_agents.py            # Baseline agent tests
│   ├── test_console.py           # Console UI tests
│   ├── test_networks.py          # Neural network tests
│   ├── test_replay_buffer.py     # Replay buffer tests
│   ├── test_dqn_agent.py         # DQN agent tests
│   └── ( test_training.py )
│
├── scripts/                      # Executable scripts
│   ├── demo_env.py               # Environment demonstration
│   ├── demo_agents.py            # Agent demonstration and tournaments
│   ├── play.py                   # Interactive play against AI agents
│   ├── train.py                  # DQN self-play training entry point
│   ├── grid_search.py            # 4-axis hyperparameter grid search (lr × target_update_freq × eps_decay_pct × episodes)
│   ├── plot_metrics.py           # Plot eval win rates from a training run directory
│   └── ( tournament.py )         # Run agent tournaments
│
├── pyproject.toml               # uv/pip dependency management
├── README.md                    # Project introduction: goals, techniques, results, next steps
└── .gitignore
```

---

## Key Components

### 1. Environment (`src/envs/`)

**Purpose**: Implement Connect Four game logic compatible with PettingZoo AEC API.

**Rationale**: Using PettingZoo's standard interface ensures:
- Natural fit for turn-based two-player games
- Support for both multi-agent and self-play training
- Clean separation between game logic and training
- Future compatibility with multi-agent RL tools

**Implementation**:
- connect_four.py: Complete environment with embedded game logic, providing PettingZoo AEC API

### 2. Agents (`src/agents/`)

**Purpose**: Encapsulate different RL algorithms as modular, interchangeable components.

**Design Pattern**: All agents inherit from `base_agent.py` with standard methods:
- `select_action(observation) -> action`
- `update(experience) -> metrics`
- `save(path)` / `load(path)`

**Rationale**: Uniform interface enables:
- Fair algorithm comparison with identical evaluation
- Easy experimentation with new approaches
- Minimal code duplication

### 3. Networks (`src/networks/`)

**Purpose**: Separate neural architecture from algorithm logic.

**Rationale**: Same algorithm (e.g., DQN) can use different architectures:
- Feedforward: Fast baseline
- CNN: Exploit spatial board structure
- Transformer: Learn positional relationships

This separation allows systematic architecture comparison.

### 4. Training (`src/training/`)

**Purpose**: Orchestrate training workflows (self-play, tournaments, evaluation).

**Key Concepts**:
- **Self-play**: Agent improves by playing against past versions of itself
- **Population-based**: Maintain diverse pool of agents, evolve best performers
- **Evaluation**: Standardized benchmarking against fixed opponents

**Rationale**: Centralized training logic ensures consistent experimentation methodology.

### 5. UI (`src/ui/`)

**Purpose**: Provide human interaction for testing and demonstration.

**Phases**:
1. Console UI: Quick implementation for immediate testing
2. Graphical UI: Better user experience for showcasing results

---

## Technology Stack

### Core Dependencies
- **pettingzoo**: Multi-agent RL environment standard (includes gymnasium.spaces for observation/action spaces)
- **torch**: Neural network implementation
- **numpy**: Numerical operations

### Optional (Future)
- **RLlib**: Advanced distributed training (if needed for scaling)
- **pygame**: Graphical UI
- **tensorboard**: Training visualization

### Development Tools
- **uv**: Python package management
- **pytest**: Testing framework

---

## Notes

- Paths in ( parentheses ) indicate components not yet implemented
- See [docs/plan/PLAN.md](docs/plan/PLAN.md) for development workflow and milestones
