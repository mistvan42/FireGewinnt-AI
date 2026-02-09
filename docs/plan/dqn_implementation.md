# DQN Implementation Plan

## Overview

Implement Deep Q-Network (DQN) for Connect Four with modular architecture that separates the DQN algorithm from neural network architecture. This enables testing different network types (feedforward, CNN, transformer) without rewriting DQN logic.

## Architecture

### Three-Layer Design

1. **Q-Network Interface** (`src/networks/q_network.py`): Abstract base class defining Q-value computation contract
2. **DQN Agent** (`src/agents/dqn/agent.py`): Core RL algorithm (Bellman updates, target network, epsilon-greedy)
3. **Concrete Networks** (`src/networks/feedforward.py`): Specific implementations starting with simple MLP

**Rationale**: Decoupling allows fair comparison of architectures under identical training conditions

## Component Details

### 1. Q-Network Interface (`src/networks/q_network.py`)

Abstract base class inheriting from `nn.Module` with required methods:
- `forward(state) -> q_values`: Compute Q-values for all actions
- `get_input_shape()`: Return (6, 7) for Connect Four
- `get_output_size()`: Return 7 (number of actions)

Must handle both single states and batches.

### 2. Feedforward Q-Network (`src/networks/feedforward.py`)

Simple MLP baseline:
- Flatten 6x7 board to vector of 42
- Two hidden layers (128 units each) with ReLU
- Output layer: 7 Q-values (no activation)
- Configurable hidden sizes

### 3. Replay Buffer (`src/agents/dqn/replay_buffer.py`)

Store transitions: `(state, action, reward, next_state, done)`
- Circular buffer with fixed capacity (10k-100k typical)
- `push()`: Add transition (FIFO eviction when full)
- `sample(batch_size)`: Random batch of experiences
- Returns tensors ready for training

### 4. DQN Agent (`src/agents/dqn/agent.py`)

Inherits from `BaseAgent`, accepts any `QNetwork` implementation.

**Core algorithm pseudocode**:
```
Initialization:
  - Online network (for action selection)
  - Target network (for stable Q-targets, periodic sync)
  - Replay buffer
  - Hyperparameters: gamma, epsilon, learning_rate, batch_size, target_update_freq

select_action(observation, action_mask):
  if random() < epsilon:
    return random_valid_action
  else:
    q_values = q_network(observation)
    mask invalid actions (set Q to -inf)
    return argmax(q_values)

update(state, action, reward, next_state, done):
  buffer.push(transition)
  if buffer_size >= batch_size:
    batch = buffer.sample(batch_size)
    current_q = q_network(states)[actions]
    target_q = rewards + gamma * max(target_network(next_states)) * (1 - dones)
    loss = MSE(current_q, target_q)
    backpropagate(loss)

  if steps % target_update_freq == 0:
    target_network.copy_weights(q_network)

  if done:
    epsilon = max(epsilon_end, epsilon * epsilon_decay)
```

**Key hyperparameters**: gamma (0.99), epsilon_decay (0.995), target_update_freq (100), learning_rate (1e-3)

## Implementation Steps

Progressive implementation with testable milestones:

### Step 1: Networks
- [x] Create `src/networks/` directory
- [x] Implement `QNetwork` abstract base class
- [x] Implement `FeedforwardQNetwork`
- [x] Test forward pass with single state and batches

### Step 2: Replay Buffer
- [x] Create `src/agents/dqn/` directory
- [x] Implement `ReplayBuffer` with push/sample methods
- [x] Test circular buffer behavior and batch sampling

### Step 3: DQN Agent (Action Selection)
- [x] Implement `DQNAgent.__init__()` with networks and buffer
- [x] Implement `select_action()` with epsilon-greedy
- [x] Test action masking for invalid moves

### Step 4: DQN Agent (Learning)
- [x] Implement `update()` to store transitions and trigger learning
- [x] Implement `_train_step()` with Bellman update
- [x] Implement target network synchronization
- [x] Test on toy problem (loss should decrease)

## Common Issues

- **Agent always chooses same action**: Increase epsilon, check network initialization
- **Training unstable**: Reduce learning rate, use gradient clipping
- **Doesn't learn from sparse rewards**: Train longer (100+ episodes), increase buffer size
- **Learns to draw but not win**: Increase exploration early on
