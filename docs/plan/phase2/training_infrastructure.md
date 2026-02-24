# Training Infrastructure Plan

## Overview

Set up minimal self-play training for the DQN agent. A single DQN plays both sides of Connect Four, learning from its own games. Evaluation runs periodically against baseline agents (Random, Heuristic) to track progress.

**Goal**: Clean, runnable training loop with logging and checkpointing. No YAML configs, no TensorBoard, no external experiment frameworks — just Python.

---

## Architecture

Three new components, minimal surface area:

```
src/
├── utils/
│   ├── __init__.py
│   └── obs_utils.py           # normalize_obs(obs, player_id)
└── training/
    ├── __init__.py
    └── trainer.py             # SelfPlayTrainer

scripts/
└── train.py                   # CLI entry point
```

---

## Key Design Decisions

### 1. Observation Normalization (Critical)

The raw board uses absolute player IDs: `1 = player_1's tokens`, `2 = player_2's tokens`. When the DQN plays as player_2, it sees its own pieces as `2` — an asymmetric representation that makes unified learning harder.

**Fix**: before every `select_action` and `update` call, remap the board so the current player's tokens are always `1` and the opponent's are always `2`.

```python
def normalize_obs(obs, player_id):
    """Remap board so current player is always token 1."""
    normalized = np.zeros_like(obs)
    normalized[obs == player_id] = 1
    normalized[(obs != 0) & (obs != player_id)] = 2
    return normalized
```

This gives the network a single consistent "me vs opponent" frame regardless of which side it plays.

### 2. Transition Handling in Self-Play (AEC API)

PettingZoo AEC alternates turns: player_1 acts, then player_2, and so on. The reward for an action is only known once the episode ends (intermediate rewards are all 0). This creates a 2-step delay: player_1's "next state" is the board *after player_2 responds*.

**Solution**: buffer the last `(obs, action)` per player and complete the transition on the following turn.

```
Turn 1: p1 acts → save (obs1_p1, a1_p1)
Turn 2: p2 acts → complete p1's transition: (obs1_p1, a1_p1, reward=0, obs_after_p2, done=False)
                   save (obs1_p2, a1_p2)
Turn 3: p1 acts → complete p2's transition: (obs1_p2, a1_p2, reward=0, obs_after_p1, done=False)
                   save (obs2_p1, a2_p1)
...
Turn N: pX acts → game ends → update BOTH players with terminal rewards from env.rewards
```

At game end, every stored pending transition gets the final outcome reward (+1 win, -1 loss, 0 draw).

### 3. Evaluation Strategy

Every `eval_freq` episodes, play `n_eval` games against each baseline (Random, Heuristic), alternating who goes first. Report win/draw/loss rates. This gives an objective skill signal independent of self-play noise.

### 4. Experiment Artifacts

Each run gets a timestamped directory:
```
experiments/runs/20260224_153000/
├── training.log       # human-readable line per eval interval
└── checkpoints/
    ├── ep_0000.pt
    ├── ep_0500.pt
    └── ep_best.pt     # highest win rate vs heuristic so far
```

---

## Component Details

### `src/utils/obs_utils.py`

Single exported function:

```python
def normalize_obs(obs: NDArray[np.int8], player_id: int) -> NDArray[np.float32]:
    normalized = np.zeros((6, 7), dtype=np.float32)
    normalized[obs == player_id] = 1.0
    normalized[(obs != 0) & (obs != player_id)] = 2.0
    return normalized
```

Returns `float32` — ready for PyTorch without an extra cast in the agent.

---

### `src/training/trainer.py` — `SelfPlayTrainer`

```python
class SelfPlayTrainer:
    def __init__(
        self,
        agent: DQNAgent,
        env: ConnectFourEnv,
        checkpoint_dir: str,
        eval_freq: int = 100,
        checkpoint_freq: int = 500,
        n_eval: int = 50,
    ):
        self.agent = agent
        self.env = env
        self.checkpoint_dir = checkpoint_dir
        self.eval_freq = eval_freq
        self.checkpoint_freq = checkpoint_freq
        self.n_eval = n_eval
        self._best_heuristic_winrate = 0.0
        # Eval opponents created once
        self._eval_opponents = [RandomAgent(), HeuristicAgent()]
```

#### `train(num_episodes: int) -> None`

```
create checkpoint_dir and log file
for episode in range(num_episodes):
    episode_metrics = _run_episode()
    accumulate loss

    if episode % eval_freq == 0:
        eval_results = _evaluate_all()
        _log(episode, avg_loss, eval_results)
        _maybe_save_best(eval_results)
        reset loss accumulator

    if episode % checkpoint_freq == 0:
        _save_checkpoint(episode)
```

#### `_run_episode() -> dict`

```
env.reset()
last_obs = {}    # player_id -> normalized_obs
last_action = {} # player_id -> action

losses = []

while True:
    current = env.agent_selection
    pid = 1 if current == "player_1" else 2
    norm_obs = normalize_obs(env.observe(current), pid)
    mask = env.action_mask()
    action = agent.select_action(norm_obs, mask)

    last_obs[current] = norm_obs
    last_action[current] = action

    env.step(action)
    done = any(env.terminations.values())

    opponent = other player

    if not done and opponent in last_obs:
        # Complete opponent's pending transition (non-terminal)
        opp_pid = ...
        next_opp_obs = normalize_obs(env.observe(opponent), opp_pid)
        metrics = agent.update(last_obs[opponent], last_action[opponent],
                               0.0, next_opp_obs, False)
        if 'loss' in metrics: losses.append(metrics['loss'])
        del last_obs[opponent], last_action[opponent]

    if done:
        # Flush all pending transitions with final rewards
        for player, (s, a) in last_obs.items():
            p_pid = ...
            next_s = normalize_obs(env.observe(player), p_pid)
            reward = float(env.rewards[player])
            metrics = agent.update(s, a, reward, next_s, True)
            if 'loss' in metrics: losses.append(metrics['loss'])
        break

return {'avg_loss': mean(losses) or 0, 'epsilon': agent.epsilon}
```

#### `_evaluate(opponent: BaseAgent) -> dict`

Play `n_eval` games: first half DQN as player_1, second half as player_2. Use `normalize_obs` for DQN observations. Opponent uses raw observation (their own logic). Track wins/draws/losses for DQN.

```
wins, draws, losses = 0, 0, 0
for i in range(n_eval):
    dqn_side = "player_1" if i < n_eval // 2 else "player_2"
    result = _play_eval_game(opponent, dqn_side)
    update counts

return {'win_rate': wins/n_eval, 'draw_rate': draws/n_eval}
```

#### `_play_eval_game(opponent, dqn_side) -> str`

Standard game loop (no learning updates, no epsilon exploration — use `agent.epsilon = 0` temporarily or add a `greedy` flag). Returns "win", "draw", or "loss" from DQN's perspective.

Actually cleaner: temporarily set `agent.epsilon = 0.0` before eval loop, restore after. No need for a separate flag.

#### `_log(episode, avg_loss, eval_results) -> None`

```
line = f"Ep {episode:5d} | Loss {avg_loss:.4f} | Eps {eps:.3f} | vs Random {wr_rand:.1%} | vs Heuristic {wr_heur:.1%}"
print(line)
append line to log file
```

#### `_save_checkpoint(episode: int) -> None`

```python
agent.save(f"{checkpoint_dir}/checkpoints/ep_{episode:04d}.pt")
```

#### `_maybe_save_best(eval_results) -> None`

```python
if eval_results['heuristic']['win_rate'] > self._best_heuristic_winrate:
    self._best_heuristic_winrate = ...
    agent.save(f"{checkpoint_dir}/checkpoints/ep_best.pt")
```

---

### `scripts/train.py`

Simple CLI. Uses `argparse`. Constructs DQN agent + trainer, calls `trainer.train(episodes)`.

**Arguments:**
- `--episodes` (default: 10000)
- `--eval-freq` (default: 100)
- `--checkpoint-freq` (default: 500)
- `--n-eval` (default: 50) — games per eval opponent
- `--lr` (default: 1e-3)
- `--epsilon-decay` (default: 0.995)
- `--buffer-capacity` (default: 10000)
- `--checkpoint-dir` (default: auto-generated `experiments/runs/{timestamp}`)

**Flow:**

```python
args = parse_args()
checkpoint_dir = args.checkpoint_dir or f"experiments/runs/{timestamp}"
os.makedirs(checkpoint_dir / "checkpoints", exist_ok=True)

network = FeedforwardQNetwork()
agent = DQNAgent(network, lr=args.lr, epsilon_decay=args.epsilon_decay, ...)
env = ConnectFourEnv()

trainer = SelfPlayTrainer(agent, env, checkpoint_dir, ...)
print(f"Starting training: {args.episodes} episodes → {checkpoint_dir}")
trainer.train(args.episodes)
print("Done.")
```

**Usage:**
```bash
uv run scripts/train.py
uv run scripts/train.py --episodes 20000 --lr 5e-4
```

---

## Data Flow Diagram

```
┌─────────────────────────────────────┐
│           SelfPlayTrainer           │
│                                     │
│  for episode in range(N):           │
│    ┌──────────────────────────┐     │
│    │      _run_episode()      │     │
│    │                          │     │
│    │  env.reset()             │     │
│    │                          │     │
│    │  loop:                   │     │
│    │    obs = env.observe()   │     │
│    │    obs = normalize_obs() │     │
│    │    action = agent        │     │
│    │      .select_action()   │     │
│    │    env.step(action)      │     │
│    │    agent.update(...)     │──┐  │
│    │                          │  │  │
│    │  [until done]            │  │  │
│    └──────────────────────────┘  │  │
│                                  │  │
│  every eval_freq:                │  │
│    ┌─────────────────────────┐   │  │
│    │     _evaluate_all()     │   │  │
│    │  vs Random, Heuristic   │   │  │
│    └─────────────────────────┘   │  │
│                                  ↓  │
│  every checkpoint_freq:    ReplayBuffer
│    agent.save(path)        + Bellman  │
└─────────────────────────────────────┘
```

---

## Implementation Steps

### Step 1: Observation utility
- [x] Create `src/utils/__init__.py`
- [x] Create `src/utils/obs_utils.py` with `normalize_obs(obs, player_id)`
- [x] Verify: manually remap a sample board and inspect output

### Step 2: Training package skeleton
- [x] Create `src/training/__init__.py`
- [x] Create `src/training/trainer.py` with `SelfPlayTrainer.__init__` and stub methods

### Step 3: Self-play episode loop
- [x] Implement `_run_episode()` with the deferred-transition pattern
- [x] Verified epsilon decays exactly once per episode (fix: save/restore epsilon around terminal flush loop)

### Step 4: Evaluation
- [x] Implement `_play_eval_game()` (greedy DQN vs opponent)
- [x] Implement `_evaluate(opponent)` (n_eval games, alternating sides)
- [x] Implement `_evaluate_all()` across both baseline opponents

### Step 5: Logging and checkpointing
- [x] Implement `_log()` — console + file
- [x] Implement `_save_checkpoint()` and `_maybe_save_best()`
- [x] Implement `train()` orchestrating all the above

### Step 6: CLI script
- [x] Create `scripts/train.py` with argparse
- [x] Test: `uv run scripts/train.py --episodes 200 --eval-freq 50 --n-eval 20`
- [x] Confirm log output appears and checkpoint files are written

### Step 7: Update docs
- [x] Remove `( * )` markers from `src/training/`, `src/utils/` in STRUCTURE.md
- [x] Add `scripts/train.py` as implemented
- [x] Checkmark Phase 2 Task 2 in PLAN.md

---

## Expected Training Output

```
Starting: 10000 episodes → experiments/runs/20260224_153000
Ep     0 | Loss 0.0000 | Eps 1.000 | vs Random  14.0% | vs Heuristic  10.0%
Ep   100 | Loss 0.0821 | Eps 0.606 | vs Random  38.0% | vs Heuristic  18.0%
Ep   200 | Loss 0.0634 | Eps 0.368 | vs Random  55.0% | vs Heuristic  26.0%
Ep   500 | Loss 0.0412 | Eps 0.082 | vs Random  70.0% | vs Heuristic  44.0%
...
```

Checkpoints saved at `ep_0000.pt`, `ep_0500.pt`, `ep_1000.pt`, etc. Best checkpoint (by heuristic win rate) always at `ep_best.pt`.
