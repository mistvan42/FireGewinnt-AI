# FireGewinnt-AI

A home research project that trains reinforcement learning agents to play Connect Four
(German: *Vier Gewinnt*) through self-play, on a single consumer GPU (GTX 1050 Ti, 4 GB).

> **Status: early experiments.** The training pipeline works end to end; the current focus is stabilizing
> self-play so agents keep the strength they reach. See [Early experiments](#early-experiments).

## Goals

1. **Compare algorithms**: value-based (DQN), policy-based (PPO) and evolutionary methods (genetic algorithms, NEAT).
2. **Compare architectures**: feedforward, convolutional and transformer networks under the same algorithm.
3. **Compare training paradigms**: pure self-play against population-based training.
4. **Play against the result**: a console UI first, later a graphical one and agent tournaments.

DQN is the first algorithm; PPO and evolutionary methods come next.

## What is integrated

```mermaid
flowchart LR
    Env[Connect Four environment] --> Trainer[Self-play trainer]
    Trainer -->|transitions| Agent[DQN agent + replay buffer]
    Agent -->|moves| Trainer
    Net[Feedforward / CNN / Transformer] --> Agent
    Trainer --> Eval[Evaluation vs random and heuristic]
    Trainer --> Ckpt[Checkpoints]
    Ckpt --> UI[Console play]
```

| Area | Techniques |
|------|------------|
| Environment | Connect Four on the PettingZoo AEC API, with action masking |
| Baselines | Random agent; heuristic agent (win if possible, block, prefer the center) |
| DQN | Experience replay, target network, Double DQN, Huber loss, gradient clipping, clamped target values |
| Exploration | Epsilon-greedy, with a higher minimum while the replay buffer fills |
| Self-play | One network plays both sides and always sees the board from its own perspective |
| Networks | MLP; CNN over separate own/opponent channels; transformer over the 42 board cells |
| GPU efficiency | Pre-allocated replay buffer, pinned memory, larger and less frequent training batches (about 4× faster) |
| Experiments | Periodic evaluation, CSV metrics, checkpoints, plotting, hyperparameter grid search |

**In progress, not in this repository yet:**

- **Opponent pool**: some games are played against frozen past versions of the agent, to counter policy cycling.
- **GPU-batched environment**: many games simulated in parallel as tensor operations. In a CPU-only
  benchmark it reached up to about 25× the episode throughput of the sequential trainer. It has not been
  benchmarked on the GPU, nor has its learning quality been compared with the sequential trainer.

## Early experiments

Win rate against the heuristic agent, measured over 50 games per evaluation:

| Run | Episodes | Peak | Final | Mean of last 20 evaluations |
|-----|---------:|-----:|------:|----------------------------:|
| MLP, best of a 36-run grid search | 10k | 60% | 46% | n/a (too few evaluations) |
| CNN, pure self-play | 10k | 66% | 10% | 13% |
| CNN, pure self-play, slower target updates | 20k | 70% | 2% | 11% |
| CNN, 50% opponent pool | 10k | 54% | 14% | 18% |
| CNN, 30% opponent pool | 20k | 62% | 24% | 18% |
| CNN, longer run with a lower learning rate | 40k | 82% | 48% | 26% |

These are single runs, not averages over seeds, and 50 games is a small sample. Peaks are the luckiest
of many noisy evaluations, so the last column is the fairest indicator of strength.

**What this suggests**

- **Policy cycling is the next problem to solve.** Agents reach up to 82% in single evaluations, but don't yet
  hold it while training against their own changing policy.
- **Stability is now the limiting factor.** The CNN peaked higher than the MLP.
- **The opponent pool may soften the collapse** but does not prevent it.
- **The transformer is implemented**; its comparison run is still ahead.

## Getting started

Requires [uv](https://docs.astral.sh/uv/). Dependencies are pinned to Python 3.11 and PyTorch 2.0.1 with CUDA 11.7;
the agent falls back to the CPU when no GPU is available.

```bash
git clone https://github.com/mistvan42/FireGewinnt-AI.git
cd FireGewinnt-AI
uv sync

# Run the tests
uv run pytest

# Play against the random or heuristic agent
uv run python scripts/play.py

# Train an agent: --network feedforward | cnn | transformer
uv run python scripts/train.py --network cnn --episodes 10000 --target-update-freq 4000 --checkpoint-dir experiments/runs/my_run

# Plot the win rates, then play against the best checkpoint
uv run python scripts/plot_metrics.py experiments/runs/my_run
uv run python scripts/play.py --checkpoint experiments/runs/my_run/checkpoints/ep_best.pt
```

Trained checkpoints are not included in the repository.

## Where it could continue

1. **Stabilize self-play.** Finish the opponent pool, or try a curriculum: random, then heuristic, then self-play.
2. **Train separate first- and second-player networks.** Moving first is a real advantage in Connect Four, and
   the shared network may be hiding that asymmetry.
3. **Finish the batched GPU training**, making longer runs and multiple seeds affordable.
4. **Run the architecture comparison properly**: three seeds for each of the three networks.
5. **Add PPO and evolutionary agents**, the original algorithm comparison.
6. **Add tree search** (AlphaZero-style MCTS). This is a new idea outside the original plan, but a natural fit
   for a small, deterministic, perfect-information game.
7. **Build a graphical UI and a tournament system.**

## Documentation

- [Project structure](docs/STRUCTURE.md)
- [Development plan](docs/plan/PLAN.md), with detailed plans per phase alongside it
- [Known issues and deferred work](docs/TODO.md)
