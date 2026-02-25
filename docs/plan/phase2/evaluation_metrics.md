# Phase 2, Task 3: Establish Evaluation Metrics

## Goal

Introduce structured, exportable metrics to track how the DQN agent improves over training. The trainer already prints and logs a human-readable line at each eval interval. This task formalises that into machine-readable CSVs and adds a lightweight plot script to visualise learning curves.

---

## Context

The `SelfPlayTrainer` currently:
- Evaluates every `eval_freq` episodes against `RandomAgent` and `HeuristicAgent`
- Accumulates per-episode losses and reports an interval average at each eval step
- Logs one human-readable line: `Ep {ep} | Loss {avg_loss:.4f} | Eps {eps:.3f} | vs Random {wr:.1%} | vs Heuristic {wr:.1%}`
- Saves checkpoints on a fixed schedule + best-by-heuristic-win-rate

**Gap**: metrics only live in `training.log` (human text). No structured data for plotting or programmatic analysis.

---

## Design

### Two CSV files, one tracker class

| File | Granularity | Columns |
|------|------------|---------|
| `training.csv` | per episode | `episode, avg_loss, epsilon` |
| `eval.csv` | per eval step | `episode, vs_random_wr, vs_random_dr, vs_heuristic_wr, vs_heuristic_dr` |

**Why two files?** Training metrics (loss, epsilon) are produced every episode; eval metrics only every `eval_freq` episodes. Keeping them separate avoids sparse columns and makes plotting straightforward.

### `MetricsTracker` (src/utils/metrics_utils.py)

Pure data recorder. No I/O side effects until `flush()` is called. Holds two in-memory lists and writes them to CSV on demand.

```
MetricsTracker(run_dir: str)
  ├── record_episode(episode, avg_loss, epsilon)      → append to self._train_rows
  ├── record_eval(episode, random_wr, random_dr,
  │                         heuristic_wr, heuristic_dr) → append to self._eval_rows
  └── flush()                                         → write both CSVs
```

`flush()` is called at end of training (and optionally at each eval step for durability). Using `csv.writer` from stdlib — no pandas dependency.

### Integration with `SelfPlayTrainer` (trainer.py)

Minimal diff — 3 lines added:

1. `__init__`: instantiate `MetricsTracker(checkpoint_dir)`
2. Inside `train()`, at the episode-metrics block: `self.metrics.record_episode(ep, avg_loss, epsilon)`
3. Inside the eval block: `self.metrics.record_eval(ep, **eval_results_unpacked)`
4. After the training loop: `self.metrics.flush()`

The `_log()` method stays unchanged — it continues writing human-readable text.

### `scripts/plot_metrics.py`

Standalone script. Takes an experiment directory as argument, reads `eval.csv`, and produces a single plot with two subplots:
- Win rate vs Random (over episodes)
- Win rate vs Heuristic (over episodes)

Saves to `{run_dir}/eval_metrics.png` and shows interactively.

```
Usage:
  uv run scripts/plot_metrics.py experiments/runs/20250224_120000/
```

---

## Program Flow

```
train.py
  └── SelfPlayTrainer.__init__
        └── MetricsTracker(checkpoint_dir)   ← NEW

SelfPlayTrainer.train(num_episodes)
  for ep in range(num_episodes):
    metrics = _run_episode()
    losses.append(metrics["avg_loss"])

    if ep % eval_freq == 0:
      eval_results = _evaluate_all()
      avg_loss = mean(losses); losses = []
      _log(ep, avg_loss, epsilon, eval_results)       ← unchanged
      self.metrics.record_episode(ep, avg_loss, eps)  ← NEW
      self.metrics.record_eval(ep, eval_results)       ← NEW
      _maybe_save_best(eval_results)

    if ep % checkpoint_freq == 0:
      _save_checkpoint(ep)

  self.metrics.flush()   ← NEW (writes training.csv + eval.csv)


plot_metrics.py <run_dir>
  ├── read eval.csv  →  episodes[], random_wr[], heuristic_wr[]
  └── matplotlib: two subplots, save + show
```

---

## File Layout

```
src/utils/
  metrics_utils.py        ← NEW: MetricsTracker class

src/training/
  trainer.py              ← MODIFIED: 4-line integration

scripts/
  plot_metrics.py         ← NEW: standalone plot script

docs/STRUCTURE.md         ← UPDATE: add metrics_utils.py entry
```

---

## Implementation Steps

- [x] **Step 1** — Create `src/utils/metrics_utils.py`
  - `MetricsTracker.__init__(run_dir)`: set paths, init empty lists
  - `record_episode(episode, avg_loss, epsilon)`: append tuple
  - `record_eval(episode, random_wr, random_dr, heuristic_wr, heuristic_dr)`: append tuple
  - `flush()`: write `training.csv` and `eval.csv` with headers using `csv.writer`

- [x] **Step 2** — Integrate into `SelfPlayTrainer`
  - Import `MetricsTracker`
  - In `__init__`: `self.metrics = MetricsTracker(checkpoint_dir)`
  - In `train()` eval block: call `record_episode` and `record_eval`
  - After loop: `self.metrics.flush()`

- [x] **Step 3** — Create `scripts/plot_metrics.py`
  - Parse `sys.argv[1]` as run directory
  - Read `eval.csv` with `csv.DictReader`
  - Plot with `matplotlib`: 2-subplot figure, save + show

- [x] **Step 4** — Update `docs/STRUCTURE.md`
  - Added `metrics_utils.py` and `plot_metrics.py` entries

- [x] **Step 5** — Full training run + analysis
  - Run: `uv run scripts/train.py --episodes 5000 --eval-freq 100 --n-eval 50`
  - Plot saved to `experiments/runs/20260224_140442/eval_metrics.png`

---

## Results (5000 episodes, eval-freq=100, n-eval=50)

**Win rate vs Random**: Improved from ~70% (ep 0) to ~88-92% (ep 4000+). Clear upward trend demonstrating learning.

**Win rate vs Heuristic**: Stuck at 0% throughout. The default hyperparameters are insufficient to beat the heuristic baseline.

**Loss**: Catastrophic divergence starting around episode 500–600. Loss escalates from ~0.4 → 10^22 by ep 4900. Q-values are exploding without gradient clipping.

**Conclusion**: The agent learns to beat random opponents (policy is improving) but Q-value estimates are unstable. The policy improvement despite exploding loss is explained by the fact that relative Q-value ordering (for action selection) can remain useful even when magnitudes are wrong, but this will eventually degrade.

---

## Discovered Work

- [ ] **DQN training stability** (blocking Phase 3 meaningful comparison): Loss diverges exponentially after epsilon reaches minimum (~ep 500). Tracked in [dqn_stability.md](dqn_stability.md) — Double DQN, Huber loss, gradient clipping, lower LR.
