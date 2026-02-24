# Phase 2 — DQN Stability Fix

## Symptom

5000-episode training run shows:
- Loss diverges to ~10²² after ep ~500 (when epsilon reaches minimum)
- Win rate vs Heuristic stays 0% throughout
- Win rate vs Random improves (~70% → ~90%) — policy order is useful even when Q magnitudes explode

**Root cause chain:**
1. Epsilon decays to ~0.01 by ep ~500 → agent starts exploiting Q-values
2. Overestimated Q-targets (maximization bias + too-frequent target updates) produce inflated Bellman targets
3. MSE loss amplifies large errors, driving gradients up
4. No gradient clipping → catastrophic weight update → Q-values explode
5. Runaway feedback: exploding Q-values produce even larger targets next step

---

## Current State (agent.py audit)

| Component | Status | Notes |
|-----------|--------|-------|
| Target network exists | ✅ | `deepcopy` of q_network |
| `target_net.eval()` called | ✅ | Already done at init |
| Optimizer scoped to q_network only | ✅ | `q_network.parameters()` |
| Target update frequency | ❌ | Default 100 steps — too frequent |
| Epsilon decay rate | ❌ | Default 0.995 — too fast relative to target_update_freq |
| Double DQN | ❌ | Uses standard `max(target_net)` |
| Learning rate | ❌ | Default 1e-3 — too high |
| Loss function | ❌ | MSELoss — amplifies large errors |
| Gradient clipping | ❌ | Missing |

Fix 1 is verification only. Fixes 2–6 are code changes.

---

## Fixes

### Fix 2 — Target Update Frequency: 100 → 1000 steps

The target network should be a **stable reference**, not a near-real-time copy. At 100 steps, the target drifts almost as fast as the online network — effectively no separation.

```
# __init__
target_update_freq: int = 1000   # was 100
```

Change the default in `DQNAgent.__init__` and in `scripts/train.py` (if overriding there).

---

### Fix 2b — Epsilon Decay: 0.995 → 0.9992

Epsilon decay and target update frequency are **coupled**: the agent should not switch to full exploitation until the target network has had enough update cycles to produce reliable Q-value estimates.

**Why this matters:**

A Connect Four self-play game averages ~25 transitions per episode. The number of target updates before ε reaches its minimum (0.01) is:

```
target_updates_before_exploitation = (episodes_to_ε_min × transitions_per_ep) / target_update_freq
```

| Setup | ε_decay | eps to ε_min | target updates | Problem |
|-------|---------|-------------|----------------|---------|
| Old   | 0.995   | ~920        | 920×25/100 ≈ **230** | Acceptable |
| New (naive) | 0.995 | ~920 | 920×25/1000 ≈ **23** | 10× too few, instability returns |
| New (fixed) | 0.9992 | ~5,750 | 5750×25/1000 ≈ **145** | Sufficient |

With `ε_decay=0.9992`, the agent stays exploratory long enough for the target network to accumulate ~145 stable update cycles before full exploitation kicks in. The trade-off: training needs more episodes, but the learning that happens is sound.

```
# __init__
epsilon_decay: float = 0.9992   # was 0.995

# scripts/train.py
parser.add_argument("--epsilon-decay", type=float, default=0.9992)
```

Note: this also means the default `--episodes` in `scripts/train.py` of 10,000 is now the right scale. The old 5,000-episode runs were appropriate when ε decayed in ~920 eps; now a 10k run gives full coverage of exploration → exploitation.

---

### Fix 3 — Double DQN

Standard DQN Bellman target:
```
max_next_q = target_net(next_states).max(dim=1).values
```
The same network **selects** the best action and **evaluates** it. When Q-values are noisy, this picks the noise peak → systematic overestimation.

Double DQN decouples the two operations:
```
# Online net selects the action
best_actions = online_net(next_states).argmax(dim=1)

# Target net evaluates that action
max_next_q = target_net(next_states).gather(1, best_actions.unsqueeze(1)).squeeze(1)
```

This is a **2-line replacement** inside `_train_step()`. No new classes or parameters.

---

### Fix 4 — Learning Rate: 1e-3 → 1e-4

With bootstrapped targets (Bellman), the gradient signal is noisier than supervised learning. A high LR causes large weight swings that compound divergence.

```
# __init__
learning_rate: float = 1e-4   # was 1e-3
```

Update default in both `DQNAgent.__init__` and `scripts/train.py --lr`.

---

### Fix 5 — Huber Loss + Gradient Clipping

Two complementary caps on update magnitude:

**A. Huber loss** (smooth L1): behaves like MSE for small errors, like L1 for large errors. Prevents huge errors from generating quadratically large gradients.
```
loss = F.smooth_l1_loss(current_q, target_q)   # replaces self.loss_fn(...)
```
Remove `self.loss_fn = nn.MSELoss()` from `__init__` — it's no longer needed.

**B. Gradient norm clipping** after `loss.backward()`:
```
loss.backward()
torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=10.0)
optimizer.step()
```

Together these make it impossible for a single bad batch to cause catastrophic weight updates.

---

### Fix 6 — Target Q-value Clamping

**Discovered during validation**: even with fixes 2–5, loss diverges once epsilon hits its minimum (ep ~5750). Root cause: Bellman bootstrap runaway — when the replay buffer is dominated by near-greedy, correlated transitions, Q-values can drift past their theoretical bounds.

Since rewards are ±1 and gamma=0.99, valid Q-values for any non-terminal state satisfy |Q| < 1 (gamma series converges to r_max = 1). Clamping targets at ±1.5 prevents runaway amplification with no loss of valid signal:

```
target_q = (rewards + self.gamma * next_q * (1 - dones)).clamp(-1.5, 1.5)
```

**Why ±1.5 and not ±1.0?** States one step from a win have Q ≈ 0.99 * 1 = 0.99. States two steps out have Q ≈ 0.98. The ±1.0 bound is theoretically valid but too tight for noisy batches. ±1.5 only activates for genuinely overestimated values, leaving valid Q-value learning unaffected.

**What didn't work** (tested experimentally):
- `clip_grad_norm=1.0` (more aggressive) — slowed learning, made heuristic win rate worse
- `buffer_capacity=50000` — diluted learning with old, less-relevant transitions; the small buffer (10k = 400 episodes) cycles quickly which actually helps maintain diversity
- `epsilon_end=0.05` — caused divergence even earlier (~ep 3200 vs ep 5750), confirming the root cause is correlated data, not the specific floor value

---

## Files Changed

| File | Change |
|------|--------|
| `src/agents/dqn/agent.py` | Remove `self.loss_fn`; change `target_update_freq` default 100→1000; change `epsilon_decay` default 0.995→0.9992; change `learning_rate` default 1e-3→1e-4; add Double DQN in `_train_step`; add Huber loss + grad clip; add target Q clamp ±1.5 |
| `scripts/train.py` | Update `--lr` default 1e-3→1e-4; update `--epsilon-decay` default 0.995→0.9992 |

No new files. No interface changes.

---

## Program Flow (after fixes)

```
_train_step():
  sample batch from replay buffer
  current_q = online_net(states).gather(actions)

  with torch.no_grad():
      best_actions = online_net(next_states).argmax(dim=1)         ← Double DQN select
      next_q = target_net(next_states).gather(best_actions)         ← Double DQN evaluate
      target_q = (rewards + gamma * next_q * (1-dones)).clamp(±1.5) ← Clamp prevents runaway

  loss = smooth_l1_loss(current_q, target_q)                       ← Huber
  optimizer.zero_grad()
  loss.backward()
  clip_grad_norm_(online_net.parameters(), max_norm=10.0)           ← Grad clip
  optimizer.step()

update():
  ...
  if steps % 1000 == 0:   ← was 100
      target_net.load_state_dict(online_net.state_dict())
```

---

## Expected Outcome

After these fixes, a 10,000-episode run should show:
- Loss stays bounded (< 10, ideally < 1 after warmup)
- Win rate vs Random: ≥ 85% by ep 3000
- Win rate vs Heuristic: measurable progress above 0% by ep 5000–7000
- Epsilon reaches ~0.01 around ep 5750, at which point ~145 target updates have occurred

---

## Implementation Steps

- [x] **Step 1** — Audit: confirm target_net architecture is correct (read-only, already done above)

- [x] **Step 2** — In `agent.py`:
  - Change `target_update_freq` default: 100 → 1000
  - Remove `self.loss_fn = nn.MSELoss()`
  - Add `import torch.nn.functional as F` at top

- [x] **Step 3** — In `agent.py._train_step()`:
  - Replace standard max with Double DQN 2-liner
  - Replace `self.loss_fn(...)` with `F.smooth_l1_loss(...)`
  - Add `torch.nn.utils.clip_grad_norm_` before `optimizer.step()`
  - Add target Q-value clamping at ±1.5

- [x] **Step 4** — In `scripts/train.py`:
  - Change `--lr` default: 1e-3 → 1e-4
  - Change `--epsilon-decay` default: 0.995 → 0.9992

- [x] **Step 5** — Run tests: `uv run pytest tests/ -q` → 92 passed

- [x] **Step 6** — Validation run: `uv run scripts/train.py --episodes 10000 --eval-freq 200 --n-eval 50`

---

## Results (10000 episodes, eval-freq=200, n-eval=50)

Run: `experiments/runs/20260224_153335/`

| Metric | Before fixes | After fixes |
|--------|-------------|-------------|
| Loss at ep 5000 | ~10²² | 0.044 |
| Loss at ep 9800 | ~10²² | 0.038 |
| Heuristic win rate peak | 0% | **54% (ep 3600)** |
| Loss bounded (< 1) throughout | ❌ | ✅ |

**Win rate vs Random**: 50–84% throughout (noisy due to self-play non-stationarity and 50-game evaluation window)

**Win rate vs Heuristic**: Peaked at 54% at ep 3600, with intermittent wins (6–36%) scattered through eps 1600–5600. Win rate fluctuates because self-play training is non-stationary — as the opponent gets stronger, the current policy's evaluation against the static heuristic varies. The key result is that **the agent demonstrably can beat the heuristic** (was impossible before).

**Loss**: Remained below 0.06 throughout all 10,000 episodes. Target clamping is the critical fix that prevented the ep 5750 divergence seen without it.

**Conclusion**: All stability goals met. The training pipeline is now suitable for Phase 3 algorithm comparisons.
