# GPU Utilization Upgrade — Plan (Items 1–3, 5–6)

## Objective

Increase GPU utilization from ~4% via five coordinated changes:

1. **Pre-allocate replay buffer as numpy arrays**: eliminate per-sample Python overhead in `sample()`.
2. **Pin replay buffer memory**: enable async DMA CPU→GPU, overlapping transfer with kernel execution.
3. **Larger batch size** (32 → 128): amortize kernel-launch overhead per gradient step.
4. **`train_freq`**: train every N environment steps — same data consumed, far fewer GPU launches.
5. **`gradient_steps`**: split one sampled batch into G sub-batches, doing G gradient updates per
   training call — keeps total data-per-update fixed while sustaining more GPU work per round-trip.

Items 1–2 are buffer-layer changes (self-contained). Items 3–5 are agent-layer changes (tightly
coupled). Do buffer first — it produces cleaner tensors that the pin-memory path depends on.

---

## Affected Files

| File | Change |
|------|--------|
| `src/agents/dqn/replay_buffer.py` | Pre-allocated numpy arrays; `sample()` returns pinnable tensors |
| `src/agents/dqn/agent.py` | Pin memory + `non_blocking` transfer; new `train_freq`, `gradient_steps` params; revised `update()` and `_train_step()` |
| `scripts/train.py` | Expose new CLI args |
| `tests/test_dqn_agent.py` | Fix assertions broken by new defaults + behaviour |

---

## Design

### 1. ReplayBuffer — numpy pre-allocation

**Current problem**: `self.buffer` is a Python list of `(state, action, reward, next_state, done)`
tuples. `sample()` does Python list indexing over `batch_size` items, then `zip(*batch)` to
unpack — creating `5 × batch_size` temporary Python objects per call.

**New representation**: five contiguous numpy arrays, pre-allocated at init:

```
_states:      np.float32  (capacity, 6, 7)
_actions:     np.int64    (capacity,)
_rewards:     np.float32  (capacity,)
_next_states: np.float32  (capacity, 6, 7)
_dones:       np.float32  (capacity,)
_pos:         int          write head, wraps at capacity
_size:        int          current fill level (≤ capacity)
```

**`push()`**: write each field at `_pos` with direct numpy assignment, then advance `_pos`
circularly and increment `_size` (capped at capacity).

```
push(state, action, reward, next_state, done):
    _states[_pos]      = state
    _actions[_pos]     = action
    _rewards[_pos]     = reward
    _next_states[_pos] = next_state
    _dones[_pos]       = done
    _pos  = (_pos + 1) % capacity
    _size = min(_size + 1, capacity)
```

**`sample()`**: one `np.random.choice` call, then numpy fancy indexing (a single vectorized
slice per field) → wrap with `torch.from_numpy()`:

```
sample(batch_size):
    indices = np.random.choice(_size, batch_size, replace=False)
    return (
        torch.from_numpy(_states[indices]),
        torch.from_numpy(_actions[indices]),
        torch.from_numpy(_rewards[indices]),
        torch.from_numpy(_next_states[indices]),
        torch.from_numpy(_dones[indices]),
    )
```

`torch.from_numpy()` shares the underlying memory with the numpy array (zero-copy for the
wrap itself). Fancy indexing (`arr[indices]`) does produce a copy — that copy is the actual
sampled batch, which is what we want. The key improvement is one vectorized C-level copy
instead of `batch_size` Python-level tuple accesses.

**`__len__`**: return `self._size`.

**Public interface unchanged**: `push()`, `sample()`, `__len__`, `capacity` attribute all
stay the same. `DQNAgent` calls them identically.

> **Note on dtype**: `_states` and `_next_states` are stored as `float32` directly (matching
> what the network expects), so no dtype conversion is needed during sampling. `_actions` is
> `int64` (matching `torch.long`). This eliminates the `dtype=` cast in the current
> `torch.tensor(...)` calls.

---

### 2. Pin memory + non-blocking transfer

**Current**: `states.to(self.device)` — synchronous, CPU blocks until GPU receives tensor.

**New**: pin the sampled tensors in CPU memory, then transfer with `non_blocking=True`:

```
_train_step():
    states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

    if _pin_memory:
        states      = states.pin_memory()
        actions     = actions.pin_memory()
        rewards     = rewards.pin_memory()
        next_states = next_states.pin_memory()
        dones       = dones.pin_memory()

    states      = states.to(device, non_blocking=_pin_memory)
    actions     = actions.to(device, non_blocking=_pin_memory)
    ...
```

`_pin_memory` is set once at init: `self._pin_memory = (self.device == "cuda")`.

**Why this ordering matters**:
- `pin_memory()` copies the tensor into page-locked RAM. This is a CPU-side operation.
- `non_blocking=True` on `.to(device)` then initiates an async DMA transfer — the CPU
  returns immediately while the GPU pulls data over PCIe.
- Without pinned memory, `non_blocking=True` has no effect (PyTorch falls back to sync).

**Placement in agent, not buffer**: the buffer has no knowledge of the target device. The
agent knows the device and is the right place to decide whether to pin. This keeps
`ReplayBuffer` device-agnostic.

---

### 3–5. DQNAgent — batch size, train_freq, gradient_steps

#### New parameters

```
batch_size:      int = 128   # was 32
train_freq:      int = 4     # train every 4 steps (was every step)
gradient_steps:  int = 2     # gradient passes per training call
```

Assert `batch_size % gradient_steps == 0` at init (fail fast on bad config).

#### Revised `update()` flow

```
update(state, action, reward, next_state, done):
    replay_buffer.push(...)
    steps += 1                                          # increment first
    if len(buffer) >= batch_size AND steps % train_freq == 0:
        loss = _train_step()
        metrics['loss'] = loss
    if steps % target_update_freq == 0:
        _update_target_network()
    return metrics
```

Moving `steps += 1` before the training guard ensures the modulo is meaningful from the
very first call, giving the clean sequence: train at steps 4, 8, 12, … Target-update logic
is unchanged.

#### Revised `_train_step()` — sub-batch gradient splitting

```
_train_step() -> float:
    states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)
    [pin + non_blocking transfer to device]

    chunk = batch_size // gradient_steps
    total_loss = 0.0

    for i in range(gradient_steps):
        s  = states[i*chunk : (i+1)*chunk]
        a  = actions[i*chunk : (i+1)*chunk]
        r  = rewards[i*chunk : (i+1)*chunk]
        ns = next_states[i*chunk : (i+1)*chunk]
        d  = dones[i*chunk : (i+1)*chunk]

        compute Double-DQN loss on chunk
        optimizer.zero_grad()
        loss.backward()
        clip gradients
        optimizer.step()

        total_loss += loss.item()

    return total_loss / gradient_steps
```

Full batch is transferred to GPU once. Sub-batching happens via GPU-side tensor slicing —
no extra CPU→GPU copies. Total data consumed per call is unchanged.

#### `train.py` CLI args

```
--batch-size       int   default=128
--train-freq       int   default=4
--gradient-steps   int   default=2
```

#### Effect on `SelfPlayTrainer`

No changes needed. The trainer calls `agent.update()` per step; the agent gates training
internally. Empty `metrics` dicts (non-training steps) are already handled in `_run_episode()`.

#### Effect on tests

| Test | Problem | Fix |
|------|---------|-----|
| `test_initialization_default` | asserts `batch_size == 32` | Update assertion to 128 |
| `test_target_network_updates_periodically` | `batch_size=1` fails the `% gradient_steps` assert; relies on every-step training | Pass `train_freq=1, gradient_steps=1` explicitly |
| `test_learning_with_terminal_states` | 11th step doesn't align with `train_freq=4` gate | Pass `train_freq=1, gradient_steps=1` explicitly |

`test_update_returns_loss_after_batch_size` and `test_target_network_updates_periodically` still
pass with `train_freq=4` because their step counts happen to align (32nd and 5th steps respectively).
`test_learning_with_terminal_states` does not align — requires explicit override.

---

## Implementation Steps

- [x] **Step 1 — Pre-allocate ReplayBuffer**
  - Replace `self.buffer = []` with five numpy arrays of shape `(capacity, ...)` and matching dtypes
  - Replace `push()` body with direct numpy field assignment + circular advance
  - Replace `sample()` body with `np.random.choice` + fancy indexing + `torch.from_numpy()`
  - Replace `__len__` body with `return self._size`
  - Remove `self.position` attribute; renamed to `self._pos` and `self._size`
  - Updated `test_position_wraps_correctly` to reference `buffer._pos`

- [x] **Step 2 — Add pin memory in `DQNAgent._train_step()`**
  - Add `self._pin_memory = (self.device == "cuda")` in `__init__`
  - In `_train_step()`, after sampling: conditionally call `.pin_memory()` on each tensor
  - Change all `.to(self.device)` calls to `.to(self.device, non_blocking=self._pin_memory)`

- [x] **Step 3 — Add params to `DQNAgent`**
  - Add `train_freq: int = 4` and `gradient_steps: int = 2` to `__init__` signature
  - Change `batch_size` default from 32 to 128
  - Store as `self.train_freq`, `self.gradient_steps`
  - Assert `batch_size % gradient_steps == 0`

- [x] **Step 4 — Revise `update()` training gate**
  - Move `self.steps += 1` to before the training condition
  - Change condition to `len(buffer) >= batch_size and self.steps % self.train_freq == 0`
  - Target-update check is unchanged

- [x] **Step 5 — Revise `_train_step()` sub-batch loop**
  - Compute `chunk = self.batch_size // self.gradient_steps`
  - Wrapped existing Bellman + SGD logic in `for i in range(self.gradient_steps)`, slicing
    tensors by `[i*chunk : (i+1)*chunk]`
  - Returns `total_loss / self.gradient_steps`

- [x] **Step 6 — Update `train.py`**
  - Add `--batch-size`, `--train-freq`, `--gradient-steps` to `parse_args()`
  - Pass them into `DQNAgent(...)` constructor call

- [x] **Step 7 — Fix tests**
  - Updated default `batch_size` assertion in `test_initialization_default` (32 → 128)
  - Added `train_freq=1, gradient_steps=1` to `test_target_network_updates_periodically`
    and `test_learning_with_terminal_states`
  - 89/89 tests passing
