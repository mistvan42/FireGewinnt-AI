# Phase 4 — Architecture Experiments

## Objective

Test how neural network architecture affects DQN sample efficiency and final performance on Connect Four.
Two new architectures are added alongside the feedforward baseline:

- **CNN** (`src/networks/convolutional.py`) — exploit spatial board structure with convolutions
- **Transformer** (`src/networks/transformer.py`) — attention over board positions

Both plug into the existing `DQNAgent` without changing the agent, trainer, or environment.

---

## Why Architecture Matters Here

The Phase 2/grid-search findings showed that **self-play instability** is the dominant failure mode.
Its root cause is the feedforward MLP's lack of inductive bias: the 42-cell flat vector treats every
cell equally and cannot generalise spatial patterns (3-in-a-row threats, diagonals, blocking) to
nearby board positions. A better architecture should:

1. Learn spatial patterns faster (fewer episodes to converge)
2. Generalise across board positions (less overfitting to specific configurations)
3. Maintain a stronger policy baseline, reducing cycling instability

---

## Architecture

### Existing Interface (`src/networks/q_network.py`)

```
QNetwork (nn.Module, ABC)
  forward(state: Tensor) -> q_values: Tensor
    # state:    single (6, 7) or batched (B, 6, 7)
    # q_values: single (7,)   or batched (B, 7)
  get_input_shape() -> (6, 7)
  get_output_size()  -> 7
```

All new networks must honour this contract exactly. The DQN agent calls `q_network(state)` with no
knowledge of the internal architecture.

---

### 1. CNN (`src/networks/convolutional.py`)

**Rationale**: Connect Four patterns are spatially local and repeat across board positions —
exactly the inductive bias that convolutions provide. A 3×3 kernel spans 3-in-a-row threats;
multiple layers compose them into complex threats.

**Input encoding** (inside `forward`, invisible to caller):
```
obs (B, 6, 7), values in {0.0, 1.0, 2.0}
  → own_channel  = (obs == 1).float()   # (B, 6, 7)
  → opp_channel  = (obs == 2).float()   # (B, 6, 7)
  → x = stack([own, opp], dim=1)        # (B, 2, 6, 7)
```

**Architecture**:
```
Conv2d(2,  32, kernel=3, padding=1)  → ReLU   # (B, 32, 6, 7)  local patterns
Conv2d(32, 64, kernel=3, padding=1)  → ReLU   # (B, 64, 6, 7)  composed patterns
Conv2d(64, 64, kernel=3, padding=1)  → ReLU   # (B, 64, 6, 7)  deeper features
Flatten                                         # (B, 2688)
Linear(2688, 128)                    → ReLU   # (B, 128)
Linear(128, 7)                                 # (B, 7)  Q-values
```

~140k parameters. No pooling — the 6×7 board is too small to lose spatial resolution.

**Constructor signature**:
```python
ConvolutionalQNetwork(
    channels: tuple[int, ...] = (32, 64, 64),
    head_hidden: int = 128,
)
```
Defaults produce the architecture above. `channels` drives the Conv2d sequence; all kernels 3×3 pad=1.

---

### 2. Transformer (`src/networks/transformer.py`)

**Rationale**: Self-attention can model non-local dependencies — e.g. "dropping in column 3 is
dangerous because of a diagonal starting at row 4, col 0". The 6×7 board has only 42 cells, making
the attention matrix small and cheap.

**Input encoding** (inside `forward`):
```
obs (B, 6, 7), values in {0.0, 1.0, 2.0}
  → flatten → (B, 42)   integer-valued cell IDs
  → Embedding(3, d_model)          # (B, 42, d_model)  embed cell content {0,1,2}
  → + LearnedPosEmbedding(42, d_model)   # add 42-position embedding
```

**Architecture**:
```
Embedding(3, d_model=64)  +  LearnedPosEmbedding(42, d_model=64)
  → (B, 42, 64)

TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128, dropout=0.0)  × 2 layers
  → (B, 42, 64)

Global average pool over token dim
  → (B, 64)

Linear(64, 7)
  → (B, 7)  Q-values
```

~80k parameters. `batch_first=True` throughout. No dropout (off-policy RL doesn't benefit from it;
it would add variance to Q-value estimates).

**Constructor signature**:
```python
TransformerQNetwork(
    d_model: int = 64,
    nhead: int = 4,
    num_layers: int = 2,
    dim_feedforward: int = 128,
)
```

---

### Input/Output Shape Contract (both new networks)

Both must replicate the single-state handling from `FeedforwardQNetwork`:

```python
def forward(self, state):
    if state.dim() == 2:          # single (6, 7)
        state = state.unsqueeze(0)
        q = self._compute(state)  # (1, 7)
        return q.squeeze(0)       # (7,)
    return self._compute(state)   # (B, 7)
```

where `_compute` does the encoding + architecture forward pass.

---

## File Changes

| File | Change |
|------|--------|
| `src/networks/convolutional.py` | New: `ConvolutionalQNetwork` |
| `src/networks/transformer.py` | New: `TransformerQNetwork` |
| `src/networks/__init__.py` | Export both new classes |
| `scripts/train.py` | Add `--network {feedforward,cnn,transformer}` arg |
| `tests/test_networks.py` | Add test classes for both new architectures |
| `docs/STRUCTURE.md` | Mark new files as implemented (remove `*` parentheses) |

Changes to `DQNAgent`: added `arch` parameter (stored in checkpoint). No changes to `SelfPlayTrainer`, `ReplayBuffer`, `ConnectFourEnv`.

**Discovered work**: cuDNN runtime libs absent on WSL2 (SIGABRT on Conv2d + CUDA). Fix in `train.py`: `_ensure_cudnn()` probes `libcudnn_cnn_infer.so.8` via ctypes at startup; disables cuDNN if missing while keeping CUDA active for matmul ops. `play.py` updated to reconstruct the correct network class from checkpoint `arch` key.

---

## train.py `--network` Extension

```python
NETWORKS = {
    "feedforward": lambda: FeedforwardQNetwork(),
    "cnn":         lambda: ConvolutionalQNetwork(),
    "transformer": lambda: TransformerQNetwork(),
}

parser.add_argument("--network", choices=NETWORKS.keys(), default="feedforward")
...
network = NETWORKS[args.network]()
```

The checkpoint `torch.save` dict should gain an `"arch"` key (`args.network`) so `play.py` can
reconstruct the correct network class when loading:

```python
torch.save({
    "arch": arch_name,          # "feedforward" | "cnn" | "transformer"
    "q_network_state_dict": ...,
    ...
}, path)
```

`play.py` already wraps `DQNAgent`; it would pass `arch` to a factory to build the right network.

---

## Comparison Methodology

Run each architecture with the best Phase 2 hyperparameters (baseline):
```
episodes=10000, lr=1e-4, target_update_freq=4000, eps_decay_pct=75%
batch_size=128, train_freq=8
```

Three independent seeds per architecture (3 runs × 3 archs = 9 runs total).
Metric: peak and final win rate vs heuristic opponent (same eval as Phase 2).

Document in a `results` section of this file after runs complete.

---

## Implementation Steps

### Step 1: CNN Network
- [x] Create `src/networks/convolutional.py` with `ConvolutionalQNetwork`
- [x] Export in `src/networks/__init__.py`
- [x] Add `TestConvolutionalQNetwork` to `tests/test_networks.py` (same shape-contract tests as feedforward)
- [x] Run `uv run pytest tests/test_networks.py`

### Step 2: Transformer Network
- [x] Create `src/networks/transformer.py` with `TransformerQNetwork`
- [x] Export in `src/networks/__init__.py`
- [x] Add `TestTransformerQNetwork` to `tests/test_networks.py`
- [x] Run `uv run pytest tests/test_networks.py`

### Step 3: train.py `--network` flag
- [x] Add `--network` argument and factory dict
- [x] Add `"arch"` key to checkpoint save dict in `DQNAgent.save()`
- [x] Update `play.py` to reconstruct correct network from checkpoint `arch` key
- [x] Add `_ensure_cudnn()` to handle WSL2 cuDNN runtime absence
- [x] Smoke test: `uv run python scripts/train.py --network cnn --episodes 100`
- [x] Smoke test: `uv run python scripts/train.py --network transformer --episodes 100`

### Step 4: Comparison Runs
- [ ] Run 3 seeds × 3 architectures (can reuse best feedforward checkpoint from Phase 2)
- [ ] Collect peak and final win rate vs heuristic from training logs
- [ ] Fill in results table in this doc

### Step 5: Documentation
- [x] Update `docs/STRUCTURE.md` (mark CNN and transformer as implemented)
- [ ] Record observations and conclusions in this doc
- [ ] Update `PLAN.md` to mark Phase 4 tasks complete
