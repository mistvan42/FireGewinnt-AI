# TODOs

## GPU Utilization — Currently ~4% (GTX 1050 Ti, 4GB)

Training runs at ~4% GPU utilization. Root causes and improvements:

- [x] **Increase batch size (32 → 128)**: Implemented. Default is now 128.

- [x] **Train every N steps with larger batches** (`train_freq=8`): Implemented. Agent gates training
  internally every 8 steps. Benchmarked f=8/4/2 × g=4/2/1; f=8, g=1 gives the best throughput
  (4.23× over baseline) — the feedforward net is too small for gradient_steps > 1 to amortize.

- [x] **Train more than once per update** (`gradient_steps`): Implemented as sub-batch loop in
  `_train_step()`. Default set to 1 (see note above — overhead dominates for this network size).

- [ ] **Vectorized environment** (run multiple self-play games in parallel): The game simulation is
  purely CPU-bound sequential Python; GPU idles between training steps. Batching N games would
  generate N× more transitions between training calls, increasing GPU duty cycle.

- [x] **Pre-allocate replay buffer as contiguous numpy arrays**: Implemented. Five pre-allocated
  numpy arrays (states, actions, rewards, next_states, dones) with circular write head. `sample()`
  uses `np.random.choice` + fancy indexing + `torch.from_numpy()` — single vectorized C-level copy.

- [x] **Pin replay buffer memory**: Implemented. `_pin_memory = (device == "cuda")` flag in agent;
  sampled tensors are pinned then transferred with `non_blocking=True` for async DMA.

---

## GPU / Training Performance

- [x] **GPU setup resolved**: Switched to Python 3.11 + torch 2.0.1+cu117 to match the
  installed NVIDIA driver (Windows 516.94, CUDA 11.7). GTX 1050 Ti (4GB) is now active.
  - cu118+ requires driver ≥ 522.06 (Windows); driver update would allow Python 3.12 + newer torch
  - If driver is updated to ≥ 527.41, revert: `requires-python = ">=3.12"`, remove cu117 index,
    pin `torch>=2.9.1` again
