# Fiergewinnt AI - Development Plan

## Development Workflow

### Phase 1: Foundation (Complete)
1. [x] Implement Connect Four environment
2. [x] Create random and simple heuristic baseline agents
3. [x] Build console UI for manual testing

### Phase 2: Initial RL
1. [x] Implement DQN with feedforward network (see [dqn_implementation.md](phase2/dqn_implementation.md))
2. [x] Set up training infrastructure (self-play) (see [training_infrastructure.md](phase2/training_infrastructure.md))
3. [x] Establish evaluation metrics (see [evaluation_metrics.md](phase2/evaluation_metrics.md))
4. [x] Fix DQN training instability — Double DQN, grad clipping, Huber loss, LR, target Q clamp (see [dqn_stability.md](phase2/dqn_stability.md))
5. [x] GPU utilization upgrade — batch_size=128, train_freq=8, gradient_steps, numpy buffer pre-allocation, pin memory; 36-run grid search on lr × target_update_freq × eps_decay_pct × episodes (see [gpu_utilization.md](phase2/gpu_utilization.md))

### Phase 3: Algorithm Expansion
1. [ ] Add PPO implementation
2. [ ] Implement evolutionary approaches
3. [ ] Compare learning curves and final performance

### Phase 4: Architecture Experiments
1. [ ] Implement CNN and transformer variants
2. [ ] Test architecture impact on sample efficiency
3. [ ] Document findings

### Phase 5: Polish
1. [ ] Graphical UI
2. [ ] Tournament system
3. [ ] Comprehensive documentation of results

---

## Experiment Tracking

Each training run should log:
- **Configuration**: Algorithm, architecture, hyperparameters
- **Metrics**: Win rate, loss values, training time
- **Checkpoints**: Model snapshots at key milestones
- **Observations**: Qualitative notes on behavior

Store in `experiments/` with timestamp-based organization.

---

## Extension Points

The structure supports future additions:
- New algorithms: Add to `src/agents/`
- New architectures: Add to `src/networks/`
- Different games: Replicate `src/envs/` pattern
- Advanced training: Extend `src/training/`

Keep changes minimal, focused, and documented.
