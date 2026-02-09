"""Tests for replay buffer."""

import numpy as np
import torch
import pytest
from src.agents.dqn import ReplayBuffer


class TestReplayBuffer:
    """Test experience replay buffer."""

    def test_initialization(self):
        """Buffer initializes with correct capacity."""
        buffer = ReplayBuffer(capacity=100)
        assert len(buffer) == 0
        assert buffer.capacity == 100

    def test_push_single_transition(self):
        """Can add single transition to buffer."""
        buffer = ReplayBuffer(capacity=100)

        state = np.zeros((6, 7), dtype=np.int8)
        action = 3
        reward = 1.0
        next_state = np.ones((6, 7), dtype=np.int8)
        done = True

        buffer.push(state, action, reward, next_state, done)

        assert len(buffer) == 1

    def test_push_multiple_transitions(self):
        """Can add multiple transitions to buffer."""
        buffer = ReplayBuffer(capacity=100)

        for i in range(10):
            state = np.full((6, 7), i, dtype=np.int8)
            buffer.push(state, i % 7, float(i), state, False)

        assert len(buffer) == 10

    def test_circular_buffer_behavior(self):
        """Buffer overwrites oldest transitions when full."""
        capacity = 5
        buffer = ReplayBuffer(capacity=capacity)

        # Fill buffer
        for i in range(capacity):
            state = np.full((6, 7), i, dtype=np.int8)
            buffer.push(state, i, float(i), state, False)

        assert len(buffer) == capacity

        # Add one more (should overwrite first)
        new_state = np.full((6, 7), 99, dtype=np.int8)
        buffer.push(new_state, 0, 99.0, new_state, True)

        assert len(buffer) == capacity

        # Sample all transitions and check first is overwritten
        states, _, rewards, _, _ = buffer.sample(capacity)
        rewards_list = rewards.tolist()

        # Original first element (0.0) should be gone
        assert 0.0 not in rewards_list
        assert 99.0 in rewards_list

    def test_sample_returns_correct_shapes(self):
        """Sample returns tensors with correct shapes."""
        buffer = ReplayBuffer(capacity=100)

        for i in range(50):
            state = np.random.randint(0, 3, (6, 7), dtype=np.int8)
            buffer.push(state, i % 7, float(i), state, i % 2 == 0)

        batch_size = 32
        states, actions, rewards, next_states, dones = buffer.sample(batch_size)

        assert states.shape == (batch_size, 6, 7)
        assert actions.shape == (batch_size,)
        assert rewards.shape == (batch_size,)
        assert next_states.shape == (batch_size, 6, 7)
        assert dones.shape == (batch_size,)

    def test_sample_returns_correct_types(self):
        """Sample returns tensors with correct dtypes."""
        buffer = ReplayBuffer(capacity=100)

        state = np.zeros((6, 7), dtype=np.int8)
        buffer.push(state, 0, 1.0, state, False)

        states, actions, rewards, next_states, dones = buffer.sample(1)

        assert states.dtype == torch.float32
        assert actions.dtype == torch.long
        assert rewards.dtype == torch.float32
        assert next_states.dtype == torch.float32
        assert dones.dtype == torch.float32

    def test_sample_random_distribution(self):
        """Samples are randomly distributed."""
        buffer = ReplayBuffer(capacity=100)

        # Add transitions with unique rewards
        for i in range(50):
            state = np.zeros((6, 7), dtype=np.int8)
            buffer.push(state, 0, float(i), state, False)

        # Sample multiple times
        sampled_rewards = []
        for _ in range(10):
            _, _, rewards, _, _ = buffer.sample(5)
            sampled_rewards.extend(rewards.tolist())

        # Should have variety (not always same 5 rewards)
        unique_rewards = len(set(sampled_rewards))
        assert unique_rewards > 5

    def test_sample_without_replacement(self):
        """Single sample batch has no duplicate transitions."""
        buffer = ReplayBuffer(capacity=100)

        for i in range(50):
            state = np.full((6, 7), i, dtype=np.int8)
            buffer.push(state, 0, float(i), state, False)

        batch_size = 20
        _, _, rewards, _, _ = buffer.sample(batch_size)

        # All rewards in batch should be unique
        rewards_list = rewards.tolist()
        assert len(rewards_list) == len(set(rewards_list))

    def test_sample_preserves_transition_integrity(self):
        """Sampled transitions maintain (state, action, reward, next_state, done) relationships."""
        buffer = ReplayBuffer(capacity=100)

        # Create distinctive transitions
        for i in range(10):
            state = np.full((6, 7), i, dtype=np.int8)
            action = i % 7
            reward = float(i * 10)
            next_state = np.full((6, 7), i + 100, dtype=np.int8)
            done = (i % 2 == 0)

            buffer.push(state, action, reward, next_state, done)

        states, actions, rewards, next_states, dones = buffer.sample(5)

        # Check each sampled transition is consistent
        for i in range(5):
            state_val = int(states[i, 0, 0].item())
            action_val = int(actions[i].item())
            reward_val = float(rewards[i].item())
            next_state_val = int(next_states[i, 0, 0].item())
            done_val = bool(dones[i].item())

            # Verify relationships
            assert action_val == state_val % 7
            assert reward_val == state_val * 10
            assert next_state_val == state_val + 100
            assert done_val == (state_val % 2 == 0)

    def test_buffer_capacity_limit(self):
        """Buffer never exceeds capacity."""
        capacity = 10
        buffer = ReplayBuffer(capacity=capacity)

        for i in range(capacity * 3):
            state = np.zeros((6, 7), dtype=np.int8)
            buffer.push(state, 0, 0.0, state, False)

        assert len(buffer) == capacity

    def test_sample_batch_size_equals_buffer_size(self):
        """Can sample entire buffer."""
        buffer = ReplayBuffer(capacity=100)

        for i in range(20):
            state = np.zeros((6, 7), dtype=np.int8)
            buffer.push(state, i % 7, float(i), state, False)

        states, actions, rewards, next_states, dones = buffer.sample(20)

        assert len(states) == 20
        assert len(set(rewards.tolist())) == 20

    def test_done_flags_preserved(self):
        """Done flags are correctly stored and sampled."""
        buffer = ReplayBuffer(capacity=100)

        # Add mix of done and not done
        for i in range(10):
            state = np.zeros((6, 7), dtype=np.int8)
            done = (i % 3 == 0)
            buffer.push(state, 0, float(i), state, done)

        _, _, _, _, dones = buffer.sample(10)

        # Should have both True and False
        dones_list = dones.tolist()
        assert 1.0 in dones_list  # True
        assert 0.0 in dones_list  # False

    def test_position_wraps_correctly(self):
        """Position counter wraps around correctly."""
        capacity = 3
        buffer = ReplayBuffer(capacity=capacity)

        # Fill and overflow buffer
        for i in range(10):
            state = np.full((6, 7), i, dtype=np.int8)
            buffer.push(state, 0, float(i), state, False)

        # Position should be wrapped
        assert buffer.position == 10 % capacity
        assert len(buffer) == capacity
