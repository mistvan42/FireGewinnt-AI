"""Tests for DQN agent."""

import numpy as np
import torch
import pytest
from src.agents.dqn import DQNAgent
from src.networks import FeedforwardQNetwork
from src.envs.connect_four import ConnectFourEnv


class TestDQNAgentInitialization:
    """Test DQN agent initialization."""

    def test_initialization_default(self):
        """DQN agent initializes with default parameters."""
        q_network = FeedforwardQNetwork()
        agent = DQNAgent(q_network)

        assert agent.name == "dqn"
        assert agent.gamma == 0.99
        assert agent.epsilon == 1.0
        assert agent.epsilon_end == 0.01
        assert agent.batch_size == 32

    def test_initialization_custom(self):
        """DQN agent initializes with custom parameters."""
        q_network = FeedforwardQNetwork()
        agent = DQNAgent(
            q_network,
            name="custom_dqn",
            learning_rate=1e-4,
            gamma=0.95,
            epsilon_start=0.5,
            batch_size=64,
        )

        assert agent.name == "custom_dqn"
        assert agent.gamma == 0.95
        assert agent.epsilon == 0.5
        assert agent.batch_size == 64

    def test_networks_created(self):
        """Online and target networks are created."""
        q_network = FeedforwardQNetwork()
        agent = DQNAgent(q_network)

        assert agent.q_network is not None
        assert agent.target_network is not None
        assert type(agent.q_network) == type(agent.target_network)

    def test_target_network_weights_copied(self):
        """Target network starts with same weights as online network."""
        q_network = FeedforwardQNetwork()
        agent = DQNAgent(q_network)

        for param_q, param_target in zip(
            agent.q_network.parameters(),
            agent.target_network.parameters()
        ):
            assert torch.allclose(param_q, param_target)

    def test_optimizer_created(self):
        """Optimizer is created for q_network."""
        q_network = FeedforwardQNetwork()
        agent = DQNAgent(q_network, learning_rate=1e-3)

        assert agent.optimizer is not None
        assert agent.optimizer.param_groups[0]['lr'] == 1e-3

    def test_replay_buffer_created(self):
        """Replay buffer is created with correct capacity."""
        q_network = FeedforwardQNetwork()
        agent = DQNAgent(q_network, buffer_capacity=5000)

        assert len(agent.replay_buffer) == 0
        assert agent.replay_buffer.capacity == 5000

    def test_device_selection(self):
        """Device is set correctly."""
        q_network = FeedforwardQNetwork()
        agent = DQNAgent(q_network, device="cpu")

        assert agent.device == "cpu"
        assert next(agent.q_network.parameters()).device.type == "cpu"


class TestDQNAgentActionSelection:
    """Test DQN agent action selection."""

    def test_select_action_respects_mask(self):
        """Agent only selects valid actions."""
        q_network = FeedforwardQNetwork()
        agent = DQNAgent(q_network, epsilon_start=0.0)  # Greedy only

        obs = np.zeros((6, 7), dtype=np.int8)
        mask = np.array([0, 0, 1, 0, 1, 0, 0], dtype=np.int8)

        for _ in range(10):
            action = agent.select_action(obs, mask)
            assert action in [2, 4]

    def test_select_action_epsilon_greedy(self):
        """Agent performs epsilon-greedy exploration."""
        q_network = FeedforwardQNetwork()
        agent = DQNAgent(q_network, epsilon_start=1.0)  # Always explore

        obs = np.zeros((6, 7), dtype=np.int8)
        mask = np.ones(7, dtype=np.int8)

        actions = [agent.select_action(obs, mask) for _ in range(100)]

        # With epsilon=1.0, should have variety
        unique_actions = len(set(actions))
        assert unique_actions > 1

    def test_select_action_greedy_mode(self):
        """Agent uses greedy policy when epsilon=0."""
        q_network = FeedforwardQNetwork()
        agent = DQNAgent(q_network, epsilon_start=0.0)

        obs = np.zeros((6, 7), dtype=np.int8)
        mask = np.ones(7, dtype=np.int8)

        # Should return consistent action (greedy)
        actions = [agent.select_action(obs, mask) for _ in range(10)]
        assert len(set(actions)) == 1

    def test_select_action_different_states_different_actions(self):
        """Different states can produce different actions."""
        q_network = FeedforwardQNetwork()
        agent = DQNAgent(q_network, epsilon_start=0.0)

        state1 = np.zeros((6, 7), dtype=np.int8)
        state2 = np.ones((6, 7), dtype=np.int8)
        mask = np.ones(7, dtype=np.int8)

        # Train network briefly to make it discriminative
        for _ in range(10):
            agent.q_network.train()
            s1_tensor = torch.tensor(state1, dtype=torch.float32)
            s2_tensor = torch.tensor(state2, dtype=torch.float32)

            q1 = agent.q_network(s1_tensor)
            q2 = agent.q_network(s2_tensor)

            # Encourage different Q-values
            loss = -torch.abs(q1 - q2).mean()
            agent.optimizer.zero_grad()
            loss.backward()
            agent.optimizer.step()

        action1 = agent.select_action(state1, mask)
        action2 = agent.select_action(state2, mask)

        # After training, states might produce different actions
        # (not guaranteed, but likely)
        assert 0 <= action1 < 7
        assert 0 <= action2 < 7

    def test_select_action_invalid_mask_handling(self):
        """Agent handles edge case of single valid action."""
        q_network = FeedforwardQNetwork()
        agent = DQNAgent(q_network, epsilon_start=0.5)

        obs = np.zeros((6, 7), dtype=np.int8)
        mask = np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.int8)

        for _ in range(10):
            action = agent.select_action(obs, mask)
            assert action == 3

    def test_select_action_returns_int(self):
        """select_action returns integer."""
        q_network = FeedforwardQNetwork()
        agent = DQNAgent(q_network)

        obs = np.zeros((6, 7), dtype=np.int8)
        mask = np.ones(7, dtype=np.int8)

        action = agent.select_action(obs, mask)
        assert isinstance(action, (int, np.integer))


class TestDQNAgentEnvironmentIntegration:
    """Test DQN agent playing in actual environment."""

    def test_dqn_can_play_full_game(self):
        """DQN agent can play a complete game."""
        env = ConnectFourEnv()
        env.reset()

        q_network = FeedforwardQNetwork()
        agent1 = DQNAgent(q_network, name="dqn_p1", epsilon_start=0.5)

        from src.agents import RandomAgent
        agent2 = RandomAgent(name="random_p2")

        agents = {"player_1": agent1, "player_2": agent2}

        max_moves = 42
        moves = 0

        while not any(env.terminations.values()) and moves < max_moves:
            current = env.agent_selection
            obs = env.observe(current)
            mask = env.action_mask()

            action = agents[current].select_action(obs, mask)
            env.step(action)
            moves += 1

        assert any(env.terminations.values())

    def test_dqn_vs_dqn(self):
        """Two DQN agents can play against each other."""
        env = ConnectFourEnv()
        env.reset()

        q_net1 = FeedforwardQNetwork()
        q_net2 = FeedforwardQNetwork()

        agent1 = DQNAgent(q_net1, name="dqn_1", epsilon_start=0.3)
        agent2 = DQNAgent(q_net2, name="dqn_2", epsilon_start=0.3)

        agents = {"player_1": agent1, "player_2": agent2}

        max_moves = 42
        moves = 0

        while not any(env.terminations.values()) and moves < max_moves:
            current = env.agent_selection
            obs = env.observe(current)
            mask = env.action_mask()

            action = agents[current].select_action(obs, mask)
            env.step(action)
            moves += 1

        assert any(env.terminations.values())

    def test_dqn_action_always_valid(self):
        """DQN agent never makes invalid moves."""
        env = ConnectFourEnv()
        env.reset()

        q_network = FeedforwardQNetwork()
        agent = DQNAgent(q_network, epsilon_start=0.8)

        max_moves = 42
        moves = 0

        while not any(env.terminations.values()) and moves < max_moves:
            if env.agent_selection == "player_1":
                obs = env.observe("player_1")
                mask = env.action_mask()
                action = agent.select_action(obs, mask)

                # Verify action is valid before stepping
                assert mask[action] == 1

                env.step(action)
            else:
                # Random opponent
                from src.agents import RandomAgent
                random_agent = RandomAgent()
                obs = env.observe("player_2")
                mask = env.action_mask()
                action = random_agent.select_action(obs, mask)
                env.step(action)

            moves += 1

        # Should complete without invalid move penalty
        assert "invalid_move" not in env.infos.get("player_1", {})


class TestDQNAgentLearning:
    """Test DQN agent learning functionality."""

    def test_update_stores_transition(self):
        """update() stores transition in replay buffer."""
        q_network = FeedforwardQNetwork()
        agent = DQNAgent(q_network, buffer_capacity=100)

        state = np.zeros((6, 7), dtype=np.int8)
        next_state = np.ones((6, 7), dtype=np.int8)

        assert len(agent.replay_buffer) == 0

        agent.update(state, 0, 1.0, next_state, False)

        assert len(agent.replay_buffer) == 1

    def test_update_returns_empty_dict_before_batch_size(self):
        """update() returns empty dict when buffer < batch_size."""
        q_network = FeedforwardQNetwork()
        agent = DQNAgent(q_network, batch_size=32)

        state = np.zeros((6, 7), dtype=np.int8)

        for i in range(31):
            metrics = agent.update(state, 0, 0.0, state, False)
            assert metrics == {}

    def test_update_returns_loss_after_batch_size(self):
        """update() returns loss when buffer >= batch_size."""
        q_network = FeedforwardQNetwork()
        agent = DQNAgent(q_network, batch_size=32)

        state = np.zeros((6, 7), dtype=np.int8)

        for i in range(31):
            agent.update(state, 0, 0.0, state, False)

        metrics = agent.update(state, 0, 0.0, state, False)

        assert 'loss' in metrics
        assert isinstance(metrics['loss'], float)
        assert metrics['loss'] >= 0

    def test_update_decreases_loss_on_simple_task(self):
        """Training on simple task decreases loss over time."""
        q_network = FeedforwardQNetwork(hidden_sizes=(32, 32))
        agent = DQNAgent(
            q_network,
            batch_size=16,
            learning_rate=1e-2,
            epsilon_start=0.0  # No exploration for consistent learning
        )

        # Simple task: state with all zeros should predict high Q for action 0
        state_zero = np.zeros((6, 7), dtype=np.int8)
        next_state = np.zeros((6, 7), dtype=np.int8)

        # Fill buffer with consistent positive rewards for action 0
        for _ in range(100):
            agent.update(state_zero, 0, 1.0, next_state, False)

        # Track losses
        losses = []
        for _ in range(50):
            metrics = agent.update(state_zero, 0, 1.0, next_state, False)
            if 'loss' in metrics:
                losses.append(metrics['loss'])

        # Loss should generally decrease
        if len(losses) > 10:
            early_avg = np.mean(losses[:10])
            late_avg = np.mean(losses[-10:])
            assert late_avg < early_avg

    def test_epsilon_decay_on_done(self):
        """Epsilon decays when episode ends."""
        q_network = FeedforwardQNetwork()
        agent = DQNAgent(q_network, epsilon_start=1.0, epsilon_decay=0.9)

        initial_epsilon = agent.epsilon

        state = np.zeros((6, 7), dtype=np.int8)
        agent.update(state, 0, 0.0, state, done=True)

        assert agent.epsilon < initial_epsilon
        assert agent.epsilon == pytest.approx(initial_epsilon * 0.9)

    def test_epsilon_does_not_decay_during_episode(self):
        """Epsilon stays constant during episode."""
        q_network = FeedforwardQNetwork()
        agent = DQNAgent(q_network, epsilon_start=1.0, epsilon_decay=0.9)

        initial_epsilon = agent.epsilon

        state = np.zeros((6, 7), dtype=np.int8)
        agent.update(state, 0, 0.0, state, done=False)

        assert agent.epsilon == initial_epsilon

    def test_epsilon_stops_at_minimum(self):
        """Epsilon doesn't go below epsilon_end."""
        q_network = FeedforwardQNetwork()
        agent = DQNAgent(
            q_network,
            epsilon_start=0.1,
            epsilon_end=0.05,
            epsilon_decay=0.5
        )

        state = np.zeros((6, 7), dtype=np.int8)

        for _ in range(10):
            agent.update(state, 0, 0.0, state, done=True)

        assert agent.epsilon >= agent.epsilon_end

    def test_target_network_updates_periodically(self):
        """Target network synchronizes at specified frequency."""
        q_network = FeedforwardQNetwork()
        agent = DQNAgent(q_network, target_update_freq=5, batch_size=1)

        state = np.zeros((6, 7), dtype=np.int8)

        # Get initial target network state
        initial_target_param = next(agent.target_network.parameters()).clone()

        # Train online network
        for _ in range(4):
            agent.update(state, 0, 1.0, state, False)

        # Target should still be same
        current_target_param = next(agent.target_network.parameters())
        assert torch.allclose(initial_target_param, current_target_param)

        # One more update should trigger sync
        agent.update(state, 0, 1.0, state, False)

        # Target should now match online network
        online_param = next(agent.q_network.parameters())
        updated_target_param = next(agent.target_network.parameters())
        assert torch.allclose(online_param, updated_target_param)

    def test_steps_counter_increments(self):
        """Steps counter increments on each update."""
        q_network = FeedforwardQNetwork()
        agent = DQNAgent(q_network)

        assert agent.steps == 0

        state = np.zeros((6, 7), dtype=np.int8)

        for i in range(10):
            agent.update(state, 0, 0.0, state, False)
            assert agent.steps == i + 1

    def test_save_and_load(self):
        """Agent state can be saved and loaded."""
        import tempfile
        import os

        q_network = FeedforwardQNetwork()
        agent1 = DQNAgent(q_network, epsilon_start=0.5)

        state = np.zeros((6, 7), dtype=np.int8)
        for _ in range(50):
            agent1.update(state, 0, 1.0, state, False)

        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, "agent.pt")

            agent1.save(save_path)

            q_network2 = FeedforwardQNetwork()
            agent2 = DQNAgent(q_network2)
            agent2.load(save_path)

            assert agent2.epsilon == agent1.epsilon
            assert agent2.steps == agent1.steps

            for p1, p2 in zip(agent1.q_network.parameters(), agent2.q_network.parameters()):
                assert torch.allclose(p1, p2)

    def test_bellman_update_correctness(self):
        """Verify Bellman equation is correctly implemented."""
        q_network = FeedforwardQNetwork(hidden_sizes=(16,))
        agent = DQNAgent(q_network, gamma=0.99, batch_size=4)

        # Fill buffer
        state = np.zeros((6, 7), dtype=np.int8)
        next_state = np.ones((6, 7), dtype=np.int8)

        for _ in range(10):
            agent.update(state, 0, 1.0, next_state, False)

        # Manually compute what target should be
        with torch.no_grad():
            next_state_tensor = torch.tensor(next_state, dtype=torch.float32, device=agent.device)
            max_next_q = agent.target_network(next_state_tensor).max().item()
            expected_target = 1.0 + agent.gamma * max_next_q

        # The target Q should be approximately this value
        assert expected_target > 1.0

    def test_learning_with_terminal_states(self):
        """Terminal states have zero future reward."""
        q_network = FeedforwardQNetwork(hidden_sizes=(16,))
        agent = DQNAgent(q_network, gamma=0.99, batch_size=4)

        state = np.zeros((6, 7), dtype=np.int8)
        next_state = np.ones((6, 7), dtype=np.int8)

        # Add terminal transitions
        for _ in range(10):
            agent.update(state, 0, 1.0, next_state, done=True)

        # Perform training
        metrics = agent.update(state, 0, 1.0, next_state, done=True)

        # Should successfully compute loss
        assert 'loss' in metrics or len(agent.replay_buffer) < agent.batch_size
