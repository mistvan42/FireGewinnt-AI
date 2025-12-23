"""Tests for Connect Four agents."""

import numpy as np
import pytest
from src.agents import BaseAgent, RandomAgent, HeuristicAgent
from src.envs.connect_four import ConnectFourEnv


class TestBaseAgent:
    """Test abstract base agent."""

    def test_cannot_instantiate(self):
        """BaseAgent cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseAgent("test")

    def test_update_default(self):
        """Default update() returns empty dict."""
        agent = RandomAgent()
        assert agent.update() == {}


class TestRandomAgent:
    """Test random agent."""

    def test_initialization(self):
        """Random agent initializes correctly."""
        agent = RandomAgent(name="test_random")
        assert agent.name == "test_random"

    def test_seeded_reproducibility(self):
        """Same seed produces same action sequence."""
        obs = np.zeros((6, 7), dtype=np.int8)
        mask = np.ones(7, dtype=np.int8)

        agent1 = RandomAgent(seed=42)
        agent2 = RandomAgent(seed=42)

        actions1 = [agent1.select_action(obs, mask) for _ in range(10)]
        actions2 = [agent2.select_action(obs, mask) for _ in range(10)]

        assert actions1 == actions2

    def test_respects_action_mask(self):
        """Random agent only selects valid actions."""
        obs = np.zeros((6, 7), dtype=np.int8)
        mask = np.array([0, 0, 1, 0, 1, 0, 1], dtype=np.int8)

        agent = RandomAgent()
        for _ in range(20):
            action = agent.select_action(obs, mask)
            assert action in [2, 4, 6]

    def test_uniform_distribution(self):
        """Actions are roughly uniformly distributed."""
        obs = np.zeros((6, 7), dtype=np.int8)
        mask = np.ones(7, dtype=np.int8)

        agent = RandomAgent(seed=42)
        actions = [agent.select_action(obs, mask) for _ in range(700)]

        # Each action should appear ~100 times (with some variance)
        for col in range(7):
            count = actions.count(col)
            assert 60 < count < 140


class TestHeuristicAgent:
    """Test heuristic agent."""

    def test_initialization(self):
        """Heuristic agent initializes correctly."""
        agent = HeuristicAgent(name="test_heuristic")
        assert agent.name == "test_heuristic"

    def test_takes_winning_move(self):
        """Agent takes immediate winning move."""
        agent = HeuristicAgent()

        # Set up board where player 1 can win by playing column 3
        obs = np.zeros((6, 7), dtype=np.int8)
        obs[5, 0] = 1
        obs[5, 1] = 1
        obs[5, 2] = 1
        obs[5, 4] = 2
        obs[5, 5] = 2
        obs[5, 6] = 2

        mask = np.array([0, 0, 0, 1, 0, 0, 0], dtype=np.int8)

        action = agent.select_action(obs, mask)
        assert action == 3

    def test_blocks_opponent_win(self):
        """Agent blocks opponent's winning move."""
        agent = HeuristicAgent()

        # Set up board where opponent (player 1) can win in column 3
        obs = np.zeros((6, 7), dtype=np.int8)
        obs[5, 0] = 1
        obs[5, 1] = 1
        obs[5, 2] = 1
        obs[4, 0] = 2

        mask = np.ones(7, dtype=np.int8)

        action = agent.select_action(obs, mask)
        assert action == 3

    def test_prefers_center(self):
        """Agent prefers center column when no threats."""
        agent = HeuristicAgent()

        obs = np.zeros((6, 7), dtype=np.int8)
        mask = np.ones(7, dtype=np.int8)

        action = agent.select_action(obs, mask)
        assert action == 3

    def test_player_identification(self):
        """Agent correctly identifies which player it is."""
        agent = HeuristicAgent()

        obs = np.zeros((6, 7), dtype=np.int8)
        obs[5, 0] = 1
        obs[5, 1] = 2
        assert agent._identify_player(obs) == 1

        obs[5, 2] = 1
        assert agent._identify_player(obs) == 2

    def test_respects_action_mask(self):
        """Heuristic agent only selects valid actions."""
        agent = HeuristicAgent()

        obs = np.zeros((6, 7), dtype=np.int8)
        mask = np.array([1, 0, 1, 0, 1, 0, 1], dtype=np.int8)

        for _ in range(20):
            action = agent.select_action(obs, mask)
            assert mask[action] == 1


class TestAgentEnvironmentIntegration:
    """Test agents playing in actual environment."""

    def test_random_vs_random(self):
        """Two random agents can play a complete game."""
        env = ConnectFourEnv()
        env.reset()

        agent1 = RandomAgent(seed=42)
        agent2 = RandomAgent(seed=43)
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

    def test_heuristic_vs_random(self):
        """Heuristic agent can play against random."""
        env = ConnectFourEnv()
        env.reset()

        agent_h = HeuristicAgent(seed=42)
        agent_r = RandomAgent(seed=42)
        agents = {"player_1": agent_h, "player_2": agent_r}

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

    def test_heuristic_winrate_vs_random(self):
        """Heuristic should win majority of games vs random."""
        wins = 0
        games = 20

        for seed in range(games):
            env = ConnectFourEnv()
            env.reset()

            agent_h = HeuristicAgent(seed=seed)
            agent_r = RandomAgent(seed=seed + 1000)
            agents = {"player_1": agent_h, "player_2": agent_r}

            while not any(env.terminations.values()):
                current = env.agent_selection
                obs = env.observe(current)
                mask = env.action_mask()
                action = agents[current].select_action(obs, mask)
                env.step(action)

            if env.rewards["player_1"] == 1:
                wins += 1

        # Heuristic should win > 50% as player 1
        assert wins > games * 0.5
