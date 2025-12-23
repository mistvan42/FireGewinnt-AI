"""Tests for console UI components."""

from unittest.mock import patch
import numpy as np
import pytest

from src.ui.console import HumanAgent, ConsoleGame
from src.agents import RandomAgent


def test_human_agent_valid_input():
    """Test HumanAgent accepts valid column input."""
    agent = HumanAgent()
    obs = np.zeros((6, 7), dtype=np.int8)
    mask = np.ones(7, dtype=np.int8)

    with patch('builtins.input', return_value='3'):
        action = agent.select_action(obs, mask)
        assert action == 3


def test_human_agent_invalid_then_valid():
    """Test HumanAgent retries after invalid input."""
    agent = HumanAgent()
    obs = np.zeros((6, 7), dtype=np.int8)
    mask = np.ones(7, dtype=np.int8)

    with patch('builtins.input', side_effect=['abc', '10', '5']):
        action = agent.select_action(obs, mask)
        assert action == 5


def test_human_agent_full_column():
    """Test HumanAgent rejects full column."""
    agent = HumanAgent()
    obs = np.zeros((6, 7), dtype=np.int8)
    mask = np.array([1, 1, 0, 1, 1, 1, 1], dtype=np.int8)

    with patch('builtins.input', side_effect=['2', '4']):
        action = agent.select_action(obs, mask)
        assert action == 4


def test_human_agent_quit():
    """Test HumanAgent raises KeyboardInterrupt on quit."""
    agent = HumanAgent()
    obs = np.zeros((6, 7), dtype=np.int8)
    mask = np.ones(7, dtype=np.int8)

    with patch('builtins.input', return_value='q'):
        with pytest.raises(KeyboardInterrupt):
            agent.select_action(obs, mask)


def test_console_game_initialization():
    """Test ConsoleGame initializes correctly."""
    human = HumanAgent()
    ai = RandomAgent()

    game = ConsoleGame(human, ai, human_plays_first=True)
    assert game.agents["player_1"] == human
    assert game.agents["player_2"] == ai
    assert game.roles["player_1"] == "You"

    game = ConsoleGame(human, ai, human_plays_first=False)
    assert game.agents["player_1"] == ai
    assert game.agents["player_2"] == human
    assert game.roles["player_2"] == "You"


def test_console_game_full_game():
    """Test a complete game with mocked human input."""
    human = HumanAgent()
    ai = RandomAgent(seed=42)

    game = ConsoleGame(human, ai, human_plays_first=True)

    # Mock human moves (column 3 repeatedly to try for vertical win)
    human_moves = ['3'] * 10
    ai_moves_trigger = []

    def mock_input(prompt):
        if "Choose column" in prompt:
            return human_moves.pop(0)
        return ""

    with patch('builtins.input', side_effect=mock_input):
        with patch('builtins.print'):
            winner = game.play_game()

    assert winner in ["human", "ai", "draw"]
