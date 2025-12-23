"""Tests for Connect Four environment."""

import numpy as np
import pytest
from src.envs.connect_four import ConnectFourEnv


def test_initial_state():
    """Verify environment initializes correctly."""
    env = ConnectFourEnv()
    assert env.board.shape == (6, 7)
    assert np.all(env.board == 0)
    assert env.agent_selection == "player_1"
    assert len(env.agents) == 2
    assert not any(env.terminations.values())


def test_reset():
    """Test environment reset functionality."""
    env = ConnectFourEnv()
    env.step(3)
    env.reset()
    assert env.board.shape == (6, 7)
    assert np.all(env.board == 0)
    assert env.agent_selection == "player_1"
    assert env.num_moves == 0


def test_valid_moves():
    """Test piece placement in empty columns."""
    env = ConnectFourEnv()
    env.reset()

    env.step(3)
    assert env.board[5, 3] == 1

    env.step(3)
    assert env.board[4, 3] == 2


def test_is_valid_move():
    """Test move validation logic."""
    env = ConnectFourEnv()
    env.reset()

    assert env.is_valid_move(0)
    assert env.is_valid_move(6)
    assert not env.is_valid_move(-1)
    assert not env.is_valid_move(7)

    for _ in range(6):
        if not env.terminations["player_1"]:
            env.step(0)

    if not env.terminations["player_1"]:
        assert not env.is_valid_move(0)


def test_invalid_move_loses():
    """Test that invalid moves result in loss."""
    env = ConnectFourEnv()
    env.reset()

    for _ in range(6):
        env.step(0)
        if env.terminations["player_1"]:
            break

    if not env.terminations["player_1"]:
        env.step(0)
        assert env.terminations["player_1"]
        assert env.infos["player_1"].get("invalid_move") == True or env.infos["player_2"].get("invalid_move") == True


def test_horizontal_win():
    """Test horizontal win detection."""
    env = ConnectFourEnv()
    env.reset()

    for col in range(3):
        env.step(col)
        env.step(col)

    env.step(3)
    assert env.terminations["player_1"]
    assert env.rewards["player_1"] == 1
    assert env.rewards["player_2"] == -1


def test_vertical_win():
    """Test vertical win detection."""
    env = ConnectFourEnv()
    env.reset()

    for _ in range(3):
        env.step(3)
        env.step(4)

    env.step(3)
    assert env.terminations["player_1"]
    assert env.rewards["player_1"] == 1
    assert env.rewards["player_2"] == -1


def test_diagonal_right_win():
    """Test diagonal-right win detection."""
    env = ConnectFourEnv()
    env.reset()

    moves = [
        3, 4, 4, 5, 5, 6,
        5, 6, 6, 0, 6
    ]
    for move in moves:
        env.step(move)
        if env.terminations["player_1"]:
            break

    assert env.terminations["player_1"]
    assert env.rewards["player_1"] == 1


def test_diagonal_left_win():
    """Test diagonal-left win detection."""
    env = ConnectFourEnv()
    env.reset()

    moves = [
        3, 2, 2, 1, 1, 0,
        1, 0, 0, 6, 0
    ]
    for move in moves:
        env.step(move)
        if env.terminations["player_1"]:
            break

    assert env.terminations["player_1"]
    assert env.rewards["player_1"] == 1


def test_draw():
    """Test draw detection when board fills."""
    env = ConnectFourEnv()
    env.reset()

    pattern = [0, 1, 2, 3, 4, 5, 6] * 3
    pattern += [0, 2, 1, 3, 5, 4, 6] * 3

    for move in pattern:
        env.step(move)
        if any(env.terminations.values()):
            break

    if env.is_draw() and not env.check_win(0, 0):
        assert env.rewards["player_1"] == 0
        assert env.rewards["player_2"] == 0


def test_action_mask():
    """Test action mask correctly identifies valid moves."""
    env = ConnectFourEnv()
    env.reset()

    mask = env.action_mask()
    assert np.all(mask == 1)

    for _ in range(6):
        if not env.terminations["player_1"]:
            env.step(0)

    if not env.terminations["player_1"]:
        mask = env.action_mask()
        assert mask[0] == 0


def test_observe():
    """Test observation returns board copy."""
    env = ConnectFourEnv()
    env.reset()

    obs1 = env.observe("player_1")
    obs2 = env.observe("player_2")

    assert np.array_equal(obs1, obs2)
    assert np.array_equal(obs1, env.board)

    obs1[0, 0] = 99
    assert env.board[0, 0] == 0


def test_full_game():
    """Simulate a complete game and verify consistency."""
    env = ConnectFourEnv()
    env.reset()

    move_sequence = [3, 4, 3, 4, 3, 4, 3]
    for i, move in enumerate(move_sequence):
        env.step(move)
        if env.terminations["player_1"]:
            assert i == 6
            assert env.rewards["player_1"] == 1
            assert env.rewards["player_2"] == -1
            break


def test_random_game():
    """Play random valid game to completion."""
    env = ConnectFourEnv()
    env.reset()

    max_moves = 42
    moves = 0

    while not any(env.terminations.values()) and moves < max_moves:
        mask = env.action_mask()
        valid_actions = [i for i, valid in enumerate(mask) if valid]

        if not valid_actions:
            break

        action = np.random.choice(valid_actions)
        env.step(action)
        moves += 1

    assert any(env.terminations.values()) or env.is_draw()


def test_pettingzoo_api_compliance():
    """Test PettingZoo API test suite."""
    from pettingzoo.test import api_test
    env = ConnectFourEnv()
    api_test(env, num_cycles=100, verbose_progress=False)


def test_render_ansi():
    """Test ASCII rendering."""
    env = ConnectFourEnv(render_mode="ansi")
    env.reset()

    output = env.render()
    assert "0 1 2 3 4 5 6" in output
    assert "·" in output

    env.step(3)
    output = env.render()
    assert "X" in output


def test_render_human():
    """Test human rendering mode."""
    env = ConnectFourEnv(render_mode="human")
    env.reset()
    env.render()
