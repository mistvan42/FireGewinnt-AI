"""Demonstration script for baseline agents."""

import numpy as np
from src.envs.connect_four import ConnectFourEnv
from src.agents import RandomAgent, HeuristicAgent


def play_game(env, agent1, agent2, render=True, agent_names=None):
    """
    Play a single game between two agents.

    Args:
        env: Connect Four environment
        agent1: Agent for player_1
        agent2: Agent for player_2
        render: Whether to render the game
        agent_names: Optional dict mapping player to display name

    Returns:
        Winner name ("player_1", "player_2", or "draw")
    """
    if agent_names is None:
        agent_names = {"player_1": "Player 1", "player_2": "Player 2"}

    env.reset()
    agents = {"player_1": agent1, "player_2": agent2}

    if render:
        print(f"\n{agent_names['player_1']} vs {agent_names['player_2']}")
        env.render()
        print()

    move_count = 0
    while not any(env.terminations.values()):
        current = env.agent_selection
        obs = env.observe(current)
        mask = env.action_mask()

        action = agents[current].select_action(obs, mask)
        move_count += 1

        if render:
            print(f"Move {move_count}: {agent_names[current]} plays column {action}")

        env.step(action)

        if render:
            env.render()
            print()

    if env.rewards["player_1"] == 1:
        winner = "player_1"
    elif env.rewards["player_2"] == 1:
        winner = "player_2"
    else:
        winner = "draw"

    if render:
        print("Game Over!")
        if winner == "draw":
            print("Result: Draw")
        else:
            print(f"Winner: {agent_names[winner]}")
        print(f"Total moves: {move_count}\n")

    return winner


def demo_single_game():
    """Demonstrate a single game with rendering."""
    print("=" * 60)
    print("Demo: Heuristic Agent vs Random Agent")
    print("=" * 60)

    env = ConnectFourEnv(render_mode="human")
    heuristic = HeuristicAgent(seed=42)
    random = RandomAgent(seed=42)

    agent_names = {
        "player_1": "Heuristic",
        "player_2": "Random"
    }

    play_game(env, heuristic, random, render=True, agent_names=agent_names)


def demo_tournament():
    """Run a tournament to compare agent performance."""
    print("=" * 60)
    print("Demo: Agent Tournament (20 games)")
    print("=" * 60)

    env = ConnectFourEnv()

    matchups = [
        ("Random vs Random", RandomAgent, RandomAgent),
        ("Heuristic vs Random", HeuristicAgent, RandomAgent),
        ("Random vs Heuristic", RandomAgent, HeuristicAgent),
        ("Heuristic vs Heuristic", HeuristicAgent, HeuristicAgent),
    ]

    for matchup_name, Agent1, Agent2 in matchups:
        print(f"\n{matchup_name}:")

        wins_p1 = 0
        wins_p2 = 0
        draws = 0

        for seed in range(20):
            agent1 = Agent1(seed=seed)
            agent2 = Agent2(seed=seed + 100)

            winner = play_game(env, agent1, agent2, render=False)

            if winner == "player_1":
                wins_p1 += 1
            elif winner == "player_2":
                wins_p2 += 1
            else:
                draws += 1

        print(f"  Player 1 wins: {wins_p1}/20 ({wins_p1*5}%)")
        print(f"  Player 2 wins: {wins_p2}/20 ({wins_p2*5}%)")
        print(f"  Draws: {draws}/20 ({draws*5}%)")


def demo_agent_behavior():
    """Demonstrate specific agent behaviors."""
    print("=" * 60)
    print("Demo: Agent Behavior Analysis")
    print("=" * 60)

    # Test 1: Heuristic takes winning move
    print("\nTest 1: Heuristic takes winning move")
    print("-" * 40)

    agent = HeuristicAgent()
    obs = np.zeros((6, 7), dtype=np.int8)
    obs[5, 0] = 1
    obs[5, 1] = 1
    obs[5, 2] = 1

    mask = np.ones(7, dtype=np.int8)

    action = agent.select_action(obs, mask)
    print(f"Board: X X X _ _ _ _")
    print(f"Heuristic chooses column: {action}")
    print(f"Expected: 3 (winning move)")
    print(f"Result: {'✓ PASS' if action == 3 else '✗ FAIL'}")

    # Test 2: Heuristic blocks opponent
    print("\nTest 2: Heuristic blocks opponent win")
    print("-" * 40)

    agent = HeuristicAgent()
    obs = np.zeros((6, 7), dtype=np.int8)
    obs[5, 0] = 1
    obs[5, 1] = 1
    obs[5, 2] = 1
    obs[4, 0] = 2

    mask = np.ones(7, dtype=np.int8)

    action = agent.select_action(obs, mask)
    print(f"Board bottom: X X X _ _ _ _")
    print(f"Opponent threatens column 3")
    print(f"Heuristic chooses column: {action}")
    print(f"Expected: 3 (blocking move)")
    print(f"Result: {'✓ PASS' if action == 3 else '✗ FAIL'}")

    # Test 3: Heuristic prefers center
    print("\nTest 3: Heuristic prefers center")
    print("-" * 40)

    agent = HeuristicAgent()
    obs = np.zeros((6, 7), dtype=np.int8)
    mask = np.ones(7, dtype=np.int8)

    action = agent.select_action(obs, mask)
    print(f"Empty board")
    print(f"Heuristic chooses column: {action}")
    print(f"Expected: 3 (center column)")
    print(f"Result: {'✓ PASS' if action == 3 else '✗ FAIL'}")


if __name__ == "__main__":
    demo_agent_behavior()
    demo_single_game()
    demo_tournament()
