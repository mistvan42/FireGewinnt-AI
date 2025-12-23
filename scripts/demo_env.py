"""Demonstration script for Connect Four environment."""

import numpy as np
from src.envs.connect_four import ConnectFourEnv


def demo_random_game():
    """Play a random game to demonstrate the environment."""
    print("=== Connect Four Environment Demo ===\n")

    env = ConnectFourEnv(render_mode="human")
    env.reset()

    print("Initial board:")
    env.render()
    print()

    move_count = 0
    while not any(env.terminations.values()):
        current_agent = env.agent_selection
        mask = env.action_mask()
        valid_actions = [i for i, valid in enumerate(mask) if valid]

        if not valid_actions:
            break

        action = np.random.choice(valid_actions)
        move_count += 1

        print(f"Move {move_count}: {current_agent} plays column {action}")
        env.step(action)
        env.render()
        print()

    print("Game Over!")
    if env.rewards["player_1"] == 1:
        print("Winner: player_1")
    elif env.rewards["player_2"] == 1:
        print("Winner: player_2")
    else:
        print("Result: Draw")

    print(f"\nTotal moves: {move_count}")
    print(f"Rewards: {env.rewards}")


def demo_scripted_win():
    """Demonstrate a vertical win."""
    print("\n=== Scripted Win Demo (Vertical) ===\n")

    env = ConnectFourEnv(render_mode="human")
    env.reset()

    moves = [3, 4, 3, 4, 3, 4, 3]

    for i, move in enumerate(moves):
        current_agent = env.agent_selection
        print(f"Move {i+1}: {current_agent} plays column {move}")
        env.step(move)
        env.render()
        print()

        if any(env.terminations.values()):
            print("Game Over!")
            print(f"Winner: {current_agent}")
            break


if __name__ == "__main__":
    demo_random_game()
    demo_scripted_win()
