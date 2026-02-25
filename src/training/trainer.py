"""Self-play training infrastructure for DQN agent."""

import os
from datetime import datetime

import numpy as np

from src.agents import RandomAgent, HeuristicAgent
from src.agents.base_agent import BaseAgent
from src.agents.dqn.agent import DQNAgent
from src.envs.connect_four import ConnectFourEnv
from src.utils.metrics_utils import MetricsTracker
from src.utils.obs_utils import normalize_obs


class SelfPlayTrainer:
    """
    Trains a DQN agent via self-play: the agent plays both sides of Connect Four.

    Observation normalization ensures the agent always sees its own tokens as 1
    and the opponent's as 2, giving a unified perspective regardless of side.

    Transitions are deferred by one full round: player_1's "next state" is the
    board after player_2 responds (and vice versa). Terminal transitions receive
    the final game reward; intermediate ones receive 0.

    Epsilon schedule uses a two-phase floor:
      - While replay buffer is filling: epsilon >= explore_floor (default 0.2)
      - Once buffer is full: epsilon >= agent.epsilon_end
    This ensures the agent explores meaningfully before the buffer contains
    enough diverse experience for stable learning.
    """

    def __init__(
        self,
        agent: DQNAgent,
        env: ConnectFourEnv,
        checkpoint_dir: str,
        eval_freq: int = 100,
        checkpoint_freq: int = 500,
        n_eval: int = 50,
        explore_floor: float = 0.2,
    ):
        self.agent = agent
        self.env = env
        self.checkpoint_dir = checkpoint_dir
        self.eval_freq = eval_freq
        self.checkpoint_freq = checkpoint_freq
        self.n_eval = n_eval
        self.explore_floor = explore_floor
        self._best_heuristic_wr = 0.0
        self._eval_opponents = {"random": RandomAgent(), "heuristic": HeuristicAgent()}
        self._log_path = os.path.join(checkpoint_dir, "training.log")
        self.metrics = MetricsTracker(checkpoint_dir)

    def train(self, num_episodes: int) -> None:
        os.makedirs(os.path.join(self.checkpoint_dir, "checkpoints"), exist_ok=True)

        losses = []
        wins_turns: list[float] = []
        losses_turns: list[float] = []

        header = f"Training {num_episodes} episodes → {self.checkpoint_dir}"
        print(header)
        with open(self._log_path, "w") as f:
            f.write(header + "\n")

        for ep in range(num_episodes):
            metrics = self._run_episode()
            if metrics["avg_loss"] > 0:
                losses.append(metrics["avg_loss"])
            if metrics["outcome"] == "win":
                wins_turns.append(metrics["turns"])
            elif metrics["outcome"] == "loss":
                losses_turns.append(metrics["turns"])

            if ep % self.eval_freq == 0:
                eval_results = self._evaluate_all()
                avg_loss = float(np.mean(losses)) if losses else 0.0
                avg_tw = float(np.mean(wins_turns)) if wins_turns else 0.0
                avg_tl = float(np.mean(losses_turns)) if losses_turns else 0.0
                self._log(ep, avg_loss, metrics["epsilon"], eval_results, avg_tw, avg_tl)
                self.metrics.record_episode(ep, avg_loss, metrics["epsilon"], avg_tw, avg_tl)
                self.metrics.record_eval(
                    ep,
                    eval_results["random"]["win_rate"],
                    eval_results["random"]["draw_rate"],
                    eval_results["heuristic"]["win_rate"],
                    eval_results["heuristic"]["draw_rate"],
                )
                self._maybe_save_best(eval_results)
                losses = []
                wins_turns = []
                losses_turns = []

            if ep % self.checkpoint_freq == 0:
                self._save_checkpoint(ep)

        self.metrics.flush()

    def _run_episode(self) -> dict:
        """Run one self-play game, updating the agent from both sides."""
        self.env.reset()

        # player name -> (normalized_obs, action) buffered from previous turn
        last_obs: dict[str, np.ndarray] = {}
        last_action: dict[str, int] = {}
        losses = []
        turns = 0

        while True:
            current = self.env.agent_selection
            pid = 1 if current == "player_1" else 2
            norm_obs = normalize_obs(self.env.observe(current), pid)
            mask = self.env.action_mask()
            action = self.agent.select_action(norm_obs, mask)

            last_obs[current] = norm_obs
            last_action[current] = action

            self.env.step(action)
            turns += 1
            done = any(self.env.terminations.values())

            opponent = "player_2" if current == "player_1" else "player_1"
            opp_pid = 2 if current == "player_1" else 1

            if not done and opponent in last_obs:
                # Complete the opponent's pending transition (non-terminal, reward=0)
                next_opp_obs = normalize_obs(self.env.observe(opponent), opp_pid)
                m = self.agent.update(
                    last_obs[opponent], last_action[opponent], 0.0, next_opp_obs, False
                )
                if "loss" in m:
                    losses.append(m["loss"])
                del last_obs[opponent], last_action[opponent]

            if done:
                for player, obs in last_obs.items():
                    p_pid = 1 if player == "player_1" else 2
                    next_s = normalize_obs(self.env.observe(player), p_pid)
                    reward = float(self.env.rewards[player])
                    m = self.agent.update(obs, last_action[player], reward, next_s, True)
                    if "loss" in m:
                        losses.append(m["loss"])

                # Epsilon decay: two-phase floor
                # - While buffer is filling: stay >= explore_floor for diverse data
                # - Once buffer full: decay to epsilon_end as normal
                buffer_full = len(self.agent.replay_buffer) >= self.agent.replay_buffer.capacity
                min_eps = self.agent.epsilon_end if buffer_full else max(self.agent.epsilon_end, self.explore_floor)
                self.agent.epsilon = max(min_eps, self.agent.epsilon * self.agent.epsilon_decay)

                reward_p1 = self.env.rewards.get("player_1", 0.0)
                outcome = "win" if reward_p1 > 0 else ("loss" if reward_p1 < 0 else "draw")
                break

        return {
            "avg_loss": float(np.mean(losses)) if losses else 0.0,
            "epsilon": self.agent.epsilon,
            "turns": turns,
            "outcome": outcome,
        }

    def _evaluate_all(self) -> dict:
        return {
            name: self._evaluate(opp)
            for name, opp in self._eval_opponents.items()
        }

    def _evaluate(self, opponent: BaseAgent) -> dict:
        """Play n_eval games vs opponent, alternating sides. Returns win/draw rates."""
        wins = draws = 0
        saved_eps = self.agent.epsilon
        self.agent.epsilon = 0.0  # greedy evaluation

        for i in range(self.n_eval):
            dqn_side = "player_1" if i < self.n_eval // 2 else "player_2"
            result = self._play_eval_game(opponent, dqn_side)
            if result == "win":
                wins += 1
            elif result == "draw":
                draws += 1

        self.agent.epsilon = saved_eps
        return {"win_rate": wins / self.n_eval, "draw_rate": draws / self.n_eval}

    def _play_eval_game(self, opponent: BaseAgent, dqn_side: str) -> str:
        """Play one evaluation game. Returns 'win', 'draw', or 'loss' for DQN."""
        self.env.reset()
        agents = {
            dqn_side: self.agent,
            ("player_2" if dqn_side == "player_1" else "player_1"): opponent,
        }

        while not any(self.env.terminations.values()):
            current = self.env.agent_selection
            obs = self.env.observe(current)
            mask = self.env.action_mask()

            if current == dqn_side:
                pid = 1 if current == "player_1" else 2
                action = self.agent.select_action(normalize_obs(obs, pid), mask)
            else:
                action = opponent.select_action(obs, mask)

            self.env.step(action)

        reward = self.env.rewards[dqn_side]
        if reward > 0:
            return "win"
        if reward == 0:
            return "draw"
        return "loss"

    def _log(
        self,
        episode: int,
        avg_loss: float,
        epsilon: float,
        eval_results: dict,
        avg_turns_win: float,
        avg_turns_loss: float,
    ) -> None:
        wr_rand = eval_results["random"]["win_rate"]
        wr_heur = eval_results["heuristic"]["win_rate"]
        line = (
            f"Ep {episode:5d} | Loss {avg_loss:.4f} | Eps {epsilon:.3f}"
            f" | vs Random {wr_rand:.1%} | vs Heuristic {wr_heur:.1%}"
            f" | Turns W/L {avg_turns_win:.1f}/{avg_turns_loss:.1f}"
        )
        print(line)
        with open(self._log_path, "a") as f:
            f.write(line + "\n")

    def _save_checkpoint(self, episode: int) -> None:
        path = os.path.join(self.checkpoint_dir, "checkpoints", f"ep_{episode:04d}.pt")
        self.agent.save(path)

    def _maybe_save_best(self, eval_results: dict) -> None:
        wr = eval_results["heuristic"]["win_rate"]
        if wr > self._best_heuristic_wr:
            self._best_heuristic_wr = wr
            path = os.path.join(self.checkpoint_dir, "checkpoints", "ep_best.pt")
            self.agent.save(path)
