"""
Grid search over DQN hyperparameters.

Grid (2 × 3 × 3 × 2 = 36 runs):
  learning_rate:      [1e-4, 1e-5]
  target_update_freq: [1000, 2000, 4000]
  eps_decay_pct:      [0.25, 0.50, 0.75]  fraction of episodes where eps reaches eps_end
  episodes:           [10_000, 20_000]

Epsilon decay is computed before any training starts:
  decay = eps_end ^ (1 / (pct * episodes))

Results land in experiments/grid_search/<timestamp>/
A summary.md and summary.csv are written after all runs complete.
An incremental results.csv is updated after every finished run.
"""

import csv
import math
import os
from datetime import datetime

from src.agents.dqn.agent import DQNAgent
from src.envs.connect_four import ConnectFourEnv
from src.networks.feedforward import FeedforwardQNetwork
from src.training import SelfPlayTrainer

LEARNING_RATES      = [1e-4, 1e-5]
TARGET_UPDATE_FREQS = [1000, 2000, 4000]
EPS_DECAY_PCTS      = [0.25, 0.50, 0.75]
EPISODE_BUDGETS     = [10_000, 20_000]

EPS_END = 0.01


def compute_decay(episodes: int, pct: float) -> float:
    """Decay factor so epsilon reaches EPS_END at (pct * episodes)."""
    return EPS_END ** (1.0 / (pct * episodes))


def run_single(
    run_dir: str,
    lr: float,
    target_update_freq: int,
    eps_decay: float,
    episodes: int,
) -> None:
    eval_freq = episodes // 10  # 10 eval checkpoints per run

    network = FeedforwardQNetwork()
    agent = DQNAgent(
        network,
        learning_rate=lr,
        epsilon_decay=eps_decay,
        target_update_freq=target_update_freq,
    )
    env = ConnectFourEnv()
    trainer = SelfPlayTrainer(
        agent, env, run_dir,
        eval_freq=eval_freq,
        checkpoint_freq=episodes,   # single checkpoint at end only
        n_eval=50,
    )
    trainer.train(episodes)


def _read_peak_metrics(run_dir: str) -> dict:
    eval_path  = os.path.join(run_dir, "eval.csv")
    train_path = os.path.join(run_dir, "training.csv")

    peak_wr = final_wr = 0.0
    if os.path.exists(eval_path):
        with open(eval_path) as f:
            rows = list(csv.DictReader(f))
        if rows:
            wrs     = [float(r["vs_heuristic_wr"]) for r in rows]
            peak_wr  = max(wrs)
            final_wr = wrs[-1]

    avg_turns_win = avg_turns_loss = 0.0
    if os.path.exists(train_path):
        with open(train_path) as f:
            rows = list(csv.DictReader(f))
        if rows:
            tw = [float(r["avg_turns_win"])  for r in rows if float(r["avg_turns_win"])  > 0]
            tl = [float(r["avg_turns_loss"]) for r in rows if float(r["avg_turns_loss"]) > 0]
            if tw: avg_turns_win  = tw[-1]
            if tl: avg_turns_loss = tl[-1]

    return {
        "peak_wr": peak_wr, "final_wr": final_wr,
        "avg_turns_win": avg_turns_win, "avg_turns_loss": avg_turns_loss,
    }


def _append_result_csv(path: str, run: dict) -> None:
    """Append one completed run to the incremental results CSV."""
    write_header = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow([
                "episodes", "lr", "target_update_freq",
                "eps_decay_pct", "eps_decay",
                "peak_wr", "final_wr", "avg_turns_win", "avg_turns_loss",
            ])
        m = run["metrics"]
        w.writerow([
            run["episodes"], run["lr"], run["target_update_freq"],
            run["eps_decay_pct"], f"{run['eps_decay']:.6f}",
            f"{m['peak_wr']:.4f}", f"{m['final_wr']:.4f}",
            f"{m['avg_turns_win']:.1f}", f"{m['avg_turns_loss']:.1f}",
        ])


def write_summary(runs: list[dict], grid_dir: str) -> None:
    runs_sorted = sorted(runs, key=lambda r: r["metrics"]["peak_wr"], reverse=True)

    col = f"{'#':>3} {'eps':>7} {'lr':>7} {'uf':>6} {'pct':>5} {'decay':>9}  {'peak_wr':>8} {'final_wr':>9} {'turns_W':>8} {'turns_L':>8}"
    lines = ["# Grid Search Summary\n", col, "-" * 80]

    for i, r in enumerate(runs_sorted, 1):
        m = r["metrics"]
        lines.append(
            f"{i:>3} {r['episodes']:>7,} {r['lr']:>7.0e} {r['target_update_freq']:>6}"
            f" {r['eps_decay_pct']*100:>4.0f}%  {r['eps_decay']:>9.6f}"
            f"  {m['peak_wr']:>8.1%} {m['final_wr']:>9.1%}"
            f" {m['avg_turns_win']:>8.1f} {m['avg_turns_loss']:>8.1f}"
        )

    summary = "\n".join(lines) + "\n"
    print("\n" + summary)

    path = os.path.join(grid_dir, "summary.md")
    with open(path, "w") as f:
        f.write(summary)
    print(f"Summary → {path}")


def main() -> None:
    grid_dir = os.path.join(
        "experiments", "grid_search", datetime.now().strftime("%Y%m%d_%H%M%S")
    )
    os.makedirs(grid_dir, exist_ok=True)
    results_csv = os.path.join(grid_dir, "results.csv")

    configs = [
        (ep, lr, uf, pct)
        for ep  in EPISODE_BUDGETS
        for lr  in LEARNING_RATES
        for uf  in TARGET_UPDATE_FREQS
        for pct in EPS_DECAY_PCTS
    ]
    total = len(configs)

    # Print full plan before any training starts
    print(f"Grid search: {total} runs → {grid_dir}\n")
    print(f"{'#':>3} {'episodes':>9} {'lr':>7} {'upd_freq':>9} {'pct':>6} {'decay':>10}  eps=0.01 at")
    print("-" * 60)
    for n, (ep, lr, uf, pct) in enumerate(configs, 1):
        decay = compute_decay(ep, pct)
        at_ep = math.log(EPS_END) / math.log(decay)
        print(f"{n:>3} {ep:>9,} {lr:>7.0e} {uf:>9} {pct*100:>5.0f}%  {decay:>10.6f}  ep ~{at_ep:.0f}")
    print()

    runs = []
    for n, (episodes, lr, target_update_freq, pct) in enumerate(configs, 1):
        eps_decay = compute_decay(episodes, pct)
        run_name  = f"ep{episodes}_lr{lr:.0e}_uf{target_update_freq}_d{int(pct*100)}"
        run_dir   = os.path.join(grid_dir, run_name)

        print(f"[{n}/{total}] ep={episodes}  lr={lr:.0e}  uf={target_update_freq}"
              f"  decay_pct={pct:.0%}  eps_decay={eps_decay:.6f}")

        run_single(run_dir, lr, target_update_freq, eps_decay, episodes)

        run = {
            "episodes": episodes, "lr": lr,
            "target_update_freq": target_update_freq,
            "eps_decay_pct": pct, "eps_decay": eps_decay,
            "run_dir": run_dir,
            "metrics": _read_peak_metrics(run_dir),
        }
        runs.append(run)
        _append_result_csv(results_csv, run)

        m = run["metrics"]
        print(f"         → peak_wr={m['peak_wr']:.1%}  final_wr={m['final_wr']:.1%}\n")

    write_summary(runs, grid_dir)
    print("Grid search complete.")


if __name__ == "__main__":
    main()
