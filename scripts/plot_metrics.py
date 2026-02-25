"""Plot evaluation metrics from a training run directory.

Usage:
    uv run scripts/plot_metrics.py experiments/runs/<timestamp>/
"""

import csv
import os
import sys

import matplotlib.pyplot as plt


def read_eval_csv(run_dir: str) -> tuple[list, list, list]:
    path = os.path.join(run_dir, "eval.csv")
    episodes, random_wr, heuristic_wr = [], [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            episodes.append(int(row["episode"]))
            random_wr.append(float(row["vs_random_wr"]))
            heuristic_wr.append(float(row["vs_heuristic_wr"]))
    return episodes, random_wr, heuristic_wr


def plot(run_dir: str) -> None:
    episodes, random_wr, heuristic_wr = read_eval_csv(run_dir)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    fig.suptitle(f"DQN Learning Curve\n{os.path.basename(run_dir)}")

    ax1.plot(episodes, random_wr, color="steelblue")
    ax1.set_ylabel("Win rate vs Random")
    ax1.set_ylim(0, 1)
    ax1.axhline(0.5, color="grey", linestyle="--", linewidth=0.8)
    ax1.grid(True, alpha=0.3)

    ax2.plot(episodes, heuristic_wr, color="darkorange")
    ax2.set_ylabel("Win rate vs Heuristic")
    ax2.set_xlabel("Episode")
    ax2.set_ylim(0, 1)
    ax2.axhline(0.5, color="grey", linestyle="--", linewidth=0.8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(run_dir, "eval_metrics.png")
    plt.savefig(out_path, dpi=150)
    print(f"Saved → {out_path}")
    plt.show()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: uv run scripts/plot_metrics.py <run_dir>")
        sys.exit(1)
    plot(sys.argv[1])
