"""Plot recorded rollout lengths by task and outcome from episodes.csv."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from pathlib import Path
from random import Random

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter

from plot_results import save


ROOT = Path(__file__).resolve().parents[1]
PAPER = "#FFFEFB"
INK = "#253038"
MUTED = "#526269"
GRID = "#DFE5E2"


@dataclass(frozen=True)
class Task:
    key: str
    framework: str
    label: str
    color: str
    horizon: int


TASKS = (
    Task("stack_blocks_two", "RoboTwin", "Stack two blocks", "#9ECDB9", 800),
    Task("blocks_ranking_size", "RoboTwin", "Rank blocks by size", "#69A8B0", 1200),
    Task("TwoRobotStackCube-v1", "ManiSkill", "Two-robot cube stack", "#83C4D6", 100),
    Task("TwoRobotPickCube-v1", "ManiSkill", "Two-robot cube pick", "#519BB5", 100),
    Task("select_fruit", "VLABench", "Select fruit", "#EFB96C", 500),
    Task("blocks_ranking_rgb", "MuJoCo", "Rank blocks by color", "#E49070", 1200),
)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "figure.facecolor": PAPER,
    "axes.facecolor": PAPER,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": GRID,
    "xtick.color": INK,
    "ytick.color": MUTED,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "smolvla-episode-steps",
})


def read_steps(path):
    tasks = {(task.framework, task.key): task for task in TASKS}
    steps = {task.key: {True: [], False: []} for task in TASKS}
    seen = set()
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            task = tasks[(row["framework"], row["task"])]
            trial = task.key, int(row["seed"])
            success = {"0": False, "1": True}[row["success"]]
            length = int(row["steps"])
            if trial in seen or not 0 < length <= task.horizon:
                raise ValueError(f"Invalid episode {trial} with {length} steps")
            seen.add(trial)
            steps[task.key][success].append(length)
    missing = [task.key for task in TASKS if not any(steps[task.key].values())]
    if missing:
        raise ValueError(f"No episodes for {', '.join(missing)}")
    return steps


def jitter(values, position):
    """Spread exact ties predictably without changing recorded step counts."""
    counts = defaultdict(int)
    for value in values:
        counts[value] += 1
    rng = Random(742)
    centers = []
    lengths = []
    for length, total in sorted(counts.items()):
        if total == 1:
            offsets = [rng.uniform(-0.23, 0.23)]
        else:
            span = min(0.39, 0.039 * (total - 1))
            midpoint = rng.uniform(-0.025, 0.025)
            offsets = [midpoint + span * (2 * index / (total - 1) - 1) for index in range(total)]
        centers.extend(position + offset for offset in offsets)
        lengths.extend([length] * total)
    return centers, lengths


def panel(ax, task, groups, letter):
    for x, y, label, style in (
        (0, 15, letter, {"fontsize": 11, "fontweight": "bold"}),
        (13, 15, task.label, {"fontsize": 10.5, "fontweight": "bold"}),
        (13, 4, task.framework, {"fontsize": 8.5, "color": MUTED}),
    ):
        ax.annotate(label, (0, 1), xycoords="axes fraction", xytext=(x, y),
                    textcoords="offset points", va="bottom", **style)

    ax.set_xlim(-0.47, 1.47)
    ax.set_ylim(0, task.horizon * 1.10)
    ax.set_yticks(range(0, task.horizon + 1, task.horizon // 4))
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.7)
    ax.tick_params(axis="both", length=0, pad=4, labelsize=8.5)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)

    for position, outcome in enumerate((True, False)):
        values = groups[outcome]
        if not values:
            continue
        color = task.color if outcome else PAPER
        ax.boxplot(
            values,
            positions=[position],
            widths=0.30,
            showfliers=False,
            manage_ticks=False,
            patch_artist=True,
            boxprops={"facecolor": color, "alpha": 0.45, "edgecolor": MUTED, "linewidth": 1.0},
            whiskerprops={"color": MUTED, "linewidth": 0.9},
            capprops={"color": MUTED, "linewidth": 0.9},
            medianprops={"color": INK, "linewidth": 1.6},
        )
        centers, lengths = jitter(values, position)
        ax.scatter(
            centers, lengths,
            s=8 if outcome else 7, marker="o" if outcome else "D", facecolors=color,
            edgecolors=INK, linewidths=0.4, alpha=0.72 if outcome else 0.82, zorder=3,
        )
    ax.set_xticks((0, 1), (f"Success\n(n={len(groups[True])})", f"Failure\n(n={len(groups[False])})"))


def plot_episode_steps(steps):
    total = sum(len(group) for task in steps.values() for group in task.values())
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 5.75))
    fig.subplots_adjust(left=0.1, right=0.97, bottom=0.19, top=0.76, wspace=0.36, hspace=0.78)
    fig.text(0.035, 0.95, "Steps to episode termination", fontsize=17, fontweight="bold", va="top")
    fig.text(0.035, 0.89, f"{total} closed-loop trials across {len(TASKS)} tasks", fontsize=9.4, color=MUTED, va="top")
    fig.supylabel("Recorded control steps", x=0.023, y=0.48, fontsize=10)

    for letter, ax, task in zip("abcdef", axes.flat, TASKS):
        panel(ax, task, steps[task.key], letter)

    legend = (
        Line2D([], [], linestyle="none", marker="o", markersize=4.6, markerfacecolor="#9ECDB9",
               markeredgecolor=INK, markeredgewidth=0.55, label="Successful trial"),
        Line2D([], [], linestyle="none", marker="D", markersize=4.2, markerfacecolor=PAPER,
               markeredgecolor=INK, markeredgewidth=0.55, label="Failed trial"),
    )
    fig.legend(handles=legend, loc="lower right", bbox_to_anchor=(0.973, 0.875),
               ncols=2, frameon=False, fontsize=8.5, columnspacing=1.0, handletextpad=0.3)
    fig.text(0.035, 0.064, "Boxes show the median and interquartile range (IQR). Whiskers reach the outermost data within 1.5 × IQR of the box.",
             fontsize=8, color=MUTED)
    fig.text(0.035, 0.029, "Each point is a trial with horizontal jitter. Control intervals and axis ranges vary by task.",
             fontsize=8, color=MUTED)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, default=ROOT / "results" / "episodes.csv")
    parser.add_argument("--out", type=Path, default=ROOT / "figures")
    args = parser.parse_args()

    fig = plot_episode_steps(read_steps(args.episodes))
    args.out.mkdir(parents=True, exist_ok=True)
    save(fig, args.out, "episode_steps")


if __name__ == "__main__":
    main()
