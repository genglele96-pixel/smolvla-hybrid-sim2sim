"""Render the published rollout figures from the per-trial JSON summary."""

import argparse
from collections import Counter
import json
from math import sqrt
from pathlib import Path
from statistics import NormalDist

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


ROOT = Path(__file__).resolve().parents[1]
TASK_LABELS = {
    "stack_blocks_two": "Stack two blocks",
    "blocks_ranking_size": "Rank blocks by size",
    "TwoRobotStackCube-v1": "Two-robot cube stack",
    "TwoRobotPickCube-v1": "Two-robot cube pick",
    "select_fruit": "Select fruit",
    "blocks_ranking_rgb": "Rank blocks by color",
}
FRAMEWORK_COLORS = {
    "RoboTwin": "#408895",
    "ManiSkill": "#3984A0",
    "VLABench": "#9B6429",
    "MuJoCo": "#A9563D",
}
TASK_FILLS = ("#9ECDB9", "#69A8B0", "#83C4D6", "#519BB5", "#EFB96C", "#E49070")
TASK_SHORT_LABELS = (
    "Stack two\nblocks", "Rank by\nsize", "Stack on\ntarget", "Relay\npick", "Select\nfruit", "Rank by\ncolor",
)
INK = "#253038"
MUTED = "#485762"
GRID = "#DFE5EA"
WILSON_NOTE = "Points show observed proportions. Whiskers show two-sided 95% Wilson intervals."
Z_95 = NormalDist().inv_cdf(0.975)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": MUTED,
    "axes.linewidth": 0.7,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "smolvla-hybrid-evaluation",
})


def counts(trials):
    return sum(trial["success"] for trial in trials), len(trials)


def wilson(successes, total):
    """Return the observed proportion and its 95% Wilson score endpoints."""
    if not 0 <= successes <= total or total < 1:
        raise ValueError(f"Invalid binomial count {successes}/{total}")
    proportion = successes / total
    denominator = 1 + Z_95**2 / total
    center = (proportion + Z_95**2 / (2 * total)) / denominator
    half_width = Z_95 * sqrt(
        proportion * (1 - proportion) / total + Z_95**2 / (4 * total**2)
    ) / denominator
    lower = 0.0 if successes == 0 else center - half_width
    upper = 1.0 if successes == total else center + half_width
    return proportion, lower, upper


def heading(fig, title, subtitle):
    fig.text(0.035, 0.935, title, fontsize=14, weight="bold", va="top")
    fig.text(0.035, 0.865, subtitle, fontsize=8.7, color=MUTED, va="top")


def note(fig, sentence):
    fig.text(0.035, 0.055, sentence, fontsize=7.6, color=MUTED, va="bottom")


def format_rows(ax, labels):
    positions = range(len(labels))
    ax.set_yticks(positions, labels)
    ax.set_ylim(len(labels) - 0.45, -0.55)
    ax.tick_params(axis="y", length=0, pad=9)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def task_rows(ax, tasks):
    format_rows(ax, [f"{TASK_LABELS[task['task']]}\n{task['framework']}" for task in tasks])
    for position, (above, below) in enumerate(zip(tasks, tasks[1:])):
        if above["framework"] != below["framework"]:
            ax.axhline(position + 0.5, c=GRID, linewidth=0.65, zorder=0)


def success_axis(ax, ticks=(0, 25, 50, 75, 100), limits=(-3, 103)):
    ax.set_xlabel("Successful trials (%)", labelpad=6)
    ax.set_xticks(ticks)
    ax.set_xlim(limits)
    ax.tick_params(axis="x", length=3, pad=4)
    ax.grid(axis="x", linewidth=0.65, color=GRID)
    ax.set_axisbelow(True)
    ax.text(
        1.035, 1.045, "Successes / trials", transform=ax.transAxes,
        color=MUTED, fontsize=7.5, va="bottom",
    )


def interval(ax, position, successes, total, color):
    observed, lower, upper = wilson(successes, total)
    ax.errorbar(
        observed * 100, position,
        xerr=[[(observed - lower) * 100], [(upper - observed) * 100]],
        fmt="o", markersize=6.5, color=color, markeredgecolor="white",
        markeredgewidth=0.75, elinewidth=1.6, capsize=2.5, capthick=1.1,
    )
    ax.text(
        1.035, position, f"{successes} / {total}", transform=ax.get_yaxis_transform(),
        va="center", color=INK,
    )


def task_success(summary):
    tasks = summary["tasks"]
    fig = plt.figure(figsize=(7.6, 4.55), facecolor="#FFFEFB")
    fig.text(0.044, 0.95, "Closed-loop manipulation success", fontsize=17, weight="bold", va="top")
    fig.text(0.044, 0.884, f"SmolVLA + RGB localization + IK  ·  {summary['completed']} trials",
             fontsize=9.2, color=MUTED, va="top")

    ax = fig.add_axes((0.108, 0.445, 0.852, 0.336), facecolor="none")
    ax.set_title("a   Per-task success rate", loc="left", fontsize=10, weight="bold", pad=10)
    ax.set(xlim=(-0.52, len(tasks) - 0.48), ylim=(0, 115), ylabel="Success rate (%)")
    ax.set_yticks((0, 25, 50, 75, 100))
    ax.tick_params(axis="y", length=2.7, labelsize=8)
    ax.set_xticks([])
    ax.yaxis.grid(color=GRID, linewidth=0.65)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    sheet = fig.add_axes((0.108, 0.112, 0.852, 0.165), facecolor="none")
    sheet.set(xlim=ax.get_xlim(), ylim=(-5.1, 1.05))
    sheet.set_title("b   Individual trials", loc="left", fontsize=10, weight="bold", pad=3)
    sheet.axis("off")

    for position, (task, fill, label) in enumerate(zip(tasks, TASK_FILLS, TASK_SHORT_LABELS, strict=True)):
        successes, total = counts(task["trials"])
        observed, lower, upper = (100 * value for value in wilson(successes, total))
        ax.bar(position, observed, width=0.60, color=fill, edgecolor=INK, linewidth=0.65)
        ax.errorbar(position, observed, yerr=[[observed - lower], [upper - observed]],
                    color=INK, fmt="none", elinewidth=1.15, capsize=3.2, capthick=1.0)
        ax.text(position, upper + 2.5, f"{observed:g}%", ha="center", va="bottom",
                fontsize=10, weight="bold")
        ax.text(position, -0.068, label, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9.2, weight="bold", linespacing=1.04)
        ax.text(position, -0.274, task["framework"], transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=8, color=MUTED)

        trials = sorted(task["trials"], key=lambda trial: trial["seed"])
        for outcome, marker, color in ((True, "o", FRAMEWORK_COLORS[task["framework"]]),
                                       (False, "x", "#6D7276")):
            sites = [divmod(index, 10) for index, trial in enumerate(trials) if trial["success"] == outcome]
            sheet.scatter([position + (column - 4.5) * 0.073 for _, column in sites],
                          [-row for row, _ in sites], s=9, marker=marker, color=color,
                          linewidths=0.8)
        sheet.text(position, -4.70, f"{successes}/{total}", ha="center", va="top",
                   fontsize=8.5, weight="bold")

    sheet.legend(
        handles=(Line2D([], [], color="#408895", marker="o", linestyle="none", label="Success", markersize=3.7),
                 Line2D([], [], color="#6D7276", marker="x", linestyle="none", label="Failure", markersize=4.3)),
        loc="lower right", bbox_to_anchor=(1, 0.99), ncols=2, frameon=False,
        fontsize=8, handletextpad=0.2, borderaxespad=0,
    )
    fig.text(0.108, 0.030, "Whiskers show 95% Wilson intervals. Each symbol represents one episode.",
             fontsize=8, color=MUTED, va="bottom")
    return fig


def fruit_success(task):
    targets = ("Banana", "Pear", "Orange", "Apple")
    breakdown = task["instruction_breakdown"]
    fig = plt.figure(figsize=(6.55, 3.15))
    heading(fig, "Fruit selection by target", f"VLABench · Single Franka · {task['completed']} trials")
    ax = fig.add_axes((0.17, 0.26, 0.65, 0.52))
    format_rows(ax, targets)
    success_axis(ax)
    for position, target in enumerate(targets):
        instruction = f"Put the {target.lower()} into the plate_seen"
        trials = [trial for trial in task["trials"] if trial["instruction"] == instruction]
        successes, total = counts(trials)
        if breakdown[instruction] != {"completed": total, "successes": successes}:
            raise ValueError(f"Fruit totals disagree with the recorded trials for {target}")
        interval(ax, position, successes, total, FRAMEWORK_COLORS["VLABench"])
    note(fig, WILSON_NOTE)
    return fig


def paired_rgb(task):
    trials = task["trials"]
    pairs = Counter((trial["paired_robotwin_success"], trial["success"]) for trial in trials)
    total = len(trials)
    if len({trial["seed"] for trial in trials}) != total:
        raise ValueError("RGB comparison requires a single pair per scene seed")

    fig = plt.figure(figsize=(7.4, 3.62))
    heading(fig, "Paired RGB block ranking", f"RoboTwin and MuJoCo · {total} shared initial scenes")

    matrix = fig.add_axes((0.16, 0.21, 0.25, 0.50))
    matrix.set_aspect("equal")
    matrix.set_xlim(-0.5, 1.5)
    matrix.set_ylim(1.5, -0.5)
    matrix.set_xticks((0, 1), ("Success", "Failure"))
    matrix.set_yticks((0, 1), ("Success", "Failure"))
    matrix.xaxis.tick_top()
    matrix.xaxis.set_label_position("top")
    matrix.set_xlabel("MuJoCo outcome", fontsize=8.8, labelpad=5)
    matrix.set_ylabel("RoboTwin outcome", fontsize=8.8, labelpad=5)
    matrix.tick_params(length=0, labelsize=8)
    for spine in matrix.spines.values():
        spine.set_visible(False)

    for row, robotwin_success in enumerate((True, False)):
        for col, mujoco_success in enumerate((True, False)):
            count = pairs[robotwin_success, mujoco_success]
            shade = plt.cm.BuGn(0.09 + 0.81 * count / total)
            matrix.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1, facecolor=shade, edgecolor="white"))
            matrix.text(
                col, row, str(count), ha="center", va="center", fontsize=16,
                color="white" if count / total > 0.55 else INK,
            )

    marginal = fig.add_axes((0.53, 0.25, 0.31, 0.43))
    format_rows(marginal, ("RoboTwin", "MuJoCo"))
    success_axis(marginal, ticks=(75, 80, 85, 90, 95, 100), limits=(74, 101.5))
    interval(marginal, 0, pairs[True, True] + pairs[True, False], total, FRAMEWORK_COLORS["RoboTwin"])
    interval(marginal, 1, pairs[True, True] + pairs[False, True], total, FRAMEWORK_COLORS["MuJoCo"])

    note(fig, "Cells show paired scene counts. Whiskers show 95% Wilson intervals for the marginal rates.")
    return fig


def control_attribution(summary):
    tasks = summary["tasks"]
    fig = plt.figure(figsize=(7.4, 4.3))
    heading(
        fig, "Controller attribution",
        f"Logged control steps pooled within each task · {summary['completed']} trials",
    )
    ax = fig.add_axes((0.26, 0.22, 0.70, 0.57))
    task_rows(ax, tasks)
    ax.set_xlabel("Share of recorded control steps (%)", labelpad=6)
    ax.set_xticks((0, 25, 50, 75, 100))
    ax.set_xlim(0, 100)
    ax.tick_params(axis="x", length=3, pad=4)
    ax.grid(axis="x", linewidth=0.65, color=GRID)
    ax.set_axisbelow(True)

    sources = (
        ("model", "SmolVLA actions", "#408895", "white"),
        ("assist", "Assisted actions", "#DAE7E0", INK),
    )
    for position, task in enumerate(tasks):
        source_counts = Counter()
        for trial in task["trials"]:
            source_counts.update(trial["steps_by_source"])
        total_steps = sum(source_counts.values())
        if set(source_counts) - {"model", "assist"} or total_steps != sum(trial["steps"] for trial in task["trials"]):
            raise ValueError(f"Unexpected control-step attribution for {task['task']}")
        start = 0
        for source, label, color, text_color in sources:
            share = 100 * source_counts[source] / total_steps
            ax.barh(
                position, share, left=start, height=0.48, color=color,
                label=label if position == 0 else None,
            )
            if share >= 7:
                ax.text(
                    start + share / 2, position, f"{share:.1f}",
                    ha="center", va="center", color=text_color, fontsize=7.8,
                )
            start += share
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, borderaxespad=0, fontsize=8)
    note(fig, "Control-step units and assistance schedules differ across environments.")
    return fig


def save(fig, output_dir, name):
    fig.savefig(output_dir / f"{name}.png", dpi=600)
    fig.savefig(output_dir / f"{name}.pdf", metadata={"CreationDate": None})
    svg = output_dir / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n",
                   encoding="utf-8")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=ROOT / "results" / "summary.json")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    tasks = {task["task"]: task for task in summary["tasks"]}
    if tuple(tasks) != tuple(TASK_LABELS):
        raise ValueError("Expected the six published evaluation tasks in the summary")
    for name, task in tasks.items():
        if counts(task["trials"]) != (task["successes"], task["completed"]):
            raise ValueError(f"Task totals disagree with the recorded trials for {name}")
    trials = [trial for task in tasks.values() for trial in task["trials"]]
    if counts(trials) != (summary["successes"], summary["completed"]):
        raise ValueError("Overall totals disagree with the recorded trials")
    args.output.mkdir(parents=True, exist_ok=True)
    save(task_success(summary), args.output, "task_success")
    save(fruit_success(tasks["select_fruit"]), args.output, "fruit_success")
    save(paired_rgb(tasks["blocks_ranking_rgb"]), args.output, "paired_rgb")
    save(control_attribution(summary), args.output, "control_attribution")


if __name__ == "__main__":
    main()
