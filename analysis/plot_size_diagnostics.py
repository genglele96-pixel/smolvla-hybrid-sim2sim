"""Plot terminal geometry and unmet criteria for RoboTwin size ranking."""

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from plot_results import save


ROOT = Path(__file__).resolve().parents[1]
INK = "#253038"
MUTED = "#56636A"
GRID = "#DFE6E6"
SEAFOAM = "#8ABCAF"
OCHRE = "#EFB96C"
CORAL = "#E49070"
X_LIMIT_M = 0.13
Y_LIMIT_M = 0.03
OPEN_GRIPPER = 0.8
LABELS = {
    "size_order": "Left-to-right\nsize order",
    "x_gap": "Along-row spacing",
    "y_alignment": "Across-row alignment",
    "left_gripper_open": "Left gripper open",
    "right_gripper_open": "Right gripper open",
}


def terminal_diagnostics(report):
    trials = report["trials"]
    if report["task"] != "blocks_ranking_size" or not trials:
        raise ValueError("Expected a RoboTwin blocks_ranking_size report")
    if len({trial["seed"] for trial in trials}) != len(trials) or report["completed"] != len(trials):
        raise ValueError("Expected one terminal record per completed scene seed")

    points = []
    counts = Counter(dict.fromkeys(LABELS, 0))
    for trial in trials:
        # The rollout stores positions in large, medium, small order. Its physics
        # API returns float32 positions, and the predicate uses strict inequalities.
        positions = np.asarray(trial["terminal"], dtype=np.float32)
        grip = trial["grip"]
        if positions.shape != (3, 3) or len(grip) != 2:
            raise ValueError(f"Malformed terminal state for seed {trial['seed']}")
        if not np.isfinite(positions).all() or not np.isfinite(grip).all():
            raise ValueError(f"Non-finite terminal state for seed {trial['seed']}")

        dx, dy = np.diff(positions[:, :2], axis=0).T
        max_x = np.abs(dx).max()
        max_y = np.abs(dy).max()
        checks = (
            ("size_order", np.all(dx > 0)),
            ("x_gap", float(max_x) < X_LIMIT_M),
            ("y_alignment", float(max_y) < Y_LIMIT_M),
            ("left_gripper_open", grip[0] > OPEN_GRIPPER),
            ("right_gripper_open", grip[1] > OPEN_GRIPPER),
        )
        unmet = [name for name, passed in checks if not passed]
        if unmet != trial["reasons"] or trial["success"] != (not unmet):
            raise ValueError(f"Computed predicates disagree with the archive for seed {trial['seed']}")
        counts.update(unmet)
        points.append((100 * float(max_x), 100 * float(max_y), trial["success"]))

    if sum(success for _, _, success in points) != report["successes"]:
        raise ValueError("Computed success total disagrees with the archive")
    return points, counts


def plot_diagnostics(points, counts):
    plt.rcParams.update({
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "svg.hashsalt": "smolvla-size-diagnostics",
    })

    total = len(points)
    successes = sum(success for _, _, success in points)
    figure, (scatter, bars) = plt.subplots(1, 2, figsize=(8.05, 3.95), facecolor="#FFFEFB",
                                           gridspec_kw={"width_ratios": (1.3, 1)})
    figure.subplots_adjust(left=0.095, right=0.945, bottom=0.265, top=0.75, wspace=0.62)
    figure.text(0.045, 0.93, "Terminal criteria in size ranking", fontsize=14, weight="bold", va="top")
    figure.text(0.045, 0.854, f"RoboTwin · {total} closed-loop trials · {successes} successes",
                fontsize=9, color=MUTED, va="top")

    scatter.set_title("a   Adjacent block spacing", fontsize=10, loc="left", weight="bold", pad=8)
    x_limit_cm = 100 * X_LIMIT_M
    y_limit_cm = 100 * Y_LIMIT_M
    scatter.add_patch(Rectangle((0, 0), x_limit_cm, y_limit_cm, color=SEAFOAM, alpha=0.25, linewidth=0))
    scatter.axvline(x_limit_cm, color=OCHRE, linestyle="--", linewidth=1.2, zorder=1)
    scatter.axhline(y_limit_cm, color=OCHRE, linestyle="--", linewidth=1.2, zorder=1)
    for success, label, color, marker in (
        (False, "Failed trial", CORAL, "^"), (True, "Successful trial", SEAFOAM, "o"),
    ):
        scatter.scatter(
            [x for x, _, outcome in points if outcome == success],
            [y for _, y, outcome in points if outcome == success],
            marker=marker, s=24, facecolor=color, edgecolor=INK, linewidth=0.45, label=label, zorder=2,
        )

    scatter.set_xlim(-0.6, max(50, max(x for x, _, _ in points) * 1.05))
    scatter.set_ylim(-0.6, max(40, max(y for _, y, _ in points) * 1.05))
    scatter.set_xlabel("Maximum along-row gap (cm)", labelpad=6)
    scatter.set_ylabel("Maximum across-row gap (cm)", labelpad=7)
    scatter.annotate("13 cm", (x_limit_cm, 0.97), xycoords=scatter.get_xaxis_transform(),
                     xytext=(4, -2), textcoords="offset points", va="top", fontsize=7.5, color=MUTED)
    scatter.annotate("3 cm", (0.02, y_limit_cm), xycoords=scatter.get_yaxis_transform(),
                     xytext=(1, 3), textcoords="offset points", va="bottom", fontsize=7.5, color=MUTED)
    scatter.grid(color=GRID, linewidth=0.65)
    scatter.legend(loc="upper right", bbox_to_anchor=(1, 0.86), frameon=False,
                   fontsize=7.5, handletextpad=0.25, borderaxespad=0.15)

    bars.set_title("b   Unmet criteria", fontsize=10, loc="left", weight="bold", pad=8)
    ordered = sorted(counts, key=counts.get, reverse=True)
    bars.barh(range(len(ordered)), [counts[name] for name in ordered], height=0.54,
              color=[OCHRE if name in ("x_gap", "y_alignment") else CORAL for name in ordered])
    bars.set_yticks(range(len(ordered)), [LABELS[name] for name in ordered])
    bars.set_ylim(len(ordered) - 0.45, -0.55)
    bars.set_xlim(0, total)
    bars.set_xlabel("Trials with unmet criterion", labelpad=6)
    bars.tick_params(axis="y", length=0, pad=6, labelsize=8)
    bars.grid(axis="x", color=GRID, linewidth=0.65)
    for row, name in enumerate(ordered):
        bars.annotate(str(counts[name]), (counts[name], row), xytext=(4, 0),
                      textcoords="offset points", ha="left", va="center", fontsize=8)

    for axis in (scatter, bars):
        axis.set_facecolor("none")
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    figure.text(0.045, 0.095, "Dashed lines mark strict upper limits. The shaded region meets both spacing criteria.",
                fontsize=7.5, color=MUTED)
    figure.text(0.045, 0.055, "Gaps use the large–medium and medium–small pairs. Unmet criteria can overlap within a trial.",
                fontsize=7.5, color=MUTED)
    return figure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=ROOT / "results" / "blocks_ranking_size.json")
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    args = parser.parse_args()

    report = json.loads(args.report.read_text(encoding="utf-8"))
    points, counts = terminal_diagnostics(report)
    args.output.mkdir(parents=True, exist_ok=True)
    save(plot_diagnostics(points, counts), args.output, "size_diagnostics")


if __name__ == "__main__":
    main()
