"""Build six rollout montages from the archived representative MP4s.

Install analysis/requirements.txt and make FFmpeg available on PATH.
Frame zero is the reset observation. Each subsequent frame is one control step.
"""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt


MEDIA = Path(__file__).resolve().parents[1] / "media"
INK = "#202A34"
MUTED = "#485762"
BORDER = "#B3BDC6"

# Crops use (left, top, width, height) coordinates in the original video.
ROBOTWIN_OVERVIEW = (28, 58, 262, 184)
MANISKILL_STACK_OVERVIEW = (0, 38, 256, 192)
MANISKILL_PICK_OVERVIEW = (12, 40, 232, 174)
TERMINAL_INSETS = {
    "two-robot-stack-cube": (75, 354, 134, 134),  # Left wrist
    "two-robot-pick-cube": (314, 321, 168, 168),  # Right wrist
}

GALLERIES = {
    "stack-blocks-two": (ROBOTWIN_OVERVIEW, (
        (0, "Initial layout"),
        (81, "Left arm lifts red cube"),
        (108, "Red base placed"),
        (157, "Right arm moves over table"),
        (190, "Right arm lifts green cube"),
        (201, "Green stacked on red"),
    )),
    "blocks-ranking-size": (ROBOTWIN_OVERVIEW, (
        (0, "Initial layout"),
        (87, "Large block lifted"),
        (98, "Large block placed"),
        (178, "Medium block lifted"),
        (280, "Small block lifted"),
        (294, "Largest to smallest"),
    )),
    "two-robot-stack-cube": (MANISKILL_STACK_OVERVIEW, (
        (0, "Initial layout"),
        (27, "Right arm lifts green cube"),
        (50, "Green cube in target region"),
        (65, "Left arm descends to blue cube"),
        (81, "Blue cube above green"),
        (89, "Blue cube released"),
    )),
    "two-robot-pick-cube": (MANISKILL_PICK_OVERVIEW, (
        (0, "Initial layout"),
        (26, "Left arm lifts red cube"),
        (48, "Red cube on transfer surface"),
        (57, "Right arm approaches cube"),
        (72, "Right arm lifts red cube"),
        (81, "Right arm holds cube at goal"),
    )),
    "select-fruit": ((0, 0, 224, 224), (
        (0, "Initial layout"),
        (45, "Gripper descends to banana"),
        (62, "Banana lifted"),
        (74, "Banana carried toward plate"),
        (91, "Banana above plate"),
        (98, "Containment criterion met"),
    )),
    "blocks-ranking-rgb": ((32, 79, 256, 155), (
        (0, "Initial layout"),
        (82, "Red block lifted"),
        (103, "Red block placed"),
        (184, "Green block lifted"),
        (285, "Blue block lifted"),
        (299, "Red–green–blue row aligned"),
    )),
}


def read_frames(video, steps):
    selector = "+".join(f"eq(n\\,{step})" for step in steps)
    with TemporaryDirectory() as directory:
        subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video),
             "-vf", f"select={selector}", "-fps_mode", "passthrough", "-threads", "1",
             str(Path(directory) / "%02d.png")],
            check=True,
        )
        paths = sorted(Path(directory).glob("*.png"))
        if len(paths) != len(steps):
            raise ValueError(f"{video} yielded {len(paths)} of {len(steps)} requested frames")
        return [plt.imread(path) for path in paths]


def show_crop(ax, frame, crop):
    left, top, width, height = crop
    ax.imshow(frame[top:top + height, left:left + width])
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color(BORDER)


def plot_gallery(name, crop, panels):
    frames = read_frames(MEDIA / "videos" / f"{name}.mp4", [step for step, _ in panels])
    figure_width = 8.4
    panel_width = 2.62
    panel_height = panel_width * crop[3] / crop[2]
    row_height = panel_height + 0.49
    figure_height = 2 * row_height + 0.17
    fig = plt.figure(figsize=(figure_width, figure_height), facecolor="white")

    for index, (frame, (step, label)) in enumerate(zip(frames, panels, strict=True)):
        row, column = divmod(index, 3)
        left = (0.12 + column * 2.77) / figure_width
        bottom = (0.20 + (1 - row) * row_height) / figure_height
        ax = fig.add_axes([left, bottom, panel_width / figure_width, panel_height / figure_height])
        show_crop(ax, frame, crop)
        fig.text(left, bottom + (panel_height + 0.21) / figure_height,
                 label, fontsize=10, weight="bold", color=INK, va="bottom")
        fig.text(left, bottom + (panel_height + 0.04) / figure_height,
                 f"{chr(65 + index)}  |  Step {step}", fontsize=8.5, color=MUTED, va="bottom")

        if index == len(panels) - 1 and name in TERMINAL_INSETS:
            # The overview gripper partially occludes the cube at the last step.
            inset_width = 0.66
            inset_left = left + (panel_width - inset_width - 0.05) / figure_width
            inset_bottom = bottom + 0.05 / figure_height
            inset = fig.add_axes([inset_left, inset_bottom,
                                  inset_width / figure_width, inset_width / figure_height])
            show_crop(inset, frame, TERMINAL_INSETS[name])

    fig.savefig(MEDIA / "frames" / f"{name}.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    (MEDIA / "frames").mkdir(exist_ok=True)
    for gallery, (camera_crop, milestones) in GALLERIES.items():
        plot_gallery(gallery, camera_crop, milestones)
