"""Shared scoring for the RGB block-ranking task."""
import numpy as np

MAX_X_GAP_M = .13
MAX_Y_GAP_M = .03


def unmet_conditions(positions, left_open, right_open):
    gaps = np.diff(np.asarray(positions)[:, :2], axis=0)
    checks = (
        ('wrong_rgb_order', np.all(gaps[:, 0] > 0)),
        ('blocks_too_far_apart', np.all(np.abs(gaps[:, 0]) < MAX_X_GAP_M)),
        ('blocks_not_aligned', np.all(np.abs(gaps[:, 1]) < MAX_Y_GAP_M)),
        ('left_gripper_not_open', left_open),
        ('right_gripper_not_open', right_open),
    )
    return [name for name, passed in checks if not passed]
