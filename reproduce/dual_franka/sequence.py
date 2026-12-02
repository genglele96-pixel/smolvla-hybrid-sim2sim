"""Simulator-independent RGB ranking supervisor."""
import cv2
import numpy as np

from .phase import RGB, ROW_X, ROW_Y, instruction


def visible_block_center(rgb, color_index, camera, height):
    channels = rgb.astype(np.int16)
    dominant = channels[:, :, color_index]
    others = np.max(np.delete(channels, color_index, axis=2), axis=2)
    mask = ((dominant > 95) & (dominant - others > 45)).astype(np.uint8)
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None
    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    if stats[largest, cv2.CC_STAT_AREA] < 15:
        return None
    extrinsic = camera.get_extrinsic_matrix().astype(float)
    rotation, translation = extrinsic[:, :3], extrinsic[:, 3]
    ray = rotation.T @ np.linalg.solve(camera.get_intrinsic_matrix(), [*centers[largest], 1.])
    origin = -rotation.T @ translation
    return origin + ray * ((height - origin[2]) / ray[2])


class RankingSequence:
    """Select the arm and switch language subtasks after a verified release."""

    def __init__(self, scene):
        self.scene = scene
        self.phase = 0
        self.side = None
        self.lift_observed = False
        self.events = []
        self.started = 0
        self.displaced = False

    def in_slot(self, phase):
        x, y, z = self.scene.objects[RGB[phase]].pose.p
        return abs(x - ROW_X[phase]) < .025 and abs(y - ROW_Y) < .018 and z < .79

    def set_phase(self, phase, step):
        self.phase = phase
        self.started = step
        self.lift_observed = False
        self.side = None

    def recovery_reason(self, step):
        if self.displaced:
            return 'previous_block_displaced'
        if step - self.started >= 112:
            return 'placement_timeout'
        if not self.lift_observed and step - self.started >= 64:
            return 'grasp_timeout'
        return None

    def track_lift(self):
        if self.scene.objects[RGB[self.phase]].pose.p[2] > .80:
            self.lift_observed = True

    def observe(self, rgb, state, step):
        # The scripted supervisor uses simulator poses to verify lift and placement.
        # Arm selection is made from the live head camera at the start of each subtask.
        displaced = next((i for i in range(self.phase) if not self.in_slot(i)), None)
        grip_open = min(state[7], state[15]) > .8
        if displaced is not None:
            self.events.append(dict(step=step, displaced_color=RGB[displaced]))
            self.set_phase(displaced, step)
            self.displaced = True
        elif self.lift_observed and grip_open and self.in_slot(self.phase) and self.phase < 2:
            self.events.append(dict(step=step, finished_color=RGB[self.phase], arm=self.side))
            # After restoring a displaced block, skip any previously placed blocks
            # whose current position still meets their slot tolerances.
            phase = next((i for i in range(self.phase + 1, 3) if not self.in_slot(i)), 2)
            self.set_phase(phase, step)
            self.displaced = False
        if self.side is None:
            point = visible_block_center(rgb, self.phase, self.scene.cameras['head_camera'], .765)
            if point is None:
                # The previous wrist may still occlude the next block in the head view.
                point = self.scene.objects[RGB[self.phase]].pose.p
            self.side = 'left' if point[0] < 0 else 'right'
        return instruction(self.phase, self.side)
