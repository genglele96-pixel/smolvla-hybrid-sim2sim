"""Dual Franka joint drives for the local SAPIEN compatibility evaluation."""
import numpy as np


def joint_profile(start, goal, dt):
    """Continuous time-optimal straight segment, zero endpoint speeds, unit velocity/acceleration caps.

    RoboTwin sends two joint waypoints to MPlib 0.2.1 TOPP at 250 Hz. Its SapienPlanner defaults to
    1 rad/s and 1 rad/s² per joint. Here the longest-moving joint determines the triangular or
    trapezoidal profile. The short segment case retains time for a gripper-only command.
    """
    delta = goal - start
    distance = float(np.max(np.abs(delta)))
    if distance < 1e-8:
        return np.tile(start, (50, 1)), np.zeros((50, len(start)))
    ramp = min(1.0, distance ** 0.5)
    cruise = max(0.0, distance - ramp * ramp) / ramp
    duration = 2 * ramp + cruise
    ts = np.linspace(0, duration, max(2, int(duration / dt)))
    speed = np.minimum(np.minimum(ts, duration - ts), ramp)
    travel = np.where(ts < ramp, 0.5 * ts ** 2,
                      np.where(ts <= ramp + cruise, 0.5 * ramp ** 2 + ramp * (ts - ramp),
                               distance - 0.5 * (duration - ts) ** 2))
    direction = delta / distance
    return start + np.outer(travel, direction), np.outer(speed, direction)


class LocalControl:
    def __init__(self, franka_scene, *, is_complete_fn):
        self.world = franka_scene
        self.arms = franka_scene.arms
        self.dt = float(franka_scene.scene.timestep)
        self.joints = [arm.get_active_joints() for arm in self.arms]
        expected = [f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1", "panda_finger_joint2"]
        for joints in self.joints:
            if [j.name for j in joints] != expected:
                raise ValueError("Franka articulation does not have the configured 7 arm and 2 finger joints")
        self.scale = np.asarray(franka_scene.robot_config["gripper_scale"], dtype=float)
        initial = franka_scene.state()
        self.commanded_grip = np.array([initial[7], initial[15]], dtype=float)
        self.finger_target = np.array([joints[7].drive_target[0] for joints in self.joints], dtype=float)
        self.substeps = 0
        self.success = False
        self.is_complete = is_complete_fn

    def read_state(self):
        # The model was trained with drive targets. Physical joint positions are monitored separately.
        state = np.asarray(self.world.state(), dtype=np.float32).copy()
        state[[7, 15]] = self.commanded_grip
        return state

    def real_joints(self):
        q = np.stack([a.get_qpos()[:7] for a in self.arms])
        if q.shape != (2, 7) or not np.isfinite(q).all():
            raise RuntimeError("Non-finite or incomplete simulated Franka joint positions")
        return q

    def step(self, action):
        if self.success:
            raise RuntimeError("Policy command received after terminal success")
        action = np.asarray(action, dtype=float)
        if action.shape != (16,) or not np.isfinite(action).all():
            raise ValueError("Expected a finite 16-dimensional joint command")
        # Mirror Base_Task.take_action(qpos): per-arm profiles with synchronized fractional progress.
        current = self.read_state().reshape(2, 8)
        goals = action.reshape(2, 8)
        profiles = [joint_profile(current[i, :7], goals[i, :7], self.dt) for i in range(2)]
        sizes = [len(pos) for pos, _ in profiles]
        grips = [np.linspace(current[i, 7], goals[i, 7], sizes[i] + 1)[1:].clip(0, 1) for i in range(2)]
        indices = [0, 0]
        lo, hi = self.scale
        while indices != sizes:
            for arm_idx, arm in enumerate(self.arms):
                i = indices[arm_idx]
                other = 1 - arm_idx
                if i < sizes[arm_idx] and i * sizes[other] <= indices[other] * sizes[arm_idx]:
                    position, velocity = profiles[arm_idx]
                    joints = self.joints[arm_idx]
                    for j, pos, vel in zip(joints, position[i], velocity[i]):
                        j.set_drive_target(float(pos))
                        j.set_drive_velocity_target(float(vel))
                    requested = float(grips[arm_idx][i])
                    previous = self.finger_target[arm_idx]
                    previous_open = min(1.0, max(0.0, (previous - lo) / (hi - lo)))
                    # Same opening slew limit, scale and mimic direction as Robot.set_gripper.
                    finger = lo + min(requested, previous_open + 0.1) * (hi - lo)
                    for joint in joints[7:]:
                        joint.set_drive_target(float(finger))
                        joint.set_drive_velocity_target(float((finger - previous) * 0.05))
                    self.finger_target[arm_idx] = finger
                    self.commanded_grip[arm_idx] = requested
                    indices[arm_idx] += 1
                arm.set_qf(arm.compute_passive_force(gravity=True, coriolis_and_centrifugal=True))
            self.world.scene.step()
            self.substeps += 1
            if self.is_complete():
                self.success = True
                break
        return self.success
