"""Vision-based grasp recovery for the local dual-Franka RGB experiment."""
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from .phase import RGB, ROW_X, ROW_Y
from .protocol import robotwin_root

TIP_OFFSET = .104
CLEARANCE_Z = .91


def find_cube(rgb, index, camera, top_height, *, require_full_contour=False):
    channels = rgb.astype(np.int16)
    primary = channels[:, :, index]
    other = np.max(np.delete(channels, index, axis=2), axis=2)
    mask = ((primary > 95) & (primary - other > 45)).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 25:
        return None
    if require_full_contour:
        x, y, w, h = cv2.boundingRect(contour)
        if min(x, y, rgb.shape[1] - x - w, rgb.shape[0] - y - h) < 2:
            return None
    pixels = cv2.boxPoints(cv2.minAreaRect(contour))
    view = camera.get_extrinsic_matrix().astype(float)
    rays = np.linalg.solve(camera.get_intrinsic_matrix(), np.c_[pixels, np.ones(len(pixels))].T)
    rotation = view[:, :3]
    origin = -rotation.T @ view[:, 3]
    rays = rotation.T @ rays
    points = origin + (rays * ((top_height-origin[2])/rays[2])).T
    side = points[1, :2] - points[0, :2]
    yaw = (np.arctan2(side[1], side[0]) + np.pi/4) % (np.pi/2) - np.pi/4
    return points[:, :2].mean(0), float(yaw)


def locate_block(scene, phase, height, widen, event):
    camera = scene.cameras['head_camera']
    detected = find_cube(scene.head_rgb(), phase, camera, height, require_full_contour=widen)
    if widen and detected is None:
        # A clipped silhouette gives a biased grasp centre. Capture an auxiliary
        # image at the same pose and restore the policy camera before physics resumes.
        original_fovy = camera.fovy
        try:
            camera.set_fovy(np.deg2rad(65.), True)
            detected = find_cube(scene.head_rgb(), phase, camera, height, require_full_contour=True)
            event['wide_view_used'] = True
        finally:
            camera.set_fovy(original_fovy, True)
    if widen and detected is not None:
        event['detected_xy_m'] = detected[0].tolist()
    return detected


class PandaKinematics:
    def __init__(self, arm):
        from transforms3d.euler import euler2mat
        self.root = arm.get_root_pose().to_transformation_matrix().astype(float)
        self.lower, self.upper = arm.get_qlimits()[:7].astype(float).T
        urdf = ET.parse(robotwin_root() / 'assets/embodiments/franka-panda/panda.urdf').getroot()
        self.joint_origins = []
        for name in [*(f'panda_joint{i}' for i in range(1,9)), 'panda_hand_joint']:
            origin = urdf.find(f"joint[@name='{name}']/origin")
            transform = np.eye(4)
            transform[:3, :3] = euler2mat(*map(float, origin.get('rpy').split()))
            transform[:3, 3] = np.fromstring(origin.get('xyz'), sep=' ')
            self.joint_origins.append(transform)

    def forward(self, q):
        transform = self.root.copy()
        positions, axes = [], []
        for joint, angle in zip(self.joint_origins, q):
            transform = transform @ joint
            positions.append(transform[:3, 3].copy())
            axes.append(transform[:3, 2].copy())
            c, s = np.cos(angle), np.sin(angle)
            transform[:3, :3] = transform[:3, :3] @ [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        transform = transform @ self.joint_origins[7] @ self.joint_origins[8]
        position = transform[:3, 3] + TIP_OFFSET * transform[:3, 2]
        jacobian = np.vstack((np.cross(axes, position - positions).T, np.asarray(axes).T))
        return position, transform[:3, :3], jacobian

    def solve(self, position, rotation, q):
        q = q.copy()
        for _ in range(140):
            xyz, current, jacobian = self.forward(q)
            translation = position - xyz
            angular = .5 * np.cross(current.T, rotation.T).sum(0)
            if np.linalg.norm(translation) < .001 and np.linalg.norm(angular) < .02:
                return q
            error = np.r_[translation, angular]
            change = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + .001 * np.eye(6), error)
            q = np.clip(q + np.clip(change, -.12, .12), self.lower, self.upper)
        raise ValueError('Panda IK did not converge at the requested waypoint')


def downward(yaw):
    s,c = np.sin(yaw),np.cos(yaw)
    return np.array([[-s,c,0], [c,s,0], [0,0,-1]])


def grasp_motion(kinematics, q, source, goal, height, yaw, *, release_height=None):
    """Plan pregrasp, grasp, lift, place, and retreat in Cartesian space."""
    motion = []
    for angle in (yaw, yaw+np.pi/2, yaw-np.pi/2):
        rotation = downward(angle)
        try:
            above = np.r_[source, CLEARANCE_Z]
            trial = kinematics.solve(above, rotation, q)
            motion.append((np.linalg.norm(trial-q), rotation, trial))
        except ValueError:
            continue
    for _, rotation, above in sorted(motion, key=lambda candidate: candidate[0]):
        try:
            result = [(above, 1.)]
            q = above
            start = np.r_[source, CLEARANCE_Z]
            def move(end, grip):
                nonlocal start, q
                count = max(1, int(np.ceil(np.linalg.norm(end-start)/.025)))
                for waypoint in np.linspace(start, end, count+1)[1:]:
                    q = kinematics.solve(waypoint, rotation, q)
                    result.append((q, grip))
                start = end

            move(np.r_[source,height], 1.)
            result.append((q,0.))
            move(np.r_[source,CLEARANCE_Z], 0.)
            move(np.r_[goal,CLEARANCE_Z], 0.)
            move(np.r_[goal, height+.004 if release_height is None else release_height], 0.)
            result.append((q,1.))
            move(np.r_[goal,CLEARANCE_Z], 1.)
            return result
        except ValueError:
            continue
    raise ValueError('No reachable sequence of RGB pick and place waypoints')


def visual_recovery(scene, state, phase, active_arm, *, widen=False, event=None):
    """Generate candidates from a fresh RGB image. Physics still executes all motion."""
    half = scene.variants[RGB[phase]]['half_size_m']
    home = np.asarray(scene.robot_config['homestate'], dtype=float)
    current = np.asarray(state).reshape(2,8).copy()
    # Retract the two arms in turn to reveal the block and clear the transfer path.
    for index in (active_arm, 1-active_arm):
        current[index,:7] = home[index]
        current[index,7] = 1.
        yield current.ravel().copy()
    detected = locate_block(scene, phase, .74+2*half, widen, event if event is not None else {})
    if detected is None:
        raise ValueError(f'Cannot see the {RGB[phase]} block after retracting')
    source, yaw = detected
    preferred = int(source[0] >= 0)
    goal = (ROW_X[phase], ROW_Y)
    for arm in (preferred, 1-preferred):
        planner = PandaKinematics(scene.arms[arm])
        try:
            motion = grasp_motion(planner, home[arm], source, goal, .74+half, yaw)
        except ValueError:
            continue
        break
    else:
        raise ValueError(f'Neither Panda can reach all waypoints for the {RGB[phase]} block')
    for target, grip in motion:
        current[arm,:7] = target
        current[arm,7] = grip
        yield current.ravel().copy()
    current[arm,:7] = home[arm]
    yield current.ravel().copy()
