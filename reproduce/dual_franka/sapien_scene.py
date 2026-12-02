"""Native SAPIEN rasterized scene for the dual-Franka, clean block-task compatibility runs."""
import os
from pathlib import Path
import sys

from .protocol import robotwin_root
if sys.platform == 'win32':
    # The Windows wheel is installed in a dedicated directory shared with WSL.
    wheel_override = os.getenv('ROBOTWIN_SAPIEN_PACKAGES')
    if wheel_override:
        wheel_dir = Path(wheel_override)
        sys.path.insert(0, str(wheel_dir))
        _dlls = [os.add_dll_directory(str(p)) for p in (wheel_dir/'sapien', wheel_dir/'numpy.libs',
                                                         Path(sys.prefix)/'Library/bin') if p.is_dir()]
import numpy as np
import sapien
import sapien.core as sim
import yaml

CAMERAS = ('head_camera', 'left_camera', 'right_camera')


def config(path):
    with (robotwin_root() / path).open(encoding='utf-8') as f:
        return yaml.safe_load(f)


def add_box(scene, name, pose, half_size, color):
    builder = scene.create_actor_builder()
    builder.add_box_collision(half_size=half_size, material=scene.default_physical_material)
    builder.add_box_visual(half_size=half_size, material=color)
    builder.set_initial_pose(pose)
    return builder.build_static(name=name)


class FrankaScene:
    settle_steps = 250

    def __init__(self, seed):
        self.seed = int(seed)
        # The base task uses a legacy RandomState. Compatibility seeds select layouts
        # within the original task bounds; they do not identify expert-screened benchmark trials.
        self.rng = np.random.RandomState(self.seed)
        self.arm_spacing = .8
        self.camera_type = 'D435'
        self.robot_config = config('assets/embodiments/franka-panda/config.yml')
        self.engine = sim.Engine()
        self.renderer = sim.SapienRenderer()
        self.engine.set_renderer(self.renderer)
        sapien.render.set_camera_shader_dir('default')
        self.scene = self.engine.create_scene(sim.SceneConfig())
        self.scene.set_timestep(1 / 250)
        self.scene.default_physical_material = self.scene.create_physical_material(0.5, 0.5, 0)
        self.scene.add_ground(0)
        self.scene.set_ambient_light([0.5]*3)
        self.scene.add_directional_light([0, 0.5, -1], [0.5]*3, shadow=True)
        for light in [[1, 0, 1.8], [-1, 0, 1.8]]:
            self.scene.add_point_light(light, [1]*3, shadow=True)
        # Clean table geometry and wall from Base_Task.create_table_and_wall and create_table.
        add_box(self.scene, 'wall', sim.Pose([0, 1, 1.5]), [3, .6, 1.5], [1, .9, .9])
        add_box(self.scene, 'table', sim.Pose([0, 0, .715]), [.6, .35, .025], [1]*3)
        for x in [-.55, .55]:
            for y in [-.3, .3]:
                add_box(self.scene, 'table_leg', sim.Pose([x, y, .368]), [.025, .025, .368], [1]*3)
        self.arms = [self.add_arm(i) for i in range(2)]
        self.cameras = self.add_cameras()
        self.objects, self.object_meta, self.variants = {}, {}, {}
        self.load_task_objects()
        self.settle_objects()
        self.mount_cameras()

    def settle_objects(self):
        # Settle real dynamic bodies before the first camera observation. Hold the arms at home.
        for _ in range(self.settle_steps):
            for arm in self.arms:
                arm.set_qf(arm.compute_passive_force(gravity=True, coriolis_and_centrifugal=True))
            self.scene.step()

    def load_task_objects(self):
        raise NotImplementedError

    def add_arm(self, index):
        robot = self.robot_config
        loader = self.scene.create_urdf_loader()
        loader.fix_root_link = True
        urdf = robotwin_root() / 'assets/embodiments/franka-panda' / robot['urdf_path']
        arm = loader.load(str(urdf))
        root = np.array(robot['robot_pose'][index], dtype=np.float64)
        root[0] += (index - .5) * self.arm_spacing
        arm.set_root_pose(sim.Pose(root[:3], root[3:]))
        joints = arm.get_active_joints()
        names = [j.name for j in joints]
        arm_names = robot['arm_joints_name'][index]
        hand = robot['gripper_name'][index]
        if names != arm_names + [hand['base'], hand['mimic'][0][0]]:
            raise ValueError(f'Unexpected URDF joint order: {names}')
        positions = list(robot['homestate'][index])
        opening = float(robot['gripper_scale'][1])
        limits = arm.get_qlimits()
        arm.set_qpos(np.clip(positions + [opening]*2, limits[:, 0], limits[:, 1]))
        for j, target in zip(joints, positions + [opening]*2):
            j.set_drive_properties(stiffness=robot['joint_stiffness'], damping=robot['joint_damping'])
            j.set_drive_target(target)
        return arm

    def add_cameras(self):
        settings = config('env_cfg/task_config/_camera_config.yml')
        cameras = {}
        for name in CAMERAS:
            c = settings[self.camera_type]
            cameras[name] = self.scene.add_camera(name, c['w'], c['h'], np.deg2rad(c['fovy']), .1, 100)
        head = next(c for c in self.robot_config['static_camera_list'] if c['name'] == 'head_camera')
        forward = np.array(head['forward']) / np.linalg.norm(head['forward'])
        left = np.array(head['left']) / np.linalg.norm(head['left'])
        mat = np.eye(4)
        mat[:3,:3] = np.stack([forward, left, np.cross(forward, left)], axis=1)
        mat[:3,3] = head['position']
        cameras['head_camera'].entity.set_pose(sim.Pose(mat))
        return cameras

    def state(self):
        state = []
        lo, hi = self.robot_config['gripper_scale']
        for arm in self.arms:
            joints = arm.get_active_joints()
            state.extend(float(j.drive_target[0]) for j in joints[:7])
            state.append(float(np.clip((joints[7].drive_target[0] - lo)/(hi-lo), 0, 1)))
        return np.asarray(state, dtype=np.float32)

    def mount_cameras(self):
        for wrist, arm in zip(CAMERAS[1:], self.arms):
            self.cameras[wrist].entity.set_pose(arm.find_link_by_name('camera').pose)
        self.scene.update_render()

    def _capture(self, names):
        self.mount_cameras()
        result = {}
        for name in names:
            camera = self.cameras[name]
            camera.take_picture()
            rgb = camera.get_picture('Color')[:, :, :3]
            if rgb.shape != (240, 320, 3) or not np.isfinite(rgb).all():
                raise RuntimeError(f'Invalid {name} RGB output: {rgb.shape}')
            result[name] = np.ascontiguousarray((rgb*255).clip(0,255).astype('uint8'))
        return result

    def rgb(self):
        return self._capture(CAMERAS)

    def head_rgb(self):
        return self._capture(CAMERAS[:1])['head_camera']

    def overview_rgb(self):
        # Operator-only wide view. The policy always gets precisely the three configured cameras.
        if 'overview' not in self.cameras:
            camera = self.scene.add_camera('overview', 320, 240, np.deg2rad(48), .1, 100)
            eye = np.array([.12, -1.70, 1.85])
            forward = np.array([0, -.28, .95]) - eye
            forward /= np.linalg.norm(forward)
            left = np.cross([0, 0, 1], forward)
            left /= np.linalg.norm(left)
            transform = np.eye(4)
            transform[:3, :3] = np.stack([forward, left, np.cross(forward, left)], axis=1)
            transform[:3, 3] = eye
            camera.entity.set_pose(sim.Pose(transform))
            self.cameras['overview'] = camera
        return self._capture(['overview'])['overview']
