"""Free-body MuJoCo counterpart of the RoboTwin dual-Panda RGB ranking scene."""
from copy import deepcopy
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from .phase import RGB, ROW_X, ROW_Y
from .protocol import robotwin_root
from .rgb_goal import unmet_conditions
from .visual_grasp import find_cube, grasp_motion

SIDES = ('left', 'right')
NAMES = ('head_camera', 'left_camera', 'right_camera')
# OpenGL camera right, up, backward expressed in SAPIEN camera FLU axes.
GL_IN_FLU = np.array([[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])


def nums(rows):
    return ' '.join(f'{float(x):.12g}' for x in np.asarray(rows).ravel())


def wrist_pose(urdf):
    tf = np.eye(4)
    for name in ('hand_to_camera_mount', 'camera_joint'):
        origin = urdf.find(f".//joint[@name='{name}']/origin")
        local = np.eye(4)
        local[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy'), sep=' ')).as_matrix()
        local[:3, 3] = np.fromstring(origin.get('xyz'), sep=' ')
        tf = tf @ local
    return tf[:3, 3], tf[:3, :3] @ GL_IN_FLU


def model_xml(variants, config, panda_path):
    tree = ET.parse(panda_path)
    root = tree.getroot()
    root.find('compiler').set('meshdir', str(panda_path.parent/'assets'))
    root.find('option').set('timestep', '0.002')
    world = root.find('worldbody')
    arm = world.find('body')
    for child in list(world):
        world.remove(child)
    actuators = root.find('actuator')
    original_actuators = list(actuators)
    for child in original_actuators:
        actuators.remove(child)
    urdf = ET.parse((robotwin_root() / 'assets/embodiments/franka-panda') / 'panda.urdf')
    wrist_pos, wrist_rot = wrist_pose(urdf)
    for i, side in enumerate(SIDES):
        robot = deepcopy(arm)
        # Keep fingertip contact compliance small relative to the 3–5 cm cubes.
        for geom in robot.iter('geom'):
            if geom.get('name', '').startswith('finger') and 'collision' in geom.get('name', ''):
                geom.set('solimp', '.97 .995 .0005')
                geom.set('solref', '.004 1')
        hand = robot.find(".//body[@name='hand']")
        for parent in robot.iter('body'):
            for tag in ('camera', 'light', 'site'):
                for el in parent.findall(tag):
                    parent.remove(el)
        ET.SubElement(hand, 'site', name='tcp', pos='0 0 .104', size='.001', group='4')
        for element in robot.iter():
            if element.tag == 'body':
                element.set('gravcomp', '1')
            if element.tag == 'joint' and element.get('name','').startswith('joint'):
                idx = int(element.get('name')[5:])
                limit = urdf.find(f".//joint[@name='panda_joint{idx}']/limit")
                element.set('range', f"{limit.get('lower')} {limit.get('upper')}")
            if element.get('name'):
                element.set('name', side+'_'+element.get('name'))
        ET.SubElement(hand, 'camera', name=side+'_camera', pos=nums(wrist_pos),
                      xyaxes=nums(wrist_rot[:, :2].T), fovy='37')
        orig = config['robot_pose'][i]
        robot.set('pos', nums([orig[0]+(.8*i-.4),*orig[1:3]]))
        robot.set('quat', nums(orig[3:]))
        world.append(robot)
        for old in original_actuators:
            new = deepcopy(old)
            for key in ('name','joint'):
                new.set(key, side+'_'+old.get(key))
            actuators.append(new)
    visual = root.find('visual')
    if visual is None:
        visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'quality', offsamples='1', shadowsize='256')
    ET.SubElement(world, 'light', pos='0 -.3 3', dir='0 0 -1', directional='true',
                  castshadow='false', ambient='.55 .55 .55', diffuse='.65 .65 .65')
    ET.SubElement(world, 'geom', name='table', type='box', size='.63 .46 .03', pos='0 0 .71',
                  rgba='.88 .88 .88 1', friction='.8 .005 .0001')
    ET.SubElement(world, 'geom', name='floor', type='plane', size='3 3 .01', rgba='.64 .63 .62 1')
    head = next(c for c in config['static_camera_list'] if c['name']=='head_camera')
    fwd, left = np.asarray(head['forward']), np.asarray(head['left'])
    ET.SubElement(world, 'camera', name='head_camera', pos=nums(head['position']),
                  xyaxes=nums([-left,np.cross(fwd,left)]), fovy='37')
    ET.SubElement(world, 'camera', name='overview', pos='.05 -1.8 1.96', xyaxes='1 0 0 0 .58 .815', fovy='48')
    for color, rgba in zip(RGB, np.eye(3)):
        spec = variants[color]
        body = ET.SubElement(world, 'body', name=color, pos=nums(spec['spawn_xyz']),
                             euler=nums([0,0,spec['yaw_rad']]))
        ET.SubElement(body, 'freejoint', name=color+'_free')
        ET.SubElement(body, 'geom', name=color+'_cube', type='box',
                      size=nums([spec['half_size_m']]*3), mass='.01', rgba=nums([*rgba,1.]),
                      friction='.8 .005 .0001', solimp='.97 .995 .0005', solref='.004 1')
    return ET.tostring(root, encoding='unicode')


class Camera:
    def __init__(self, scene, name):
        self.scene = scene
        self.id = scene.m.camera(name).id

    @property
    def fovy(self):
        return np.deg2rad(self.scene.m.cam_fovy[self.id])

    def set_fovy(self, angle, compute_x):
        self.scene.m.cam_fovy[self.id] = np.rad2deg(angle)

    def get_extrinsic_matrix(self):
        d = self.scene.d
        rotation = np.diag([1.,-1.,-1.]) @ d.cam_xmat[self.id].reshape(3,3).T
        return np.column_stack([rotation, -rotation @ d.cam_xpos[self.id]])

    def get_intrinsic_matrix(self):
        focal = 120. / np.tan(self.fovy/2)
        return np.array([[focal,0.,159.5],[0.,focal,119.5],[0.,0.,1.]])


class ArmIK:
    """Damped least squares at the actual Panda fingertip midpoint using MuJoCo FK."""
    def __init__(self, scene, side):
        self.m = scene.m
        self.work = mujoco.MjData(self.m)
        self.work.qpos[:] = scene.d.qpos
        self.sid = self.m.site(side+'_tcp').id
        ids = [self.m.joint(f'{side}_joint{i}').id for i in range(1,8)]
        self.pos = self.m.jnt_qposadr[ids]
        self.vel = self.m.jnt_dofadr[ids]
        self.lo, self.hi = self.m.jnt_range[ids].T

    def solve(self, position, rotation, q):
        q = q.copy()
        jp = np.zeros((3,self.m.nv)); jr = np.zeros_like(jp)
        for _ in range(140):
            self.work.qpos[self.pos] = q
            mujoco.mj_kinematics(self.m, self.work)
            mujoco.mj_comPos(self.m, self.work)
            current = self.work.site_xmat[self.sid].reshape(3,3)
            xyz = position-self.work.site_xpos[self.sid]
            angular = .5*np.cross(current.T, rotation.T).sum(0)
            if np.linalg.norm(xyz) < .001 and np.linalg.norm(angular) < .02:
                return q
            mujoco.mj_jacSite(self.m,self.work,jp,jr,self.sid)
            jac = np.vstack([jp[:,self.vel], jr[:,self.vel]])
            dq = jac.T@np.linalg.solve(jac@jac.T+.001*np.eye(6),np.r_[xyz,angular])
            q = np.clip(q+np.clip(dq,-.12,.12),self.lo,self.hi)
        raise ValueError('Unreachable IK waypoint')


class Scene:
    def __init__(self, variants, panda_path):
        self.variants = variants
        config = yaml.safe_load(((robotwin_root() / 'assets/embodiments/franka-panda') / 'config.yml').read_text())
        self.home = np.array(config['homestate'])
        self.m = mujoco.MjModel.from_xml_string(model_xml(variants,config,panda_path))
        self.d = mujoco.MjData(self.m)
        self.target = np.column_stack([self.home,np.ones(2)])
        self.qids = []
        self.aids = []
        for side, start in zip(SIDES,self.home):
            joints = [self.m.joint(f'{side}_joint{i}').id for i in range(1,8)]
            joints += [self.m.joint(f'{side}_finger_joint{i}').id for i in (1,2)]
            ids = self.m.jnt_qposadr[joints]
            self.qids.append(ids)
            acts = [self.m.actuator(f'{side}_actuator{i}').id for i in range(1,8)]
            acts += [self.m.actuator(f'{side}_gripper_finger_joint{i}').id for i in (1,2)]
            self.aids.append(acts)
            self.d.qpos[ids] = np.r_[start,.04,.04]
            self.d.ctrl[acts] = np.r_[start,.04,.04]
        mujoco.mj_forward(self.m,self.d)
        mujoco.mj_step(self.m,self.d,nstep=160)
        self.renderer = mujoco.Renderer(self.m,240,320)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        self.cameras = {name:Camera(self,name) for name in NAMES}
        self.objects = {name:SimpleNamespace(pose=SimpleNamespace(p=self.d.body(name).xpos)) for name in RGB}
        self.substeps = 0

    def render(self, name):
        self.renderer.update_scene(self.d,camera=name)
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        return self.renderer.render()

    def head_rgb(self):
        return self.render('head_camera')

    def overview_rgb(self):
        return self.render('overview')

    def images(self):
        return {name:self.render(name) for name in NAMES}

    def state(self):
        # RoboTwin's policy uses arm joint drive targets, and normalized jaw commands.
        return self.target.ravel().copy()

    def step(self, action):
        action = np.asarray(action).reshape(2,8)
        if not np.isfinite(action).all():
            raise ValueError('Invalid joint targets')
        delta = float(np.max(np.abs(self.target[:,:7]-action[:,:7])))
        # Smooth joint targets at <= 1.5 rad/s, with closed-gripper holding time.
        count = max(4, int(np.ceil(delta/.045)))
        start = self.target.copy()
        for frac in np.linspace(1/count,1,count):
            target = start + frac*(action-start)
            for i,ids in enumerate(self.aids):
                grip = np.clip(target[i,7],0.,1.)*.04
                self.d.ctrl[ids] = np.r_[target[i,:7],grip,grip]
            mujoco.mj_step(self.m,self.d,nstep=15)
        self.substeps += 15*count
        self.target[:] = action
        if not np.isfinite(self.d.qpos).all():
            raise RuntimeError('Invalid MuJoCo configuration')

    def terminal(self):
        xyz = np.array([self.objects[name].pose.p for name in RGB])
        grips = self.target[:,7]
        return dict(block_centers_xyz_m=dict(zip(RGB,xyz.tolist())),
                    gripper_commands=grips.tolist(),unmet_conditions=unmet_conditions(xyz,*list(grips>.8)))

    def recovery(self, phase, active_arm, event):
        color=RGB[phase]
        half=self.variants[color]['half_size_m']
        current=self.target.copy()
        for arm in (active_arm,1-active_arm):
            current[arm]=np.r_[self.home[arm],1.]
            yield current.ravel().copy()
        camera=self.cameras['head_camera']
        hit=None
        base_fov=camera.fovy
        try:
            for fovy in (base_fov,np.deg2rad(65.)):
                camera.set_fovy(fovy, True)
                rgb=self.head_rgb()
                # Isolate the top face illuminated by the overhead key light.
                # Backprojecting the vertical side into the top plane biases the centre.
                primary=rgb[:,:,phase].astype(float)
                contrast=primary-np.max(np.delete(rgb,phase,axis=2),axis=2)
                pixels=primary[contrast>45]
                if pixels.size:
                    floor=np.percentile(pixels,95)-8
                    top=np.where((primary>=floor)[:,:,None],rgb,0).astype(np.uint8)
                    hit=find_cube(top,phase,camera,.74+2*half,require_full_contour=True)
                if hit is not None:
                    event['wide_view_used']=bool(fovy>base_fov)
                    event['detected_xy_m']=hit[0].tolist()
                    break
        finally:
            camera.set_fovy(base_fov,True)
        if hit is None:
            raise ValueError(f'Cannot see {color} after retracting')
        source,yaw=hit
        preferred=int(source[0]>=0)
        for arm in (preferred,1-preferred):
            ik=ArmIK(self,SIDES[arm])
            try:
                motion=grasp_motion(ik,self.d.qpos[self.qids[arm][:7]],source,(ROW_X[phase],ROW_Y),.74+half,yaw)
            except ValueError:
                continue
            break
        else:
            raise ValueError('Neither Panda can reach all waypoints')
        event['arm']=SIDES[arm]
        for target,grip in motion:
            current[arm]=np.r_[target,grip]
            yield current.ravel().copy()
        current[arm,:7]=self.home[arm]
        yield current.ravel().copy()
