"""Closed-loop transfer of the RGB-ranking LoRA to two RoboTwin clean block tasks."""
import argparse
from collections import Counter
import io
import json
from pathlib import Path
import subprocess
import sys
import urllib.error
import urllib.request

from dual_franka.sapien_scene import FrankaScene, sim, sapien
from dual_franka.sapien_control import LocalControl
from dual_franka.protocol import ADAPTER_SHA256, ENDPOINT, robotwin_root
from dual_franka.visual_grasp import PandaKinematics, grasp_motion, locate_block
from recording import checked_images, draw_frame, encoder, encoder_paths, exclusive_run, save, verify_video
import cv2
import numpy as np
import yaml

STACK = 'stack_blocks_two'
SIZE = 'blocks_ranking_size'
SURFACE = .74


class BlockScene(FrankaScene):
    settle_steps = 2500

    def add_arm(self, index):
        arm = super().add_arm(index)
        for link in arm.get_links():
            link.mass = 1.0
        return arm

    def __init__(self, task, seed):
        self.task = task
        self.labels = ('red', 'green') if task == STACK else ('large', 'medium', 'small')
        super().__init__(seed)

    def load_task_objects(self):
        rng = self.rng
        rng.uniform(0, 0)
        rng.randn(3)
        rng.uniform(0, 0)
        if self.task == STACK:
            colors, halves, exclusion = np.eye(3)[:2], [.025, .025], .0225
        else:
            colors = rng.random_sample((3, 3))
            halves = [rng.uniform(lo, hi) for lo, hi in ((.03,.033), (.024,.027), (.018,.021))]
            exclusion = .01
        while True:
            positions, yaws = [], []
            for half in halves:
                while True:
                    x, y = rng.uniform(-.28,.28), rng.uniform(-.08,.05)
                    if abs(x) < .15 and y > 0:
                        y = rng.uniform(-.08,0)
                    z = rng.uniform(.741+half,.741+half)
                    rng.uniform(0,0,2)
                    yaw = rng.uniform(-.75,.75)
                    xyz = np.array([x,y,z], dtype=np.float32)
                    if abs(x) >= .05 and x*x+(y+.1)**2 >= exclusion and all(np.linalg.norm(xyz[:2]-a[:2]) >= .1 for a in positions):
                        positions.append(xyz)
                        yaws.append(yaw)
                        break
            gaps = np.diff(np.array(positions)[:,:2],axis=0)
            if self.task == STACK or not (np.all(gaps[:,0]>0) and np.all(abs(gaps)<[.12,.03])):
                break
        for label, color, half, pos, yaw in zip(self.labels,colors,halves,positions,yaws):
            builder = self.scene.create_actor_builder()
            builder.add_box_collision(half_size=[half]*3, material=self.scene.default_physical_material)
            builder.add_box_visual(half_size=[half]*3, material=sapien.render.RenderMaterial(base_color=[*color,1.]))
            builder.set_initial_pose(sim.Pose(pos,[np.cos(yaw/2),0,0,np.sin(yaw/2)]))
            block = builder.build(name=label)
            block.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent).mass=.01
            self.objects[label] = block
            self.variants[label] = dict(initial_xyz=pos.tolist(),color=color.tolist(),half_size_m=float(half),yaw=float(yaw))

    def positions(self):
        return np.array([self.objects[k].pose.p for k in self.labels])

    def failures(self, grip):
        pos = self.positions()
        if self.task == STACK:
            error = abs(pos[1] - pos[0] - [0.,0.,.05])
            checks = [('stack_xy',np.all(error[:2]<.025)), ('stack_height',error[2]<.012)]
        else:
            gaps = np.diff(pos[:,:2],axis=0)
            checks = [('size_order',np.all(gaps[:,0]>0)),('x_gap',np.all(abs(gaps[:,0])<.13)),('y_alignment',np.all(abs(gaps[:,1])<.03))]
        checks += [('left_gripper_open',grip[0]>.8),('right_gripper_open',grip[1]>.8)]
        return [key for key, passed in checks if not passed]

    def goal(self, idx):
        if self.task == STACK:
            return self.positions()[0,:2] if idx else np.array([0.,-.13])
        return np.array([(-.095,.015,.085)[idx],-.15])

    def next_block(self):
        # Phase supervision has simulator object poses, as in the RGB pilot.
        for i, pos in enumerate(self.positions()):
            xy_error = abs(pos[:2]-self.goal(i))
            if self.task == STACK and i == 1:
                return i
            if xy_error[0] > .027 or xy_error[1] > .019 or pos[2] > .785:
                return i
        return len(self.labels)-1


def project_quad(pixels, camera, height):
    view = camera.get_extrinsic_matrix().astype(float)
    origin = -view[:,:3].T @ view[:,3]
    rays = view[:,:3].T @ np.linalg.solve(camera.get_intrinsic_matrix(), np.c_[pixels,np.ones(len(pixels))].T)
    return (origin+(rays*((height-origin[2])/rays[2])).T)[:,:2]


def measure_blocks(scene):
    # Rectify colored silhouettes onto the support plane and rank physical widths.
    camera = scene.cameras['head_camera']
    initial_fov = camera.fovy
    try:
        camera.set_fovy(np.deg2rad(62.),True)
        rgb = scene.head_rgb()
        hsv = cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV)
        mask = ((hsv[:,:,1]>32) & (hsv[:,:,2]>35)).astype(np.uint8)
        contours, _ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        measured = []
        for contour in contours:
            if cv2.contourArea(contour)<14:
                continue
            pixels = cv2.boxPoints(cv2.minAreaRect(contour))
            xy = project_quad(pixels,camera,SURFACE+.05)
            center = xy.mean(0)
            width = min(np.linalg.norm(xy[1]-xy[0]),np.linalg.norm(xy[2]-xy[1]))
            if .022 < width < .12 and abs(center[0])<.51 and -.32<center[1]<.20:
                measured.append((width,pixels))
        if len(measured)!=3:
            raise ValueError(f'RGB size segmentation returned {len(measured)} cube candidates')
        detections=[]
        for width,pixels in sorted(measured,key=lambda b:-b[0]):
            # The calibrated task supplies disjoint size ranges; use the midpoint
            # as height prior, and RGB geometry for identifying each ordinal.
            half=(.0315,.0255,.0195)[len(detections)]
            xy=project_quad(pixels,camera,SURFACE+2*half)
            edge=xy[1]-xy[0]
            yaw=(np.arctan2(edge[1],edge[0])+np.pi/4)%(np.pi/2)-np.pi/4
            detections.append((xy.mean(0),yaw,half,float(width)))
        return detections
    finally:
        camera.set_fovy(initial_fov,True)


def recover(scene,control,idx,side,event):
    current=control.read_state().reshape(2,8).copy()
    home=np.array(scene.robot_config['homestate'])
    for arm in (side,1-side):
        current[arm,:7]=home[arm]
        current[arm,7]=1.
        yield current.ravel().copy()
    if scene.task == STACK:
        half=.025
        found=locate_block(scene,idx,SURFACE+2*half,True,event)
        if found is None:
            raise ValueError('Missing source cube in head RGB')
        source,yaw=found
        goal=np.array([0.,-.13])
        if idx:
            base=locate_block(scene,0,SURFACE+2*half,True,event)
            if base is None:
                raise ValueError('Missing red support in RGB')
            goal=base[0]
        release=SURFACE+half+idx*.05+.004
    else:
        detections=measure_blocks(scene)
        source,yaw,half,width=detections[idx]
        event['ranked_widths_m']=[d[3] for d in detections]
        goal=scene.goal(idx)
        release=SURFACE+half+.004
    event.update(source_xy=source.tolist(),target_xy=goal.tolist(),release_z=release)
    preferred=int(source[0]>=0)
    for arm in (preferred,1-preferred):
        try:
            motion=grasp_motion(PandaKinematics(scene.arms[arm]),home[arm],source,goal,SURFACE+half,yaw,release_height=release)
        except ValueError:
            continue
        break
    else:
        raise ValueError('No reachable grasp waypoints')
    for q,grip in motion:
        current[arm,:7]=q
        current[arm,7]=grip
        yield current.ravel().copy()
    current[arm,:7]=home[arm]
    yield current.ravel().copy()


def model_actions(images, state, prompt, endpoint, adapter_sha):
    payload=io.BytesIO()
    np.savez(payload,head=images['head_camera'],left=images['left_camera'],right=images['right_camera'],state=state,instruction=prompt)
    request=urllib.request.Request(endpoint.rstrip('/') + '/infer',data=payload.getvalue(),headers={'Content-Type':'application/octet-stream'})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request,timeout=90) as response:
                reply=json.load(response)
            break
        except urllib.error.HTTPError:
            raise
        except (OSError,TimeoutError):
            if attempt==2:
                raise
    actions=np.array(reply['actions'])
    if reply['adapter_sha256'] != adapter_sha or actions.shape!=(4,16) or not np.isfinite(actions).all():
        raise ValueError('Incompatible SmolVLA response')
    return actions


def episode(task, seed, folder, ffmpeg_bin, endpoint, adapter_sha):
    budgets = yaml.safe_load((robotwin_root() / 'env_cfg/task_config/_eval_step_limit.yml').read_text())
    step_limit = budgets[task]
    folder.mkdir(parents=True,exist_ok=False)
    scene=BlockScene(task,seed)
    control=LocalControl(scene,is_complete_fn=lambda: not scene.failures(control.commanded_grip))
    initial=scene.positions().tolist()
    if not scene.failures(control.commanded_grip):
        raise RuntimeError('Goal satisfied at reset')
    images=checked_images(scene,np)
    ffmpeg,ffprobe=encoder_paths(ffmpeg_bin)
    frame=draw_frame(scene,images,seed,0,cv2,np)
    tmp=folder/'rollout.partial.mp4'
    writer=encoder(ffmpeg,tmp,frame)
    actions=Counter()
    step=0
    events=[]
    goal_fn='stack green on red' if task==STACK else 'arrange the blocks from largest to smallest'
    try:
        writer.stdin.write(frame.tobytes())
        with (folder/'actions.jsonl').open('w') as log:
            while step<step_limit and not control.success:
                idx=scene.next_block()
                side=int(scene.positions()[idx,0]>=0)
                prompt=f"Use the {('left','right')[side]} arm to pick up the {scene.labels[idx]} block and {goal_fn}."
                def apply(q,source):
                    nonlocal step,images
                    control.step(q)
                    step+=1
                    actions[source]+=1
                    images=checked_images(scene,np)
                    frame=draw_frame(scene,images,seed,step,cv2,np)
                    cv2.putText(frame,source,(480,16),cv2.FONT_HERSHEY_SIMPLEX,.43,(235,245,245),1)
                    writer.stdin.write(frame.tobytes())
                    log.write(json.dumps(dict(step=step,source=source,target=scene.labels[idx],q=np.asarray(q).tolist()))+'\n')
                for _ in range(16):
                    for q in model_actions(images, control.read_state(), prompt, endpoint, adapter_sha):
                        apply(q,'SmolVLA')
                        if control.success or step==step_limit: break
                    if control.success or step==step_limit or scene.next_block()!=idx: break
                if step==step_limit or control.success or scene.next_block()!=idx: continue
                event=dict(step=step,target=scene.labels[idx]);events.append(event)
                try:
                    for q in recover(scene,control,idx,side,event):
                        apply(q,'RGB + IK')
                        if step==step_limit or control.success: break
                except ValueError as error:
                    event['error']=str(error)
                event['end_step']=step
                log.flush()
    finally:
        writer.stdin.close()
        if writer.wait(): raise RuntimeError('Video encoder failed')
    reasons=scene.failures(control.commanded_grip)
    if bool(control.success)!= (not reasons): raise RuntimeError('Inconsistent terminal score')
    name=f"{task}_{seed}_{'success' if control.success else 'failure'}.mp4"
    verify_video(ffmpeg,ffprobe,tmp,step+1,frame.shape)
    tmp.rename(folder/name)
    report=dict(task=task,seed=seed,success=bool(control.success),steps=step,limit=step_limit,actions=dict(actions),
                adapter_sha256=adapter_sha,mode='SAPIEN raster compatibility',platform=sys.platform,video=name,video_frames=step+1,
                initial=initial,variants=scene.variants,terminal=scene.positions().tolist(),grip=control.commanded_grip.tolist(),
                reasons=reasons,recoveries=events,instruction=goal_fn)
    save(folder/'trial.json',report)
    print(task,seed,control.success,step,dict(actions),flush=True)


def evaluate(args):
    directory=args.out/args.task
    directory.mkdir(parents=True,exist_ok=True)
    with exclusive_run(directory):
        trials=[]
        for seed in range(110000,110000+args.episodes):
            candidates=sorted(directory.glob(f'{seed}_*'))
            valid=[c for c in candidates if (c/'trial.json').exists()]
            if len(valid)>1: raise RuntimeError(f'Duplicate verified seed {seed}')
            if valid: folder=valid[0]
            else:
                attempt=max((int(c.name.rsplit('_',1)[1]) for c in candidates),default=0)+1
                folder=directory/f'{seed}_{attempt}'
                command = [sys.executable, '-u', str(Path(__file__).resolve()), '--task', args.task,
                           '--seed', str(seed), '--out', str(folder), '--endpoint', args.endpoint,
                           '--adapter-sha256', args.adapter_sha256]
                if args.ffmpeg_bin:
                    command += ['--ffmpeg-bin', args.ffmpeg_bin]
                subprocess.run(command, check=True)
            trial = json.loads((folder / 'trial.json').read_text())
            if (trial['seed'] != seed or trial['task'] != args.task
                    or trial['adapter_sha256'] != args.adapter_sha256
                    or not (folder / trial['video']).is_file()
                    or not (folder / 'actions.jsonl').is_file()):
                raise ValueError(f'Invalid saved trial in {folder}')
            trial['video'] = (Path(folder.name) / trial['video']).as_posix()
            trials.append(trial)
            save(directory/'result.json',dict(task=args.task,requested=args.episodes,completed=len(trials),successes=sum(t['success'] for t in trials),trials=trials))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=(STACK,SIZE),required=True)
    parser.add_argument('--seed',type=int)
    parser.add_argument('--episodes',type=int,default=5)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--ffmpeg-bin', help='Directory containing ffmpeg and ffprobe')
    parser.add_argument('--endpoint', default=ENDPOINT)
    parser.add_argument('--adapter-sha256', default=ADAPTER_SHA256)
    args=parser.parse_args()
    if args.episodes < 1:
        parser.error('--episodes must be positive')
    if args.seed is not None:
        episode(args.task, args.seed, args.out, args.ffmpeg_bin, args.endpoint, args.adapter_sha256)
    else:
        evaluate(args)
