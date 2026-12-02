"""Evaluate two official ManiSkill bimanual tasks using SmolVLA and a calibrated RGB/IK fallback."""
import argparse
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
import subprocess
import urllib.request

import cv2
import gymnasium as gym
import numpy as np
import sapien
import torch
from transforms3d.euler import euler2quat

import mani_skill.envs
from mani_skill.utils.sapien_utils import look_at
from mani_skill.utils.registration import REGISTERED_ENVS

from dual_franka.protocol import ADAPTER_SHA256, ENDPOINT

TASKS = ('TwoRobotPickCube-v1', 'TwoRobotStackCube-v1')
ARMS = ('panda_wristcam-0', 'panda_wristcam-1')
CAMERAS = ('base_camera', *(name + '-hand_camera' for name in ARMS))
HANDOFF = np.array([.0, 0., .021])


def write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def images(obs):
    return [obs['sensor_data'][key]['rgb'][0].cpu().numpy() for key in CAMERAS]


def positions(obs):
    return [obs['agent'][name]['qpos'][0].cpu().numpy() for name in ARMS]


def policy_action(endpoint, obs, instruction, adapter_sha):
    rgb = images(obs)
    measured = np.concatenate([np.r_[q[:7], np.clip(q[-2:].mean() / .04, 0, 1)] for q in positions(obs)])
    buf = io.BytesIO()
    np.savez(buf, head=rgb[0], left=rgb[1], right=rgb[2], state=measured.astype('float32'), instruction=instruction)
    req = urllib.request.Request(endpoint+'/infer', data=buf.getvalue(), headers={'Content-Type':'application/octet-stream'})
    with urllib.request.urlopen(req, timeout=120) as resp:
        result = json.load(resp)
    actions = np.asarray(result['actions'], dtype=np.float32)
    if actions.shape != (4, 16) or not np.isfinite(actions).all() or result['adapter_sha256'] != adapter_sha:
        raise ValueError('Incompatible SmolVLA result')
    return actions, dict(instruction=instruction, state=measured.tolist(),
                         image_sha256=[hashlib.sha256(im.tobytes()).hexdigest() for im in rgb])


def locate(obs, color, top_z):
    """Fit a colored tabletop contour and backproject it onto the known support plane."""
    for name, rgb in zip(CAMERAS, images(obs)):
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        h, s, v = cv2.split(hsv)
        if color == 'red':
            mask = ((h < 5) | (h > 172)) & (s > 155) & (v > 34)
        elif color == 'green':
            mask = (h > 38) & (h < 86) & (s > 95) & (v > 30)
        else:
            mask = (h > 98) & (h < 138) & (s > 90) & (v > 30)
        contours, _ = cv2.findContours(mask.astype('uint8'), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        c = max(contours, key=cv2.contourArea)
        if cv2.contourArea(c) < 9:
            continue
        rect = cv2.minAreaRect(c)
        corners = cv2.boxPoints(rect)
        if name != CAMERAS[0] and np.any((corners < 2) | (corners >= np.array(rgb.shape[1::-1]) - 2)):
            continue
        param = obs['sensor_param'][name]
        ext = param['extrinsic_cv'][0].cpu().numpy()
        intr = param['intrinsic_cv'][0].cpu().numpy()
        rot = ext[:, :3]
        origin = -rot.T @ ext[:,3]
        rays = rot.T @ np.linalg.solve(intr, np.c_[corners, np.ones(4)].T)
        if np.any(rays[2] > -.12):
            continue
        points = origin[:,None] + rays * ((top_z-origin[2])/rays[2])
        side = points[:2,1] - points[:2,0]
        angle = (math.atan2(side[1],side[0])+np.pi/4) % (np.pi/2)-np.pi/4
        xy=points[:2].mean(axis=1)
        if np.all(np.abs(xy)<.35):
            return np.r_[xy,top_z-.02], angle
    return None


class GraspPlan:
    def __init__(self, env, observation):
        self.e = env.unwrapped
        self.raw = [arm.robot._objs[0] for arm in self.e.agent.agents]
        self.pin = [raw.create_pinocchio_model() for raw in self.raw]
        self.tcp_indices = [a.tcp._objs[0].index for a in self.e.agent.agents]
        self.home = [np.r_[q[:7],1.].astype('float32') for q in positions(observation)]
        self.pick = hasattr(self.e, 'goal_site')
        self.legs = [(0, 'red'),(1, 'red')] if self.pick else [(1, 'green'),(0, 'blue')]
        self.leg = 0
        self.last = dict(zip(ARMS, [a.copy() for a in self.home]))
        self.sequence = []
        self.events = []
        self.budget = 0
        self.known = {}

    def instruction(self):
        arm, color = self.legs[min(1,self.leg)]
        direction = ('left','right')[arm]
        if self.pick:
            dest = 'the shared tabletop area' if self.leg == 0 else 'the marked goal'
        else:
            dest = 'the red target' if self.leg == 0 else 'the green block'
        return f'Use the {direction} arm to pick up the {color} block and place it at {dest}.'

    def joint_target(self, arm, xyz, yaw, q):
        near = np.r_[q[:7],.04,.04]
        rot = euler2quat(np.pi, 0, (np.pi/2 if arm == 0 else -np.pi/2)+yaw)
        pose = self.raw[arm].pose.inv() * sapien.Pose(xyz,rot)
        ans, ok, error = self.pin[arm].compute_inverse_kinematics(
            self.tcp_indices[arm], pose, near, [1]*7+[0,0], eps=.0005, max_iterations=180)
        err = float(np.linalg.norm(error))
        limits = self.raw[arm].get_qlimits()[:7]
        if not np.isfinite(ans[:7]).all() or not np.isfinite(err):
            raise ValueError('Non-finite IK')
        return np.clip(ans[:7], limits[:,0], limits[:,1]), err

    def build(self, obs, step):
        arm, color = self.legs[self.leg]
        block = locate(obs, color,.04)
        if block is None and self.leg==1 and self.pick:
            # Place-to-pick handoff can be occluded by the previous arm: use its measured RGB source/commanded destination.
            if self.events: block = (HANDOFF.copy(),self.events[-1]['angle'])
        if block is None:
            block=self.known.get(color)
        if block is None:
            return False
        pos, angle = block
        if self.pick:
            dest = HANDOFF.copy() if self.leg == 0 else self.e.goal_site.pose.p[0].cpu().numpy().copy()
        elif self.leg == 0:
            target = locate(obs, 'red', .002)
            if target is None:
                return False
            dest = target[0].copy()
            dest[1] = -.059  # select a reachable spot inside the 6 cm goal region
            dest[2] = .0205
        else:
            target = locate(obs,'green',.04)
            if target is None and self.events:
                target = (np.asarray(self.events[-1]['target']),0.)
            if target is None:
                return False
            dest = target[0].copy()
            dest[2] = .061
        # The 100-step budget is in native 20 Hz actions. Re-check measured
        # TCP progress after every action and allow time to settle on contact.
        q = positions(obs)[arm]
        goal = dest.copy()
        release = not(self.pick and self.leg == 1)
        waypoints = [('approach', pos+[0,0,.095],1.,3,7),
                     ('descend',pos,1.,3,7),('grasp',pos,-1.,4,5),
                     ('lift',pos+[0,0,.09],-1.,3,7)]
        if release:
            waypoints.extend([('transfer',goal+[0,0,.08],-1.,3,8),('lower',goal,-1.,3,7),
                              ('release',goal,1.,3,4),('retreat',goal+[0,0,.10],1.,2,5)])
        else:
            waypoints.append(('hold_goal',goal,-1.,4,100))
        seq=[]
        ik_errors=[]
        for label,xyz,grip,nmin,nmax in waypoints:
            joints,err=self.joint_target(arm,xyz,angle,q)
            ik_errors.append(err)
            seq.append((label,np.r_[joints,grip].astype('float32'),xyz,nmin,nmax))
            q=joints
        self.events.append(dict(step=step,arm=ARMS[arm],color=color,detected=pos.tolist(),
                                target=goal.tolist(),max_waypoint_ik_error=max(ik_errors),goal_source=('scene_goal' if self.pick and self.leg==1
                                else 'fixed_transfer' if self.pick else 'rgb'),angle=float(angle)))
        self.sequence=seq
        self.budget=0
        return True

    def action(self, obs, step):
        arm,_=self.legs[min(self.leg,1)]
        if self.leg>=len(self.legs):
            return self.last, 'settle'
        if not self.sequence and not self.build(obs,step):
            self.last=dict(zip(ARMS,[a.copy() for a in self.home]))
            self.last[ARMS[arm]][1] -= .30
            return self.last,'reacquire'
        label,action,xyz,nmin,nmax=self.sequence[0]
        self.last[ARMS[arm]]=action.copy()
        self.last[ARMS[1-arm]]=self.home[1-arm].copy()
        self.budget+=1
        tcp=self.e.agent.agents[arm].tcp.pose.p[0].cpu().numpy()
        if self.budget>=nmax or (self.budget>=nmin and np.linalg.norm(xyz-tcp)<.007):
            self.sequence.pop(0)
            self.budget=0
            if not self.sequence:
                self.leg+=1
        return self.last, label


def encode_frame(proc, obs, overview, text):
    tiles = []
    for label,view in zip(('Official overview', 'Base RGB', 'Left wrist', 'Right wrist'), [overview,*images(obs)]):
        img = cv2.resize(view,(256,256))
        cv2.rectangle(img,(0,0),(255,19),(28,28,28),-1)
        cv2.putText(img,label,(4,14),cv2.FONT_HERSHEY_SIMPLEX,.44,(248,248,248),1,cv2.LINE_AA)
        tiles.append(img)
    frame = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
    cv2.rectangle(frame,(0,490),(511,511),(28,28,28),-1)
    cv2.putText(frame,text,(4,506),cv2.FONT_HERSHEY_SIMPLEX,.48,(248,248,248),1,cv2.LINE_AA)
    proc.stdin.write(frame.tobytes())


def episode(env, task, seed, endpoint, out, adapter_sha):
    obs,info=env.reset(seed=seed)
    limit=REGISTERED_ENVS[task].max_episode_steps
    assert limit==env._max_episode_steps==100
    plan=GraspPlan(env,obs)
    if bool(info['success'].item()):
        raise RuntimeError('Task already satisfied at reset')
    for name in ('green','blue') if not plan.pick else ('red',):
        result=locate(obs,name,.04)
        if result is not None: plan.known[name]=result
    path=out/f'seed_{seed}'
    if path.is_dir():
        from time import time_ns
        path.rename(path.with_name(f'interrupted_{seed}_{time_ns()}'))
    path.mkdir()
    pending=path/'recording.partial.mp4'
    fps=env.unwrapped.control_freq
    cmd=['ffmpeg','-nostdin','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','512x512',
         '-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','2','-pix_fmt','yuv420p','-crf','19','-movflags','+faststart',str(pending)]
    proc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    counts=Counter()
    requests=0
    model_steps=Counter()
    model_legs=set()
    chunk=[]
    success=False
    try:
        encode_frame(proc,obs,env.render()[0].cpu().numpy(),f'{task} | {seed} | reset')
        with (path/'actions.jsonl').open('x') as log:
            for step in range(limit):
                # Four measured-state actions at the start of each leg.
                if plan.leg<2 and plan.leg not in model_legs and not plan.sequence:
                    if len(chunk)==0:
                        chunk,meta=policy_action(endpoint, obs, plan.instruction(), adapter_sha)
                        chunk=list(chunk);requests+=1
                    prediction=chunk.pop(0).copy()
                    arm=plan.legs[plan.leg][0]
                    for k,name in enumerate(ARMS):
                        q=prediction[k*8:k*8+8].copy()
                        # SmolVLA opening 0..1 corresponds to native -1..1.
                        q[7]=q[7]*2-1
                        plan.last[name]=np.clip(q,env.action_space[name].low,env.action_space[name].high)
                    current=dict(plan.last)
                    source='smolvla'
                    phase='model_'+('left','right')[arm]
                    model_steps[plan.leg]+=1
                    if model_steps[plan.leg]==4:
                        model_legs.add(plan.leg)
                    detail=dict(raw_policy_action=prediction.tolist(),inference=requests,
                                inference_input=meta if model_steps[plan.leg]%4==1 else None)
                else:
                    current,phase=plan.action(obs,step); source='rgb_ik';detail={}
                pre=[q.tolist() for q in positions(obs)]
                obs,_,terminated,truncated,info=env.step(current)
                counts[source]+=1
                row=dict(step=step+1,source=source,phase=phase,action={k:v.tolist() for k,v in current.items()},
                         state_before=pre, state_after=[q.tolist() for q in positions(obs)],**detail)
                log.write(json.dumps(row,allow_nan=False)+'\n')
                encode_frame(proc,obs,env.render()[0].cpu().numpy(),f'{task} | {seed} | step {step+1} | {source} {phase}')
                success=bool(info['success'].item())
                if success or truncated.item() or terminated.item():
                    break
    finally:
        proc.stdin.close()
        ret=proc.wait()
    if ret:
        raise RuntimeError(f'ffmpeg exit {ret}')
    scored=env.unwrapped.evaluate()
    assert success==bool(scored['success'].item())
    assert step+1==sum(counts.values()) and requests and counts['rgb_ik']
    video=path/('success.mp4' if success else 'failure.mp4')
    pending.rename(video)
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=nb_read_frames,codec_name','-of','json',str(video)]))['streams'][0]
    assert probe['codec_name']=='h264' and int(probe['nb_read_frames'])==step+2
    subprocess.run(['ffmpeg','-nostdin','-v','error','-xerror','-threads','2','-i',str(video),'-f','null','-'],check=True)
    trial=dict(seed=seed,task=task,adapter_sha256=adapter_sha,success=success,steps=step+1,limit=limit,steps_by_source=dict(counts),
               inferences=requests,terminal_predicates={k:bool(v.item()) for k,v in scored.items()},
               termination='task_success' if success else 'step_limit',video=str(video.relative_to(out)),
               trace=str((path/'actions.jsonl').relative_to(out)),frames=step+2,video_verified=True,targets=plan.events)
    write_json(path/'trial.json',trial)
    return trial


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task',choices=TASKS,action='append')
    parser.add_argument('--seeds',nargs='+',type=int,required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--endpoint', default=ENDPOINT)
    parser.add_argument('--adapter-sha256', default=ADAPTER_SHA256)
    args=parser.parse_args()
    if len(set(args.seeds))!=len(args.seeds):
        parser.error('duplicate seeds')
    torch.set_num_threads(2)
    camera=look_at([0,0,1.10],[0,0,0],up=[0,1,0])
    for task in args.task or TASKS:
        out=args.output/task;out.mkdir(parents=True,exist_ok=True)
        env=gym.make(task,sim_backend='physx_cpu',render_backend='cpu',obs_mode='rgb',
                     control_mode='pd_joint_pos',render_mode='rgb_array',reward_mode='sparse',
                     sensor_configs=dict(shader_pack='minimal',width=192,height=192,
                                         base_camera=dict(pose=camera, fov=math.radians(40),width=320,height=320)),
                     human_render_camera_configs=dict(shader_pack='minimal',width=360,height=360))
        try:
            trials=[]
            for seed in args.seeds:
                saved=out/f'seed_{seed}'/'trial.json'
                if saved.is_file():
                    trial=json.loads(saved.read_text())
                    if (trial['seed']!=seed or trial['task']!=task or not trial['video_verified']
                            or trial['adapter_sha256'] != args.adapter_sha256
                            or not (out/trial['video']).is_file() or not (out/trial['trace']).is_file()):
                        raise ValueError(f'Invalid saved trial: {saved}')
                else:
                    trial=episode(env, task, seed, args.endpoint, out, args.adapter_sha256)
                trials.append(trial)
                write_json(out/'result.json',dict(task=task,requested_seeds=args.seeds,completed=len(trials),
                    successes=sum(t['success'] for t in trials),adapter_sha256=args.adapter_sha256,trials=trials))
                print(task,seed,trial['success'],trial['steps'],trial['terminal_predicates'],flush=True)
        finally:
            env.close()


if __name__=='__main__':
    main()
