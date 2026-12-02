"""Closed-loop MuJoCo transfer of the RoboTwin hybrid RGB ranking controller."""
import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import urllib.request

os.environ.setdefault('MUJOCO_GL','osmesa')
os.environ.setdefault('LP_NUM_THREADS','2')

import cv2
import numpy as np

from dual_franka.mujoco_scene import Scene, NAMES, RGB, mujoco
from dual_franka.protocol import ADAPTER_SHA256, ENDPOINT
from dual_franka.sequence import RankingSequence
from recording import draw_frame, encoder, exclusive_run, verify_video, save

DEFAULT_PAIR = Path(__file__).resolve().parents[1] / 'results/robotwin_rgb_reference.json'


def policy_request(url, images, state, instruction, adapter_sha):
    payload = io.BytesIO()
    np.savez(payload, head=images[NAMES[0]], left=images[NAMES[1]], right=images[NAMES[2]],
             state=state.astype(np.float32), instruction=np.array(instruction))
    request = urllib.request.Request(url + '/infer', data=payload.getvalue(),
                                     headers={'Content-Type': 'application/octet-stream'})
    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.load(response)
    actions = np.asarray(result['actions'], dtype=float)
    if result['adapter_sha256'] != adapter_sha or actions.shape != (4, 16) or not np.isfinite(actions).all():
        raise ValueError('Unexpected model weights or action shape')
    return actions


def validate_trial(out, trial, adapter_sha):
    if trial['adapter_sha256'] != adapter_sha or not trial['initial_conditions']['unmet_conditions']:
        raise ValueError('Saved trial uses different weights or begins in a successful state')
    if trial['success'] != (not trial['terminal_conditions']['unmet_conditions']):
        raise ValueError('Reported outcome disagrees with the terminal predicate')
    verify_video('ffmpeg', 'ffprobe', out / trial['video'], trial['steps'] + 1, (524, 640, 3))
    rows = [json.loads(x) for x in (out / trial['control_trace']).read_text().splitlines()]
    actions = Counter(row['action_source'] for row in rows)
    decisions = sum(row['fresh_inference'] for row in rows)
    if (len(rows) != trial['steps'] or actions != trial['steps_by_source']
            or actions['smolvla'] < 1 or decisions != trial['decisions']):
        raise ValueError('Action counts disagree with the saved trial')
    previous_action = None
    for step, row in enumerate(rows, 1):
        target = np.asarray(row['qpos'])
        state = np.asarray(row['observed_state'])
        if (row['step'] != step or target.shape != (16,) or state.shape != (16,)
                or not np.all(np.isfinite([state, target]))):
            raise ValueError(f'Invalid state or action at step {step}')
        if previous_action is not None and not np.array_equal(state, previous_action):
            raise ValueError(f'Policy state broke continuity at step {step}')
        if row['fresh_inference'] and set(row['cameras_sha256']) != set(NAMES):
            raise ValueError(f'Missing policy camera at step {step}')
        previous_action = target


def episode(source, out, url, panda, adapter_sha):
    seed=source['seed']
    work=out/f'seed_{seed}'
    work.mkdir(exist_ok=True)
    existing=work/'trial.json'
    if existing.is_file():
        trial = json.loads(existing.read_text())
        if trial['variants'] != source['variants'] or trial['seed'] != seed:
            raise ValueError('Saved trial has a different paired seed or scene')
        validate_trial(out, trial, adapter_sha)
        return trial
    scene=Scene(source['variants'],panda)
    initial=scene.terminal()
    progress=work/'progress.json'
    temp=work/'partial.mp4'
    # Preserve any previous incomplete attempt under another name.
    if temp.exists():
        from time import time_ns
        temp.rename(work/f'interrupted_{time_ns()}.partial.mp4')
    sequence=RankingSequence(scene)
    images=scene.images()
    frame=draw_frame(scene,images,seed,0,cv2,np)
    writer=encoder('ffmpeg',temp,frame)
    writer.stdin.write(frame.tobytes())
    steps=decisions=0
    counters=Counter()
    events=[]
    recovery=None
    retry=False
    success=False
    jaw_min=np.ones(2)
    try:
        with (work/'actions.jsonl').open('w') as trace:
            while steps<1200 and not success:
                state=scene.state()
                if recovery is None:
                    instruction=sequence.observe(images[NAMES[0]],state,steps)
                    reason=sequence.recovery_reason(steps) or ('placement_retry' if retry else None)
                    if reason:
                        event=dict(step=steps,color=RGB[sequence.phase],reason=reason)
                        events.append(event)
                        recovery=scene.recovery(sequence.phase,int(sequence.side=='right'),event)
                        retry=False
                if recovery is None:
                    batch=policy_request(url, images, state, instruction, adapter_sha)
                    decisions+=1
                    action_source='smolvla'
                    image_sha={n:hashlib.sha256(images[n].tobytes()).hexdigest() for n in NAMES}
                else:
                    action_source='rgb_visual_ik'
                    image_sha=None
                    try:
                        batch=[next(recovery)]
                    except (StopIteration,ValueError) as exc:
                        if isinstance(exc,ValueError):
                            event['error']=str(exc)
                        event.update(end_step=steps,placed=bool(sequence.in_slot(sequence.phase) and sequence.lift_observed))
                        recovery=None
                        retry=(not event['placed'] and not
                               (len(events)>=3 and all(e['color']==event['color'] and not e['placed'] for e in events[-3:])))
                        sequence.started=steps
                        continue
                for chunk_index,act in enumerate(batch[:1200-steps]):
                    before=scene.state()
                    scene.step(act)
                    jaw_min=np.minimum(jaw_min,scene.target[:,7])
                    sequence.track_lift()
                    steps+=1
                    counters[action_source]+=1
                    terminal=scene.terminal()
                    success=not terminal['unmet_conditions']
                    images=scene.images()
                    frame=draw_frame(scene,images,seed,steps,cv2,np)
                    label='SmolVLA' if action_source=='smolvla' else 'RGB + IK'
                    cv2.putText(frame,label,(541,16),cv2.FONT_HERSHEY_SIMPLEX,.43,(215,220,225),1,cv2.LINE_AA)
                    writer.stdin.write(frame.tobytes())
                    row=dict(step=steps,action_source=action_source,instruction=instruction,decision=decisions,
                             fresh_inference=action_source=='smolvla' and chunk_index==0,qpos=act.tolist(),
                             observed_state=before.tolist(),block_xyz_m=terminal['block_centers_xyz_m'])
                    if row['fresh_inference']:
                        row['cameras_sha256']=image_sha
                    trace.write(json.dumps(row)+'\n')
                    if steps%25==0:
                        trace.flush()
                        save(progress,dict(stage='rollout',steps=steps,decisions=decisions,color=RGB[sequence.phase]))
                    if success:
                        break
        if recovery is not None:
            event.update(end_step=steps,placed=bool(sequence.lift_observed and (success or sequence.in_slot(sequence.phase))))
    finally:
        writer.stdin.close()
        code=writer.wait()
        scene.renderer.close()
        if code:
            raise RuntimeError(f'ffmpeg exited with code {code}')
    final='success' if success else 'failure'
    movie=work/f'mujoco_blocks_ranking_rgb_seed_{seed}_{final}.mp4'
    temp.rename(movie)
    trial=dict(seed=seed,success=success,steps=steps,decisions=decisions,steps_by_source=dict(counters),
               simulated_seconds=scene.d.time,physics_substeps=scene.substeps,variants=source['variants'],
               initial_conditions=initial,terminal_conditions=terminal,
               failure_reasons=terminal['unmet_conditions'],paired_robotwin_steps=source['steps'],
               paired_robotwin_success=source['success'],visual_recoveries=events,phase_transitions=sequence.events,
               gripper_min=jaw_min.tolist(),video=str(movie.relative_to(out)),video_frames=steps+1,video_fps=10,
               control_trace=str((work/'actions.jsonl').relative_to(out)),adapter_sha256=adapter_sha)
    validate_trial(out, trial, adapter_sha)
    save(existing,trial)
    save(progress,dict(stage='verified',steps=steps,decisions=decisions))
    print(seed,success,steps,dict(counters),flush=True)
    return trial


def evaluate(args, out):
    rb = json.loads(args.reference.read_text())
    adapter_sha = args.adapter_sha256
    seeds = list(range(100000, 100000 + args.episodes))
    selected={t['seed']:t for t in rb['trials'] if t['seed'] in seeds}
    if not seeds or set(seeds) != set(selected):
        raise ValueError('Choose a positive episode count within the available paired RoboTwin seeds')
    with urllib.request.urlopen(args.url+'/health',timeout=30) as request:
        model=json.load(request)
    if (model['adapter_sha256'] != adapter_sha or model['state_dim'] != 16
            or model['action_dim'] != 16 or model['execute_steps'] != 4):
        raise ValueError('Inference service has a different adapter, state, action or horizon')
    report=dict(task='blocks_ranking_rgb',framework='custom_mujoco',mujoco_version=mujoco.__version__,
                status='running',seeds=seeds,step_limit=1200,adapter_sha256=adapter_sha,model_info=model,
                robot_asset=str(args.panda),paired_robotwin_report=str(args.reference),variants='recorded spawn xyz, yaw and half-size',
                supervisor='RoboTwin RankingSequence with simulator object poses used for lift/placement confirmation and obscured arm choice',
                perception='head RGB top-face segmentation, camera calibration, known table height and cube size, wide-view on clipping',
                physics='MuJoCo position servos, dynamic free cubes, contact-only grasp; fixed arm bases and source camera extrinsics',
                scoring='RoboTwin RGB ranking predicate',requested=len(seeds),completed=0,successes=0,
                success_rate=None,trials=[])
    save(out/'result.json',report)
    try:
        for seed in seeds:
            trial=episode(selected[seed], out, args.url, args.panda, adapter_sha)
            report['trials'].append(trial)
            report['completed'] += 1
            report['successes'] += int(trial['success'])
            report['success_rate'] = report['successes'] / report['completed']
            save(out/'result.json',report)
    except Exception as exc:
        report.update(status='interrupted',error=repr(exc))
        save(out/'result.json',report)
        raise
    report['status']='completed'
    save(out/'result.json',report)
    (out/'optimized_videos.m3u').write_text('#EXTM3U\n'+'\n'.join(t['video'] for t in report['trials'])+'\n')
    print('Decoded MP4s:',report['completed'],flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--url', default=ENDPOINT)
    parser.add_argument('--adapter-sha256', default=ADAPTER_SHA256)
    parser.add_argument('--reference', type=Path, default=DEFAULT_PAIR)
    parser.add_argument('--panda', type=Path, required=True, help='Path to VLABench panda.xml')
    parser.add_argument('--episodes', type=int, default=5,
                        help='Use this many consecutive paired seeds starting at 100000')
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    with exclusive_run(out):
        evaluate(args, out)


if __name__=='__main__':
    main()
