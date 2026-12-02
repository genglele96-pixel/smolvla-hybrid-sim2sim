"""Evaluate a VLABench-trained SmolVLA and a calibrated visual grasp on fixed fruit episodes."""
import argparse
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
import ctypes
import gc
import xml.etree.ElementTree as ET
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import subprocess
import tempfile
from unittest.mock import patch

os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import cv2
import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.utils import preprocess_observation
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.sim.integrations.vlabench import VLABenchEnv, DEFAULT_MAX_EPISODE_STEPS
import vlabench_cameras
from vlabench_cameras import local_cameras, fp32_checkpoint

LIMIT = DEFAULT_MAX_EPISODE_STEPS
MODEL_WINDOW = 16


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    temp.replace(path)


def file_back_parameters(policy):
    # Store the exact FP32 parameters in file-backed memory. The Linux kernel
    # can reclaim their pages while MuJoCo compiles a high-resolution scene.
    with tempfile.TemporaryDirectory(prefix="fruit-weights-") as folder:
        for index, param in enumerate(policy.parameters()):
            path = Path(folder) / str(index)
            param.detach().numpy().tofile(path)
            param.data = torch.from_file(str(path), size=param.numel(), dtype=param.dtype).reshape(param.shape)
    gc.collect()
    ctypes.CDLL("libc.so.6").malloc_trim(0)


@contextmanager
def fixed_scene(config, root):
    import VLABench.envs as vlab
    from dm_control import mjcf
    from dm_control.mjcf import attribute
    from PIL import Image
    load_asset = attribute.File._get_asset_from_path
    from_path = mjcf.from_path
    room = root / "assets/scenes/default/empty.xml"
    def visible_scene(path, *args, **kwargs):
        if Path(path).resolve() != room:
            return from_path(path, *args, **kwargs)
        tree = ET.parse(room)
        # This room declares bookshelf assets but never instantiates the shelf.
        used_materials = {g.get("material") for g in tree.findall(".//geom")}
        used_textures = {m.get("texture") for m in tree.findall(".//asset/material") if m.get("name") in used_materials}
        for assets in tree.findall("asset"):
            for item in list(assets):
                keep = item.get("name") in (used_materials if item.tag == "material" else used_textures)
                if (item.tag == "mesh" or not keep) and item.get("type") != "skybox":
                    assets.remove(item)
        return mjcf.from_xml_string(ET.tostring(tree.getroot()), model_dir=str(room.parent))
    def compact_texture(field, path):
        asset = load_asset(field, path)
        if field._parent.tag == "texture" and asset.extension.lower() in {".png", ".jpg", ".jpeg"}:
            with Image.open(io.BytesIO(asset.contents)) as bitmap:
                if max(bitmap.size) > 512:
                    fmt = bitmap.format
                    bitmap = bitmap.convert("RGBA" if "A" in bitmap.getbands() and fmt == "PNG" else "RGB")
                    bitmap.thumbnail((512, 512), Image.Resampling.LANCZOS)
                    stream = io.BytesIO()
                    bitmap.save(stream, format=fmt)
                    return attribute.Asset(stream.getvalue(), asset.extension)
        return asset
    write = vlabench_cameras.write_arena
    def compact_render(source, destination):
        write(source, destination)
        tree = ET.parse(destination)
        tree.getroot().find("visual/quality").set("shadowsize", "512")
        for name in ("offwidth", "offheight"):
            tree.getroot().find("visual/global").set(name,"480")
        tree.getroot().find("size").set("memory","32M")
        tree.write(destination, encoding="utf-8")
    with patch.object(mjcf, "from_path", visible_scene), patch.object(attribute.File, "_get_asset_from_path", compact_texture), patch.object(vlabench_cameras,"write_arena",compact_render), local_cameras():
        load = vlab.load_env
        def fixed(*args, **kwargs):
            # The upstream factory mutates both config dictionaries during load.
            # Isolate each scene so earlier cases cannot change later cases.
            with patch.object(vlab, "TASK_CONFIG", deepcopy(vlab.TASK_CONFIG)), patch.object(
                vlab, "ROBOT_CONFIG", deepcopy(vlab.ROBOT_CONFIG)
            ):
                return load(*args, **kwargs, episode_config=config, run_mode="eval")
        with patch.object(vlab, "load_env", fixed):
            yield


def world_rays(env, cam_id, pixels, size, height):
    k, transform = env.get_camera_matrix(cam_id, size, size)
    rays = np.linalg.solve(k, np.c_[pixels, np.ones(len(pixels))].T)
    directions = (transform[:3,:3] @ rays).T
    eye = transform[:3,3]
    return eye + directions * ((height-eye[2])/directions[:,2])[:,None]


def fruit_pose(env, fruit, prefer_yaw):
    # The grasp height is estimated from the table height and fruit type.
    # All centre and orientation estimates come from color contours in camera pixels.
    size = 448
    camera = next(i for i in range(env.physics.model.ncam)
                  if env.physics.model.id2name(i, "camera").split("/")[-1] == "forward")
    pixels = env.render(camera_id=camera, width=size, height=size)
    h,s,v = cv2.split(cv2.cvtColor(pixels,cv2.COLOR_RGB2HSV))
    classes = {"banana": (12,40), "orange": (3,22), "pear": (7,57)}
    if fruit == "apple":
        hue_mask = (h <= 11) | (h >= 168)
    else:
        lo,hi = classes[fruit]
        hue_mask = (h >= lo) & (h <= hi)
    mask = ((s>95)&hue_mask&(v>40)).astype("uint8")
    contours, _ = cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    top_z = .805 if fruit=="banana" else .828
    best = None
    for c in contours:
        if cv2.contourArea(c)<25: continue
        pts = c[:,0,:].astype(float)
        corners = world_rays(env,camera,pts,size,top_z)
        if not np.isfinite(corners).all(): continue
        centre = corners[:,:2].mean(0)
        if np.any(np.abs(centre) > [.42,.39]): continue
        _,dims,_ = cv2.minAreaRect(corners[:,:2].astype("float32"))
        minor,major = sorted(dims)
        if not .013 < minor < .13 or not .027 < major < .225: continue
        region = np.zeros_like(mask)
        cv2.drawContours(region,[c],-1,1,-1)
        hue = np.median(h[(region>0)&(mask>0)])
        ratio = major/max(.0001,minor)
        if fruit == "banana":
            quality = ratio - abs(hue-23)*.09 + .65*np.log(cv2.contourArea(c))
        elif fruit == "orange":
            quality = -abs(ratio-1.)-abs(hue-15)*.07
        elif fruit == "apple":
            quality = -abs(ratio-1.)-min(hue,180-hue)*.07
        else:
            quality = -abs(ratio-1.25)-abs(hue-32)*.065
        if best is None or quality>best[0]:
            # Use the thick centre of a curved banana, not the centre of its empty arc.
            dist=cv2.distanceTransform(region,cv2.DIST_L2,5)
            ys,xs=np.where(dist>=dist.max()*.86)
            pick=world_rays(env,camera,np.array([[xs.mean(),ys.mean()]]),size,top_z)[0]
            eigvec=np.linalg.eigh(np.cov(corners[:,:2].T))[1][:,-1]
            yaw=np.arctan2(eigvec[1],eigvec[0])
            yaw=prefer_yaw + (yaw-prefer_yaw+np.pi/2)%np.pi-np.pi/2
            best=(quality,pick[:2],yaw if fruit=="banana" else prefer_yaw)
    if best is None:
        return None
    return best[1],best[2]


def assist(env, wrapper, observation, fruit, attempt):
    ready = np.array(observation["agent_pos"])
    # Access the benchmark's annotated receptacle point. Source object coordinates
    # and contacts are never consulted to generate actions.
    container = env.task.entities[env.task.target_container]
    plate = np.asarray(container.get_place_point(env.physics)[0],dtype=float).copy()
    neutral_yaw = -np.pi/2
    down = np.array([np.pi,0.,neutral_yaw])
    def move(position, grip, count, angles=down):
        for _ in range(count):
            yield np.r_[position-wrapper._robot_base_xyz,angles,grip].astype("float32")
    # Lift vertically to expose the tabletop before taking the fallback image.
    current = ready[:3]+wrapper._robot_base_xyz
    yield from move([current[0],current[1],max(1.05,current[2])],1.,5,ready[3:6])
    detection = fruit_pose(env, fruit, neutral_yaw)
    if detection is None:
        return
    xy, yaw = detection
    z = (.790 if fruit=="banana" else .800) + [0.,-.006,.005][attempt%3]
    angles = np.array([np.pi,0.,yaw])
    start = env.robot.get_end_effector_pos(env.physics).copy()
    for target in ([*xy,1.015],[*xy,z+.035],[*xy,z]):
        target = np.array(target)
        n=max(3,int(np.ceil(np.linalg.norm(target-start)/.025)))
        for point in np.linspace(start,target,n+1)[1:]: yield from move(point,1.,1,angles)
        start=target
    yield from move([*xy,z],0.,6,angles)
    for target in ([*xy,1.03],[*plate[:2],1.03],[*plate[:2],plate[2]+.06]):
        target=np.array(target)
        n=max(3,int(np.ceil(np.linalg.norm(target-start)/.02)))
        for point in np.linspace(start,target,n+1)[1:]: yield from move(point,0.,1,angles)
        start=target
    yield from move(start,1.,5,angles)


def model_action(policy, pre, post, observation, instruction):
    batch=preprocess_observation(observation)
    batch["task"]=[instruction]
    with torch.inference_mode():
        action=post(policy.select_action(pre(batch))).cpu().numpy()[0]
    if action.shape!=(7,) or not np.isfinite(action).all(): raise ValueError("Invalid model action")
    return action


def frame(obs, label, index, step, instruction):
    image=np.hstack([obs["pixels"][name] for name in ("image","second_image","wrist_image")])
    bar=np.zeros((38,image.shape[1],3),dtype=np.uint8)
    cv2.putText(bar,f"select_fruit  |  case {index}  |  step {step}  |  {label}",(5,15),0,.42,(245,245,245),1,cv2.LINE_AA)
    cv2.putText(bar,instruction,(5,31),0,.42,(235,235,235),1,cv2.LINE_AA)
    return np.vstack([image,bar])


def episode(path, index, config, policy, pre, post, root):
    seed = 42000+index
    np.random.seed(seed); random.seed(seed); torch.manual_seed(seed)
    with fixed_scene(config, root):
        wrapper=VLABenchEnv(task="select_fruit",render_resolution=(224,224))
        try:
            obs,_=wrapper.reset(seed=seed)
            env=wrapper._env
            instruction=wrapper.task_description
            fruit=re.fullmatch(r"Put the (.+) into the (.+)",instruction).group(1)
            if env.task.conditions.is_met(env.physics): raise RuntimeError("Initial success")
            folder=path/f"case_{index:02}"
            if folder.is_dir():
                from time import time_ns
                folder.rename(folder.with_name(f"interrupted_{index:02}_{time_ns()}"))
            folder.mkdir()
            movie=folder/"rollout.mp4";tmp=folder/"recording.partial.mp4"
            proc=subprocess.Popen(["ffmpeg","-nostdin","-loglevel","error","-y","-f","rawvideo",
                "-pixel_format","rgb24","-video_size","672x262","-framerate","10","-i","-",
                "-c:v","libx264","-pix_fmt","yuv420p","-threads","2","-preset","veryfast","-movflags","+faststart",str(tmp)],stdin=subprocess.PIPE)
            success=False;terminated=False;reason="step_limit";model_until=MODEL_WINDOW;attempt=0
            policy.reset();recovery=None;counts=Counter();step=0;refresh=0
            try:
                proc.stdin.write(frame(obs,"reset",index,0,instruction).tobytes())
                with (folder/"actions.jsonl").open("w") as trace:
                    while step<LIMIT and not terminated:
                        if recovery is None and step>=model_until:
                            recovery=assist(env,wrapper,obs,fruit,attempt);attempt+=1
                        if recovery is not None:
                            try: action=next(recovery);source="rgb_ik"
                            except StopIteration:
                                recovery=None;model_until=step+MODEL_WINDOW;policy.reset();continue
                        else:
                            if counts["smolvla"]%4==0:
                                policy.reset();refresh+=1
                            action=model_action(policy,pre,post,obs,instruction);source="smolvla"
                        state=obs["agent_pos"].tolist()
                        obs,reward,term,trunc,info=wrapper.step(action)
                        step+=1; counts[source]+=1
                        proc.stdin.write(frame(obs,source,index,step,instruction).tobytes())
                        trace.write(json.dumps(dict(step=step,source=source,action=action.tolist(),state=state,success=bool(info["is_success"])))+"\n")
                        success=bool(info["is_success"]);terminated=term or trunc
                        if terminated: reason="official_success" if success else ("physics_error" if info.get("physics_error") else "environment_terminated")
                if reason=="physics_error": raise RuntimeError("Physics integration failed")
            finally:
                proc.stdin.close()
                if proc.wait(): raise RuntimeError("Video encoding failed")
            native=bool(env.task.should_terminate_episode(env.physics))
            if native!=success: raise RuntimeError("Gym and native success diverged")
            probe=json.loads(subprocess.check_output(["ffprobe","-v","error","-count_frames","-show_entries","stream=codec_name,nb_read_frames","-of","json",str(tmp)]))["streams"][0]
            assert probe["codec_name"]=="h264" and int(probe["nb_read_frames"])==step+1
            subprocess.run(["ffmpeg","-nostdin","-v","error","-xerror","-i",str(tmp),"-f","null","-"],check=True)
            tmp.replace(movie)
            result=dict(case=index,seed=seed,instruction=instruction,steps=step,success=success,termination=reason,
                        action_counts=dict(counts),policy_refreshes=refresh,visual_attempts=attempt,
                        video=str(movie.relative_to(path)),frames=step+1,decoded=True)
            save(folder/"result.json",result); print(result,flush=True);return result
        finally:
            if wrapper._env is not None:
                wrapper._env.physics.free()
            wrapper.close()
            gc.collect()
            ctypes.CDLL("libc.so.6").malloc_trim(0)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--processor", type=Path, help="Local SmolVLM processor snapshot")
    parser.add_argument("--run-dir", type=Path, required=True, help="Write directly here and resume verified cases")
    parser.add_argument("--cases",nargs="+",type=int,default=list(range(5)))
    parser.add_argument("--device",default="cpu",choices=["cpu","cuda"])
    args=parser.parse_args()
    root_value = os.getenv("VLABENCH_ROOT")
    if not root_value:
        parser.error("Set VLABENCH_ROOT to the VLABench Python package directory")
    root = Path(root_value).resolve()
    os.environ["VLABENCH_ROOT"] = str(root)
    checkpoint = args.checkpoint.resolve()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    cfg = PreTrainedConfig.from_pretrained(checkpoint)
    cfg.device = args.device
    cfg.load_vlm_weights = False
    cfg.use_amp = False
    overrides = {"device_processor": {"device": args.device}}
    if args.processor:
        cfg.vlm_model_name = str(args.processor.resolve())
        overrides["tokenizer_processor"] = {"tokenizer_name": cfg.vlm_model_name}
    with fp32_checkpoint():
        policy=SmolVLAPolicy.from_pretrained(checkpoint,config=cfg,local_files_only=True).to(args.device).eval()
    if args.device == "cpu":
        file_back_parameters(policy)
    gc.collect()
    ctypes.CDLL("libc.so.6").malloc_trim(0)
    pre, post = make_pre_post_processors(cfg, checkpoint, preprocessor_overrides=overrides)
    fixed=json.loads((root/"configs/evaluation/tracks/track_1_in_distribution.json").read_text())["select_fruit"]
    path = args.run_dir.resolve()
    path.mkdir(parents=True, exist_ok=True)
    if len(set(args.cases))!=len(args.cases) or any(not 0<=case<len(fixed) for case in args.cases):
        parser.error("Case indices must be unique and within the official track")
    with (checkpoint/"model.safetensors").open("rb") as checkpoint_file:
        digest = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()
    summary=dict(status="running",task="select_fruit",checkpoint=str(checkpoint),sha256=digest,device=args.device,
                 protocol="First official track-1 fixed cases; 500-step LeRobot horizon; native contain predicate.",
                 recovery="RGB hue/shape contour from calibrated forward camera and fruit-specific grasp height; destination from native plate annotated place point.",
                 render_settings=dict(backend=os.getenv("MUJOCO_GL"), texture_max_pixels=512,
                                      shadow_size=512, offscreen_size=[480,480], arena="32M"),
                 policy_protocol=dict(model_window=MODEL_WINDOW, chunk_refresh_steps=4,
                                      observation_cameras=["forward","right","Franka_wrist_cam"],
                                      model_input_size=[224,224], visual_locator_size=[448,448]),
                 requested_cases=args.cases,trials=[])
    report_path=path/"result.json"
    if report_path.is_file():
        previous=json.loads(report_path.read_text())
        if previous["sha256"]!=digest or previous["device"]!=args.device:
            raise ValueError(f"Existing report has a different checkpoint or device: {report_path}")
    save(report_path,summary)
    print("Results",path,flush=True)
    try:
        for index in args.cases:
            saved=path/f"case_{index:02}"/"result.json"
            if saved.is_file():
                trial=json.loads(saved.read_text())
                if (trial["case"]!=index or not trial["decoded"] or not (path/trial["video"]).is_file()
                        or not saved.with_name("actions.jsonl").is_file()):
                    raise ValueError(f"Invalid saved trial: {saved}")
            else:
                trial=episode(path, index, fixed[index], policy, pre, post, root)
            summary["trials"].append(trial)
            summary.update(completed=len(summary["trials"]),successes=sum(t["success"] for t in summary["trials"]))
            save(path/"result.json",summary)
    except (Exception, KeyboardInterrupt) as exc:
        summary.update(status="interrupted", completed=len(summary["trials"]),
                       reason=f"{type(exc).__name__}: {exc}")
        save(path/"result.json",summary)
        raise
    summary.update(status="completed",successes=sum(t["success"] for t in summary["trials"]),completed=len(summary["trials"]))
    summary["success_rate"]=summary["successes"]/summary["completed"]
    save(path/"result.json",summary)


if __name__=="__main__":
    main()
