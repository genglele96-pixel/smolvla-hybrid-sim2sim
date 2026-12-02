"""Serve the fine-tuned dual-Panda SmolVLA to simulator clients over loopback."""
import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.utils.constants import ACTION, OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS, OBS_STATE
from peft import PeftModel

from dual_franka.phase import RECIPE
from dual_franka.protocol import ADAPTER_SHA256, BASE_REVISION, robotwin_root

CAMERAS = ('head_camera', 'left_camera', 'right_camera')
CHUNK_SIZE = 8
EXECUTE_STEPS = 4
JOINT_LIMIT_RAD = .16


def load_base_policy(base, device, image_size, chunk_size=CHUNK_SIZE):
    config = PreTrainedConfig.from_pretrained(base)
    config.device = 'cpu'
    config.vlm_model_name = str(base / 'processor')
    config.load_vlm_weights = False
    config.input_features[OBS_STATE] = PolicyFeature(FeatureType.STATE, (16,))
    config.output_features[ACTION] = PolicyFeature(FeatureType.ACTION, (16,))
    config.chunk_size = config.n_action_steps = chunk_size
    config.resize_imgs_with_padding = (image_size, image_size)
    policy = SmolVLAPolicy.from_pretrained(base, config=config, strict=True, local_files_only=True)
    policy.to(device)
    config.device = device
    config.pretrained_path = base
    config.load_vlm_weights = True
    return policy, config, policy.model.vlm_with_expert.processor.tokenizer


def encode_observation(images, state, instruction, tokenizer, config, stats, device):
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError('SmolVLA requires a natural-language task instruction')
    tokens = tokenizer(instruction.strip() + '\n', return_tensors='pt', padding='max_length',
                       truncation=True, max_length=config.tokenizer_max_length)
    batch = {OBS_LANGUAGE_TOKENS: tokens.input_ids, OBS_LANGUAGE_ATTENTION_MASK: tokens.attention_mask.bool()}
    state = np.asarray(state, dtype=np.float32)
    if state.shape != (16,) or not np.isfinite(state).all():
        raise ValueError('Expected 16 finite dual-Panda joint and gripper values')
    mean, std = stats['state']
    batch[OBS_STATE] = torch.from_numpy((state - mean) / std)[None]
    for index, rgb in enumerate(images, start=1):
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError(f'Camera {index} requires HWC uint8 RGB')
        chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))
        batch[f'observation.images.camera{index}'] = torch.from_numpy(chw).float()[None] / 255
    return {name: tensor.to(device) for name, tensor in batch.items()}


def panda_joint_limits():
    robot = ET.parse(robotwin_root() / 'assets/embodiments/franka-panda/panda.urdf').getroot()
    limits = [robot.find(f"joint[@name='panda_joint{i}']/limit") for i in range(1, 8)]
    return np.array([(float(limit.get('lower')), float(limit.get('upper'))) for limit in limits],
                    dtype=np.float32).T


def instruction_side(instruction):
    words = instruction.lower().split()
    sides = [side for side in ('left', 'right') if side in words]
    if len(sides) != 1:
        raise ValueError('The subtask instruction must specify exactly one arm')
    return 0 if sides[0] == 'left' else 8


def execution_chunk(absolute, current, start, limits):
    arms = (start,) if start is not None else (0, 8)
    limited = np.repeat(current[None], len(absolute), axis=0)
    previous = current
    for target, action in zip(absolute, limited):
        for offset in arms:
            joints = slice(offset, offset + 7)
            jaw = offset + 7
            goal = np.clip(target[joints], *limits)
            action[joints] = previous[joints] + np.clip(goal - previous[joints],
                                                       -JOINT_LIMIT_RAD, JOINT_LIMIT_RAD)
            action[jaw] = np.clip((float(target[jaw]) - .10) / .80, 0, 1)
        previous = action
    return limited


class FrankaPolicy:
    def __init__(self, base, checkpoint, device, expected_sha):
        report = json.loads((checkpoint / 'report.json').read_text())
        if (report['task'], report['revision'], report['recipe']) != ('blocks_ranking_rgb', BASE_REVISION, RECIPE):
            raise ValueError('Expected the sequential RGB Franka adapter and the pinned base revision')
        if (tuple(report['camera_order']) != CAMERAS
                or (report['chunk_size'], report['denoising_steps']) != (CHUNK_SIZE, 1)):
            raise ValueError('Checkpoint camera order, action horizon or denoising steps differ from the protocol')
        self.stats = {}
        for name in ('state', 'action'):
            pair = np.asarray(report['stats'][name], dtype=np.float32)
            if pair.shape != (2, 16) or not np.isfinite(pair).all() or (pair[1] <= 0).any():
                raise ValueError(f'Invalid {name} normalization')
            self.stats[name] = pair
        self.adapter_sha = hashlib.sha256((checkpoint / 'adapter/adapter_model.safetensors').read_bytes()).hexdigest()
        if self.adapter_sha != expected_sha:
            raise ValueError(f'Expected adapter SHA-256 {expected_sha}, got {self.adapter_sha}')
        self.limits = panda_joint_limits()
        model, self.config, self.tokenizer = load_base_policy(base, device, report['image_size'])
        self.config.num_steps = 1
        self.policy = PeftModel.from_pretrained(model, checkpoint / 'adapter', local_files_only=True).eval()
        self.device = device

    def describe(self):
        return dict(base_revision=BASE_REVISION, adapter_sha256=self.adapter_sha, execute_steps=EXECUTE_STEPS,
                    state_dim=16, action_dim=16, chunk_size=CHUNK_SIZE, device=self.device,
                    camera_order=['cam_head', 'cam_left_wrist', 'cam_right_wrist'], action_type='joint',
                    policy='SmolVLA', task='blocks_ranking_rgb', recipe=RECIPE,
                    joint_target_limit_rad=JOINT_LIMIT_RAD, absolute_joint_limits='Franka Panda URDF',
                    inactive_arm='held during each RGB subtask')

    @torch.inference_mode()
    def infer(self, images, state, instruction):
        self.policy.reset()
        state = np.asarray(state, dtype=np.float32)
        batch = encode_observation(images, state, instruction, self.tokenizer, self.config, self.stats, self.device)
        noise = torch.zeros((1, CHUNK_SIZE, self.config.max_action_dim), device=self.device)
        raw = self.policy.predict_action_chunk(batch, noise=noise)[0].float().cpu().numpy()
        mean, std = self.stats['action']
        actions = raw * std + mean
        if actions.shape != (CHUNK_SIZE, 16) or not np.isfinite(actions).all():
            raise RuntimeError('Invalid SmolVLA action chunk')
        return execution_chunk(actions[:EXECUTE_STEPS], state, instruction_side(instruction), self.limits)


class Handler(BaseHTTPRequestHandler):
    def reply(self, obj, status=200):
        body = json.dumps(obj, allow_nan=False).encode()
        self.send_response(status)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/health':
            self.reply(self.server.model.describe())
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path != '/infer':
            return self.send_error(404)
        try:
            size = int(self.headers.get('Content-Length', 0))
        except ValueError:
            return self.send_error(400)
        if not 0 < size <= 12 * 1024**2:
            return self.send_error(413)
        model = self.server.model
        try:
            with np.load(io.BytesIO(self.rfile.read(size)), allow_pickle=False) as obs:
                images = [obs[name] for name in ('head', 'left', 'right')]
                actions = model.infer(images, obs['state'], obs['instruction'].item())
        except (KeyError, ValueError, TypeError) as error:
            return self.reply(dict(error=str(error)), 400)
        self.reply(dict(actions=actions.tolist(), adapter_sha256=model.adapter_sha))

    def log_message(self, format, *args):
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True, help='Pinned base snapshot with processor/ files')
    parser.add_argument('--checkpoint', type=Path, required=True, help='Directory containing report.json and adapter/')
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--port', type=int, default=18241)
    parser.add_argument('--adapter-sha256', default=ADAPTER_SHA256)
    args = parser.parse_args()
    torch.set_num_threads(3)
    model = FrankaPolicy(args.base.resolve(), args.checkpoint.resolve(), args.device, args.adapter_sha256)
    with HTTPServer(('127.0.0.1', args.port), Handler) as server:
        server.model = model
        print('Ready', server.server_address, model.describe(), flush=True)
        server.serve_forever()


if __name__ == '__main__':
    main()
