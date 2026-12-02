"""Apply local VLABench compatibility fixes while running LeRobot evaluation."""
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from weakref import proxy
import xml.etree.ElementTree as ET


TRAINING_CAMERAS = ("forward", "right", "Franka_wrist_cam")


def write_arena(source, destination):
    tree = ET.parse(source)
    # The original 5000M arena also affects allocations made by the IK solver.
    # These three tabletop tasks fit in a much smaller arena.
    tree.getroot().find("size").set("memory", "128M")
    for include in tree.getroot().findall("include"):
        include.set("file", str((source.parent / include.attrib["file"]).resolve()))
    tree.write(destination, encoding="utf-8")


@contextmanager
def local_cameras():
    import numpy as np
    import VLABench.envs as vlab

    load_env = vlab.load_env
    source = Path(vlab.__file__).resolve().parents[1] / "assets/base/default.xml"

    @wraps(load_env)
    def load_with_training_cameras(*args, **kwargs):
        kwargs.setdefault("xml_file", str(arena))
        env = load_env(*args, **kwargs)
        names = [env.physics.model.id2name(i, "camera") for i in range(env.physics.model.ncam)]
        camera_ids = []
        for expected in TRAINING_CAMERAS:
            matches = [i for i, name in enumerate(names) if name and name.split("/")[-1] == expected]
            if len(matches) != 1:
                env.close()
                raise ValueError(f"Expected one camera named {expected!r}, found {names}")
            camera_ids.append(matches[0])

        # LeRobot only uses RGB and the end-effector state for this checkpoint.
        # Render at the source resolution and let the wrapper resize as usual.
        current_env = proxy(env)

        def get_observation(require_pcd=False):
            return {
                "rgb": np.stack([current_env.render(camera_id=i, **current_env.render_options)
                                 for i in camera_ids]),
                "ee_state": current_env.robot.get_ee_state(current_env.physics),
            }

        env.get_observation = get_observation
        print(f"VLABench policy cameras: {[names[i] for i in camera_ids]} (ids {camera_ids})", flush=True)
        return env

    with TemporaryDirectory(prefix="vlabench_eval_") as folder:
        arena = Path(folder) / "default.xml"
        write_arena(source, arena)
        with patch.object(vlab, "load_env", load_with_training_cameras):
            yield


@contextmanager
def fp32_checkpoint():
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    initialize = SmolVLAPolicy.__init__

    @wraps(initialize)
    def initialize_in_fp32(policy, config, **kwargs):
        initialize(policy, config, **kwargs)
        # The VLM text configuration can initialize the action expert in BF16.
        # Cast on CPU before the checkpoint tensors are applied.
        policy.float()
        print("SmolVLA inference parameters initialized in FP32", flush=True)

    with patch.object(SmolVLAPolicy, "__init__", initialize_in_fp32):
        yield
