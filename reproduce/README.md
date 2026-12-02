# Reproduce the closed-loop rollouts

The evaluation programs use local simulator installations, one loopback SmolVLA service for the five dual-Panda tasks, and an independent single-Panda policy for VLABench. The original RoboTwin RGB-ranking rollouts supply the recorded spawn poses and paired outcomes for the MuJoCo study. The figure script uses the exported results alone.

| Simulator | Upstream revision | Rendering in the reported runs | Cases |
| --- | --- | --- | --- |
| RoboTwin 2.0 | `ea8b21121ebb3cd201ff5b3fe361944ac94eda3f` | SAPIEN 3.0.0b1 native Windows raster compatibility | Seeds 110000–110049 for each of `stack_blocks_two` and `blocks_ranking_size` |
| ManiSkill | `a4a4f9272ad64b1564035874b605ceb687b63ed8` | SAPIEN 3.0.3, minimal shaders, CPU rendering and CPU PhysX | Seeds 100100–100149 for each of `TwoRobotPickCube-v1` and `TwoRobotStackCube-v1` |
| MuJoCo | `mujoco==3.2.2` | Mesa OSMesa, software rendering | Paired RoboTwin RGB-ranking seeds 100000–100049 |
| VLABench | `cf588fe60c0c7282174fe979f5913170cfe69017` | MuJoCo 3.2.2, dm-control 1.0.22, OSMesa | `select_fruit`, Track 1 in-distribution cases 0–49 |

The reported RoboTwin results use a rasterized reconstruction with the benchmark's goal predicates and control-step budgets. The compatibility scene samples its own deterministic layouts. The reported benchmark conditions and model inputs are described in the [study README](../README.md).

## Dependencies and assets

Use commands from the repository root. Install FFmpeg with the libx264 encoder and verify that both `ffmpeg` and `ffprobe` are on the simulator interpreter's PATH. On Linux, install Mesa's `libosmesa6` and `mesa-vulkan-drivers` for software rendering. Clone the upstream checkouts beside or outside this repository and set the shell variables to match.

```bash
git clone https://github.com/RoboTwin-Platform/RoboTwin.git ../RoboTwin
git -C ../RoboTwin checkout ea8b21121ebb3cd201ff5b3fe361944ac94eda3f
git clone https://github.com/mani-skill/ManiSkill.git ../ManiSkill
git -C ../ManiSkill checkout a4a4f9272ad64b1564035874b605ceb687b63ed8
git clone https://github.com/OpenMOSS/VLABench.git ../VLABench
git -C ../VLABench checkout cf588fe60c0c7282174fe979f5913170cfe69017

export ROBOTWIN_ROOT="$(realpath ../RoboTwin)"
export MANISKILL_REPO="$(realpath ../ManiSkill)"
export VLABENCH_REPO="$(realpath ../VLABench)"
export VLABENCH_ROOT="$VLABENCH_REPO/VLABench"
```

Use the RoboTwin asset installer to populate `assets/embodiments/franka-panda`. Use the VLABench asset installer to populate `VLABench/assets`, then obtain the Track 1 evaluation episodes through the upstream setup instructions if the track JSON is absent. The MuJoCo experiment uses `franka_emika_panda/panda.xml` and its sibling `assets` directory from VLABench alongside the RoboTwin Panda configuration and URDF. [RoboTwin asset installation](https://robotwin-platform.github.io/doc/usage/robotwin-install.html#4-download-assets-robotwin-od-texture-library-and-embodiments) · [VLABench installation and evaluation episodes](https://github.com/OpenMOSS/VLABench)

Use separate environments for the simulator bindings and the policy. From each activated environment, substitute the relevant Python path in the commands below.

| Shell variable | Python | Python packages |
| --- | --- | --- |
| `POLICY_PY` | 3.10 | `torch==2.7.1`, `torchvision==0.22.1`, `lerobot[smolvla]==0.4.4`, `transformers==4.57.1`, `peft==0.18.1`, `numpy==1.26.4` |
| `ROBOTWIN_PY` | 3.9 on Windows | `sapien==3.0.0b1`, `numpy==1.26.4`, `opencv-python==4.11.0.86`, `PyYAML` |
| `MUJOCO_PY` | 3.10 | `mujoco==3.2.2`, `numpy==1.25.0`, `scipy==1.15.3`, `opencv-python==4.11.0.86`, `PyYAML` |
| `MANISKILL_PY` | 3.12 | Editable install of the pinned ManiSkill checkout with `sapien==3.0.3`, `torch==2.7.1`, `numpy==1.26.4`, `opencv-python==4.11.0.86` |
| `VLABENCH_PY` | 3.12 | Commands in the VLABench section |

For the CUDA policy environment on the GTX 1650 Ti, install a driver-compatible CUDA build of Torch before LeRobot. The dual-Panda policy environment uses Torch 2.7.1 with CUDA 12.6. The policy also accepts `--device cpu`. For RoboTwin, Vulkan raster graphics must be available to the simulator process. The published run used native Windows SAPIEN and WSL inference. Hardware and driver differences can change simulated contact outcomes.

## Dual-Panda inference

Download the pinned base model and its SmolVLM processor files, then extract the evaluated LoRA checkpoint so its directory contains `report.json` and `adapter/`. The adapter's SHA-256 is `826514c1e66230dd2e06453648143cb4d085ddce2ea3c01035aa800fa7196639`. [Study release and robotwin-rgb-lora.zip](https://github.com/genglele96-pixel/smolvla-hybrid-sim2sim/releases/tag/v1.0.0) · [Base checkpoint](https://huggingface.co/lerobot/smolvla_base) · [Processor](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct)

The dual-Panda adapter was trained on the official 50 clean Franka demonstrations for `blocks_ranking_rgb`, with 40 episodes used for training and 10 held out for offline validation. Training used 1,600 initial rank-16 LoRA updates and 1,200 further updates with color- and arm-specific language and sampling around grasp and release events. The release includes the evaluated adapter and the episode split in `report.json`. [RoboTwin Franka demonstration collection](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/main/dataset/blocks_ranking_rgb)

```bash
mkdir -p checkpoints
hf download lerobot/smolvla_base --revision 5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6 \
  --include config.json model.safetensors --local-dir checkpoints/smolvla_base
hf download HuggingFaceTB/SmolVLM2-500M-Video-Instruct \
  --revision 4cde9d208e19519c36917aa170fffc7e381aa0ad \
  --include '*.json' '*.txt' --local-dir checkpoints/smolvla_base/processor
curl -fL https://github.com/genglele96-pixel/smolvla-hybrid-sim2sim/releases/download/v1.0.0/robotwin-rgb-lora.zip \
  -o checkpoints/robotwin-rgb-lora.zip
unzip checkpoints/robotwin-rgb-lora.zip -d checkpoints

"$POLICY_PY" reproduce/serve_franka.py --base checkpoints/smolvla_base \
  --checkpoint checkpoints/robotwin-rgb-lora --device cuda
```

Wait for `Ready`, then run the simulators in a second terminal. Use their default port 18241 or pass the service URL to each runner. With a Windows simulator and a WSL service, verify that `http://127.0.0.1:18241/health` is reachable from Windows via WSL localhost forwarding. The service inputs are three RGB images in head, left wrist, right wrist order, two 7-joint Panda vectors with one normalized gripper value per arm, and a subtask instruction. It returns four 16-value joint targets from an eight-target prediction. The command limiter holds the inactive arm and caps active joint changes at 0.16 rad per target.

### RoboTwin clean block tasks

```bash
"$ROBOTWIN_PY" reproduce/run_robotwin.py --task stack_blocks_two \
  --episodes 50 --out runs/robotwin
"$ROBOTWIN_PY" reproduce/run_robotwin.py --task blocks_ranking_size \
  --episodes 50 --out runs/robotwin
```

For native Windows, set `$env:ROBOTWIN_ROOT` in PowerShell, use the Windows Python interpreter and paths, and pass `--ffmpeg-bin` if the executables are outside PATH. These policies use known cube sizes and support heights for camera back-projection. Object poses from the simulator inform subtask progress, arm selection, and the stacking destination. The predicates evaluate the stack geometry or ordered gaps and the gripper commands.

On the test workstation, the native Windows raster renderer met the SAPIEN 3.0.0b1 requirements. The WSL Mesa Vulkan stack returned `ErrorExtensionNotPresent` on renderer creation.

### ManiSkill bimanual tasks

```bash
"$MANISKILL_PY" -m pip install -e "$MANISKILL_REPO" 'sapien==3.0.3' 'numpy==1.26.4'
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json LP_NUM_THREADS=2 \
  "$MANISKILL_PY" reproduce/run_maniskill.py --seeds $(seq 100100 100149) --output runs/maniskill
```

Replace the Mesa Vulkan ICD file path if the distribution installs it elsewhere. The runner uses calibrated RGB localization with tabletop geometry, native robot kinematics, the fixed handoff geometry, and task flags for phase progression and terminal success. Specify a single `--task` to run only one of the two tasks.

### MuJoCo RGB ranking

```bash
MUJOCO_GL=osmesa LP_NUM_THREADS=2 "$MUJOCO_PY" reproduce/run_mujoco.py \
  --panda "$VLABENCH_ROOT/assets/robots/franka_emika_panda/panda.xml" \
  --reference results/robotwin_rgb_reference.json --episodes 50 --out runs/mujoco
```

The paired JSON provides the source seed, three spawn coordinates, yaw and cube size, and the paired RoboTwin outcome. The runner builds dynamic cubes, runs contact physics, and records a new action trace. Phase progression checks simulated object poses for lifting and placement. The final test evaluates RGB order, adjacent X and Y gaps, and two open grippers.

### VLABench fruit selection

Use a separate Linux Python 3.12 environment with LeRobot's VLABench integration. The legacy requirements file in VLABench pins an earlier LeRobot version. The following installs the pinned environment with separately selected dependencies.

```bash
"$VLABENCH_PY" -m pip install 'torch==2.7.1' 'torchvision==0.22.1'
"$VLABENCH_PY" -m pip install 'lerobot[smolvla,dataset]==0.7.0' 'torchcodec==0.5.0' \
  'mujoco==3.2.2' 'dm-control==1.0.22' 'open3d==0.19.0' 'numpy==2.2.6' \
  colorlog scikit-learn openai gdown h5py gym mediapy \
  'git+https://github.com/motion-planning/rrt-algorithms.git@14e47963780affe3ff3bb9fc33a4b14e1a733e85' \
  -e "$VLABENCH_REPO"

hf download lerobot/smolvla_vlabench --revision 7ef370813eb35823caa94088b50f5389a51e4c47 \
  --local-dir checkpoints/smolvla_vlabench

MUJOCO_GL=osmesa LP_NUM_THREADS=2 "$VLABENCH_PY" reproduce/run_vlabench.py \
  --checkpoint checkpoints/smolvla_vlabench --processor checkpoints/smolvla_base/processor \
  --device cpu --cases $(seq 0 49) \
  --run-dir runs/vlabench
```

The full VLABench checkpoint has SHA-256 `94b2cc4047e38b20b9abb929e9600b00da12104161c749c7e505c8587fb23e24`. Its front, right and wrist RGB inputs and single-arm end-effector representation are specific to its training interface. Localization uses fruit-specific color contours, including a red hue mask for apples. The recovery obtains the destination from the plate's annotated placement point. The environment supplies the containment outcome under its native termination predicate, with a 500-step limit. [LeRobot VLABench checkpoint](https://huggingface.co/lerobot/smolvla_vlabench) · [LeRobot VLABench integration](https://huggingface.co/docs/lerobot/vlabench)

## Run a small batch first

Use `--episodes 1`, `--seeds 100100`, and `--cases 0` for initial runs. Each task saves per-trial JSON, an action trace, and an H.264 MP4 alongside its aggregate `result.json`. Reusing a run directory continues from previously completed cases using the same checkpoint and protocol. Use separate output directories when changing the backend or checkpoint.
