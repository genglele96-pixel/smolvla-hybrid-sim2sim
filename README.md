# Hybrid SmolVLA Control Across Robot Simulators

[中文版](README.zh-CN.md) · [Reproduction](reproduce/README.md) · [Data](results/episodes.csv) · [Release artifacts](https://github.com/genglele96-pixel/smolvla-hybrid-sim2sim/releases/tag/v1.0.0)

We evaluate a hybrid controller that combines **SmolVLA, calibrated RGB localization, and inverse kinematics (IK)** on six tabletop manipulation tasks. The study comprises 300 closed-loop trials across RoboTwin, ManiSkill, VLABench, and a custom MuJoCo environment. A matched set of 50 RGB block-ranking layouts supports a RoboTwin–MuJoCo sim-to-sim comparison. Each trial records its terminal score, control steps, action sources, and rollout video.

## Results

![Success rates on six tasks, with 95% Wilson intervals](figures/task_success.png)

**Figure 1.** Success fractions and 95% Wilson score intervals for 50 trials per task. VLABench uses the 50 fixed Track 1 fruit scenes. The intervals summarize finite-sample uncertainty under a binomial model. The tasks have distinct scene distributions, controllers, and success criteria. [PDF](figures/task_success.pdf) · [SVG](figures/task_success.svg)

| Simulator | Task | Successful / evaluated | Mean control steps | SmolVLA / assisted steps |
| --- | --- | ---: | ---: | ---: |
| RoboTwin | Stack Blocks Two | 48/50 (96%) | 332.60 | 10,517 / 6,113 |
| RoboTwin | Blocks Ranking Size | 13/50 (26%) | 1,065.68 | 42,296 / 10,988 |
| ManiSkill | TwoRobotStackCube-v1 | 42/50 (84%) | 90.26 | 400 / 4,113 |
| ManiSkill | TwoRobotPickCube-v1 | 50/50 (100%) | 81.28 | 400 / 3,664 |
| VLABench | Select Fruit | 15/50 (30%) | 388.92 | 3,825 / 15,621 |
| MuJoCo | Blocks Ranking RGB | 49/50 (98%) | 323.84 | 10,465 / 5,727 |

Means include all completed trials. A control step follows the simulator-specific command interval and differs from a physics substep. Action attribution counts commands applied to the simulator. Successful manipulation can depend on a short sequence of assisted actions. [Action attribution figure](figures/control_attribution.pdf) · [Full JSON](results/summary.json)

### Paired RGB ranking

The two simulators share the 50 recorded block layouts, including centers, sizes, and yaw, and apply the same geometric terminal criteria. The historical RoboTwin batch achieved 45/50 and the MuJoCo experiment achieved 49/50. Both passed on 44 layouts. Five passed only in MuJoCo, and one passed only in RoboTwin. Simulators differ in rendering, contact dynamics, and low-level motion execution. The comparison measures transfer of a hybrid controller with simulator-specific adaptations. The RoboTwin reference batch is additional to the 300 trials in the main table. [Paired figure](figures/paired_rgb.pdf) · [Reference layouts](results/robotwin_rgb_reference.json)

### Failure patterns

- **RoboTwin size ranking.** All 37 failures reached 1,200 control steps. Twenty-six recorded at least one RGB localization error during recovery. At the terminal step, 34 exceeded the lateral alignment tolerance and 33 exceeded the adjacent spacing limit. [Trial details](results/blocks_ranking_size.json)
- **ManiSkill stacking.** Five failed trials missed the base cube's target region and five failed the stacking predicate. These sets overlap. [Trial details](results/TwoRobotStackCube-v1.json)
- **VLABench fruit selection.** The controller succeeded on 12/13 banana, 3/11 pear, 0/13 orange, and 0/13 apple cases. All 35 failures reached the 500-step limit. [Fruit figure](figures/fruit_success.pdf) · [Trial details](results/select_fruit.json)

## Protocol

The dual-Franka policy uses three RGB streams, a language instruction, and a 16-dimensional state with seven joint values and one gripper command per arm. It executes short action chunks, acquires fresh observations, and recomputes the next chunk. The hybrid controller uses task-specific phase logic and switches to grasp and placement motions from RGB estimates and IK. Five tasks reuse the same RoboTwin RGB-ranking LoRA. VLABench uses its existing single-Franka SmolVLA checkpoint and a seven-dimensional end-effector action.

| Experiment | Observations and scoring |
| --- | --- |
| RoboTwin | Windows SAPIEN raster compatibility scenes with the native RoboTwin geometric success predicates. Phase and arm selection use simulator object poses. The size locator uses RGB contours and known size ranges. |
| ManiSkill | Native tasks and native success evaluation. The stack controller detects the target region from RGB. The pick controller reads the hidden airborne goal coordinates from the simulator. |
| VLABench | Official fixed Track 1 scenes and the native containment condition, which can trigger before gripper release. RGB estimates fruit position, and the controller reads the annotated receptacle point. The expanded run adds a red-hue detector for apple scenes. |
| MuJoCo | Custom dual-Panda scene. Physical contact drives grasp and release. The controller reads simulator poses to confirm lift and placement. Success uses the RoboTwin RGB ranking predicate. |

All 300 trials ran on a workstation with a GTX 1650 Ti (4 GB). The shared dual-arm SmolVLA model used CUDA. ManiSkill and MuJoCo used CPU rendering, and VLABench used CPU inference and rendering. The reported outcomes characterize the complete hybrid controller under these settings. [Setup and commands](reproduce/README.md)

## Artifacts

- [GitHub release](https://github.com/genglele96-pixel/smolvla-hybrid-sim2sim/releases/tag/v1.0.0) contains 300 H.264 MP4 rollouts with a relative-path playlist, 300 per-step JSONL logs, the exact RGB-ranking LoRA and normalization metadata, and archive SHA-256 checksums.
- [Episode CSV](results/episodes.csv) indexes trials by task and seed and maps each row to its rollout and log inside the archives.
- [Figures](figures/) include vector PDF and SVG files and 600 dpi PNGs. The plotting source reads the archived results directly. [Plotting script](analysis/plot_results.py)

```sh
python -m pip install -r analysis/requirements.txt
python analysis/plot_results.py
```

## Citation and license

Use the tagged release to reference this study artifact. The bibliography contains the original policy, simulation, benchmark, and statistical references. Repository code uses MIT. The released LoRA archive uses Apache-2.0. Upstream models and assets carry their original terms. [BibTeX](REFERENCES.bib) · [Repository license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
