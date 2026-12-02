# Hybrid SmolVLA Control Across Robot Simulators

[中文版](README.zh-CN.md) · [Task rollouts](#task-rollouts) · [Results](#results) · [Reproduction](reproduce/README.md) · [Data](results/episodes.csv) · [Release artifacts](https://github.com/genglele96-pixel/smolvla-hybrid-sim2sim/releases/tag/v1.0.0)

We evaluate a hybrid controller that combines **SmolVLA, calibrated RGB localization, and inverse kinematics (IK)** on six tabletop manipulation tasks. The study comprises 300 closed-loop trials across RoboTwin, ManiSkill, VLABench, and a custom MuJoCo environment. A matched set of 50 RGB block-ranking layouts supports a RoboTwin–MuJoCo sim-to-sim comparison. Each trial records its terminal score, control steps, action sources, and rollout video.

## Task rollouts

Each sequence shows selected frames from a recorded closed-loop trial of the hybrid controller. Panel labels give the control step in the source episode. The MP4s show each episode from reset to termination. [Frame extraction script](analysis/plot_rollout_frames.py) · [Episode index](results/episodes.csv)

### RoboTwin Stack Blocks Two

Place the red cube as a base and stack the green cube on top. RoboTwin requires less than 2.5 cm of center offset along each horizontal axis and a vertical offset of 5 cm with an error below 1.2 cm. Both grippers must be open.

![Selected frames of red cube placement and green cube stacking in RoboTwin](media/frames/stack-blocks-two.png)

**Seed 110000 · Success at step 201.** [Full video (MP4)](media/videos/stack-blocks-two.mp4)

### RoboTwin Blocks Ranking Size

Arrange three randomly colored cubes from largest to smallest, left to right. RoboTwin requires the correct order, less than 13 cm between adjacent centers along the row, less than 3 cm of transverse separation for each adjacent pair, and both grippers open.

![Selected frames of the arms sorting three cubes by size in RoboTwin](media/frames/blocks-ranking-size.png)

**Seed 110040 · Success at step 294.** [Full video (MP4)](media/videos/blocks-ranking-size.mp4)

### ManiSkill TwoRobotStackCube-v1

The right arm places the green cube on the red-and-white target. The left arm stacks the blue cube on the green cube. The native predicate requires the base center to be less than 6 cm from the target center, the blue cube to satisfy the stacking tolerances, and both cubes to be released.

![Selected frames of the green base cube moving into the marked target and the blue cube stacked on it in ManiSkill](media/frames/two-robot-stack-cube.png)

**Seed 100100 · Success at step 89.** Panel F includes a left wrist camera inset of the stack. [Full video (MP4)](media/videos/two-robot-stack-cube.mp4)

### ManiSkill TwoRobotPickCube-v1

The left arm moves the red cube to a shared tabletop area. The right arm re-grasps it and lifts it to an airborne goal. ManiSkill requires the cube center to be within 2.5 cm of the goal while the right arm's joint speeds are at most 0.2 rad/s. The right gripper can still hold the cube at termination.

![Selected frames of the left arm relocating the red cube and the right arm lifting it to the airborne goal in ManiSkill](media/frames/two-robot-pick-cube.png)

**Seed 100100 · Success at step 81.** Panel F includes a right wrist camera inset of the held cube. [Full video (MP4)](media/videos/two-robot-pick-cube.mp4)

### VLABench Select Fruit

A single Franka must pick the fruit named in the instruction from among distractors and move it into the designated plate. The native containment test evaluates the fruit reference position and can pass before the gripper opens.

![Selected frames of a Franka lifting a banana and moving it over the plate until the containment criterion is met](media/frames/select-fruit.png)

**Case 00 · Seed 42000 · Banana · Success at step 98.** [Full video (MP4)](media/videos/select-fruit.mp4)

<details>
<summary>Pear and orange failure sequences</summary>

Each sequence shows all three camera views at 12 control steps. Both trials reached the 500-step limit without satisfying the native containment test.

![Three-camera sequence from the failed pear trial, from reset to step 500](media/frames/select-fruit-pear-failure.jpg)

**Case 03 · Seed 42003 · Pear · Step limit at 500.** [Full video (MP4)](media/videos/select-fruit-pear-failure.mp4)

![Three-camera sequence from the failed orange trial, from reset to step 500](media/frames/select-fruit-orange-failure.jpg)

**Case 04 · Seed 42004 · Orange · Step limit at 500.** [Full video (MP4)](media/videos/select-fruit-orange-failure.mp4)

</details>

### MuJoCo Blocks Ranking RGB

Arrange the cubes from left to right in red, green, and blue order. The custom scene uses the RoboTwin success predicate, which requires the correct order, adjacent gaps along the row under 13 cm, transverse gaps under 3 cm, and both grippers open. The paired RoboTwin episode starts with the same block centers, sizes, and yaw angles.

![Selected frames of the arms arranging three cubes in red, green, and blue order in MuJoCo](media/frames/blocks-ranking-rgb.png)

**Seed 100000 · MuJoCo success at step 299 · RoboTwin success at step 296.** [MuJoCo video (MP4)](media/videos/blocks-ranking-rgb.mp4) · [Matched RoboTwin video (MP4)](media/videos/blocks-ranking-rgb-robotwin.mp4)

## Results

![Per-task success rates with 95% Wilson intervals above the outcomes of all 300 individual trials](figures/task_success.png)

**Figure 1. Closed-loop success across six tasks.** Bars show success rates for 50 trials per task. Whiskers show 95% Wilson score intervals under a binomial model. The lower panel shows one outcome per trial, ordered by scene seed from left to right and top to bottom within each task. VLABench uses the 50 fixed Track 1 fruit scenes. The palette and vertical layout draw on RoboTwin 2.0 Figure 9. [RoboTwin 2.0 paper](https://arxiv.org/pdf/2506.18088#page=8) · [PDF](figures/task_success.pdf) · [SVG](figures/task_success.svg)

| Simulator | Task | Successful / evaluated | Mean control steps | SmolVLA / assisted steps |
| --- | --- | ---: | ---: | ---: |
| RoboTwin | Stack Blocks Two | 48/50 (96%) | 332.60 | 10,517 / 6,113 |
| RoboTwin | Blocks Ranking Size | 13/50 (26%) | 1,065.68 | 42,296 / 10,988 |
| ManiSkill | TwoRobotStackCube-v1 | 42/50 (84%) | 90.26 | 400 / 4,113 |
| ManiSkill | TwoRobotPickCube-v1 | 50/50 (100%) | 81.28 | 400 / 3,664 |
| VLABench | Select Fruit | 15/50 (30%) | 388.92 | 3,825 / 15,621 |
| MuJoCo | Blocks Ranking RGB | 49/50 (98%) | 323.84 | 10,465 / 5,727 |

Means include all completed trials. A control step follows the simulator-specific command interval and differs from a physics substep. Action attribution counts commands applied to the simulator. Successful manipulation can depend on a short sequence of assisted actions. [Full JSON](results/summary.json)

### Steps to termination

![Six box-and-point plots showing each trial's control steps to termination by task and outcome](figures/episode_steps.png)

**Figure 2. Steps to termination by task and outcome.** Each point represents one trial. Boxes show the median and interquartile range. Whiskers use the 1.5 × IQR rule. Each panel uses its own control interval and step limit. All 37 unsuccessful size-ranking trials reached 1,200 steps, and all 35 unsuccessful fruit trials reached 500 steps. [PDF](figures/episode_steps.pdf) · [SVG](figures/episode_steps.svg) · [Episode data](results/episodes.csv)

### Paired RGB ranking

The two simulators share the 50 recorded block layouts, including centers, sizes, and yaw, and apply the same geometric terminal criteria. Simulators differ in rendering, contact dynamics, and low-level motion execution. The comparison measures transfer of a hybrid controller with simulator-specific adaptations. The RoboTwin reference batch is additional to the 300 trials in the main table.

![Paired outcomes across 50 layouts, with 44 successes in both simulators and six discordant pairs](figures/paired_rgb.png)

**Figure 3. RGB block ranking on matched layouts.** Both simulators passed on 44 layouts. Five passed only in MuJoCo, and one passed only in RoboTwin. The marginal rates were 45/50 for RoboTwin and 49/50 for MuJoCo. [PDF](figures/paired_rgb.pdf) · [SVG](figures/paired_rgb.svg) · [Reference layouts](results/robotwin_rgb_reference.json)

### Failure patterns

![Scatter plot of terminal block gaps with 13 cm and 3 cm thresholds, plus counts of unmet criteria](figures/size_diagnostics.png)

**Figure 4. Terminal criteria in RoboTwin size ranking.** Each point represents one trial. The shaded region requires the maximum along-row gap to be below 13 cm and the maximum across-row gap to be below 3 cm. Thirty trials violated both limits, and 13 met both limits and passed the full task predicate. Individual trials can violate multiple criteria. [PDF](figures/size_diagnostics.pdf) · [SVG](figures/size_diagnostics.svg) · [Trial details](results/blocks_ranking_size.json)

- **RoboTwin size ranking.** Twenty-six of the 37 failures recorded at least one RGB localization error during recovery. [Trial details](results/blocks_ranking_size.json)
- **ManiSkill stacking.** Five failed trials missed the base cube's target region and five failed the stacking predicate. These sets overlap. [Trial details](results/TwoRobotStackCube-v1.json)
- **VLABench fruit selection.** The controller succeeded on 12/13 banana, 3/11 pear, 0/13 orange, and 0/13 apple cases. [Trial details](results/select_fruit.json)

<details>
<summary>Fruit categories and action sources</summary>

![VLABench success rates by fruit with 95% Wilson intervals](figures/fruit_success.png)

**Figure 5. Fruit selection by target.** Whiskers show 95% Wilson score intervals by fruit. [PDF](figures/fruit_success.pdf) · [SVG](figures/fruit_success.svg)

![Shares of applied SmolVLA commands and assisted commands for each task](figures/control_attribution.png)

**Figure 6. Action sources.** Bars show SmolVLA and assisted control steps as fractions of the logged steps pooled across all 50 trials of each task. [PDF](figures/control_attribution.pdf) · [SVG](figures/control_attribution.svg)

</details>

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

- [GitHub release](https://github.com/genglele96-pixel/smolvla-hybrid-sim2sim/releases/tag/v1.0.0) contains 300 H.264 MP4 rollouts with a relative-path playlist, 300 per-step JSONL logs and archive SHA-256 checksums.
- [Episode CSV](results/episodes.csv) indexes trials by task and seed and maps each row to its rollout and log inside the archives.
- The [figures directory](figures/) contains vector PDFs and SVGs and 600 dpi PNGs. The plotting scripts read the archived results directly. [Summary plots](analysis/plot_results.py) · [Episode steps](analysis/plot_episode_steps.py) · [Size ranking diagnostics](analysis/plot_size_diagnostics.py)

```sh
python -m pip install -r analysis/requirements.txt
python analysis/plot_results.py
python analysis/plot_episode_steps.py
python analysis/plot_size_diagnostics.py
```

## Citation and license

Use the tagged release to reference this study artifact. The bibliography contains the original policy, simulation, benchmark, and statistical references. Repository code uses MIT. Upstream models and assets carry their original terms. [BibTeX](REFERENCES.bib) · [Repository license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
