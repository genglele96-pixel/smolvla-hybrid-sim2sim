# 跨仿真平台的 SmolVLA 混合控制评测

[English](README.md) · [复现步骤](reproduce/README.md) · [逐局数据](results/episodes.csv) · [视频与权重下载](https://github.com/genglele96-pixel/smolvla-hybrid-sim2sim/releases/tag/v1.0.0)

本研究在 RoboTwin、ManiSkill、VLABench 和自建 MuJoCo 场景中评测 SmolVLA、RGB 定位与逆运动学（IK）组成的混合控制器。六项桌面操作各运行 50 局，每局记录环境成功判定、控制步数、动作来源和仿真视频。RGB 排序另用相同的 50 组方块初态进行 RoboTwin–MuJoCo 配对比较。

![六项任务成功率及 95% Wilson 区间](figures/task_success.png)

| 平台与任务 | 成功率 | 平均控制步数 |
| --- | ---: | ---: |
| RoboTwin 双臂叠块 | 48/50（96%） | 332.60 |
| RoboTwin 按大小排序 | 13/50（26%） | 1065.68 |
| ManiSkill 靶区叠块 | 42/50（84%） | 90.26 |
| ManiSkill 双臂接力 | 50/50（100%） | 81.28 |
| VLABench 选水果 | 15/50（30%） | 388.92 |
| MuJoCo 红绿蓝排序 | 49/50（98%） | 323.84 |

- **配对迁移。** 同一批初态中，44 局两边均成功，5 局仅 MuJoCo 成功，1 局仅 RoboTwin 成功。两套环境共用方块初始位置、尺寸、朝向和成功判定阈值，其渲染、动力学和底层控制各自实现。[配对结果](figures/paired_rgb.pdf)
- **水果类别。** 香蕉成功 12/13、梨 3/11、橙子 0/13、苹果 0/13。为 50 局评测中的苹果场景加入了红色轮廓定位。所有 35 个失败场景均达到 500 步上限。[分类结果](figures/fruit_success.pdf)
- **动作来源。** 统计的是整套混合控制器。RoboTwin 和 MuJoCo 读取仿真物体位姿进行阶段判断，ManiSkill 接力读取相机不可见的空中目标坐标，VLABench 使用盘子标注和单臂专用权重。步数依各平台控制周期定义，日志逐步记录了模型与辅助动作。[动作来源](figures/control_attribution.pdf)

评测使用 GTX 1650 Ti 4 GB 工作站，RoboTwin 采用 Windows SAPIEN 普通渲染。图表均提供矢量 PDF、SVG 和 600 dpi PNG，成功率附 95% Wilson 区间。发布包包含全部成功和失败视频、逐步日志及本次使用的 RGB 排序 LoRA。 [图表目录](figures/) · [结果 JSON](results/summary.json) · [学术引用](REFERENCES.bib)
