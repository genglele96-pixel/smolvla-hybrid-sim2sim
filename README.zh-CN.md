# 跨仿真平台的 SmolVLA 混合控制评测

[English](README.md) · [任务与闭环录像](#任务与闭环录像) · [评测结果](#评测结果) · [复现步骤](reproduce/README.md) · [逐局数据](results/episodes.csv) · [视频与日志下载](https://github.com/genglele96-pixel/smolvla-hybrid-sim2sim/releases/tag/v1.0.0)

本研究在 RoboTwin、ManiSkill、VLABench 和自建 MuJoCo 场景中评测 SmolVLA、RGB 定位与逆运动学（IK）组成的混合控制器。六项桌面操作各运行 50 局，每局记录环境成功判定、控制步数、动作来源和仿真视频。RGB 排序另用相同的 50 组方块初态进行 RoboTwin–MuJoCo 配对比较。

## 任务与闭环录像

每组时序图从一次混合控制器闭环仿真中抽取关键帧。各子图标注原评测的控制步数。MP4 视频保留从场景重置到回合终止的全过程。[抽帧脚本](analysis/plot_rollout_frames.py) · [逐局索引](results/episodes.csv)

### RoboTwin 双臂叠块

将红色方块放作底座，再把绿色方块叠到红块上。RoboTwin 要求两块中心在两个水平方向的偏差均小于 2.5 cm，绿色方块中心比红色高 5 cm，高度误差小于 1.2 cm，同时两只夹爪张开。

![RoboTwin 叠块过程，包含放置红色底块和堆叠绿色方块的画面](media/frames/stack-blocks-two.png)

**种子 110000 · 第 201 步成功。** [完整视频（MP4）](media/videos/stack-blocks-two.mp4)

### RoboTwin 按大小排序

将三块颜色随机的方块按大、中、小从左到右排成一行。RoboTwin 要求顺序正确，每对相邻方块的中心沿行间距小于 13 cm，垂直于行方向的偏差小于 3 cm，同时两只夹爪张开。

![RoboTwin 双臂按大小排列三个方块的各阶段画面](media/frames/blocks-ranking-size.png)

**种子 110040 · 第 294 步成功。** [完整视频（MP4）](media/videos/blocks-ranking-size.mp4)

### ManiSkill 靶区叠块

右臂将绿色方块搬到红白靶区，左臂将蓝色方块叠到绿块上。原生判定要求绿块中心距靶区中心小于 6 cm，蓝块满足堆叠位置容差，且两个方块都已释放。

![ManiSkill 靶区叠块过程，包含搬运绿色底块及堆叠蓝色方块的画面](media/frames/two-robot-stack-cube.png)

**种子 100100 · 第 89 步成功。** F 图右下角为左腕相机拍摄的叠块近景。[完整视频（MP4）](media/videos/two-robot-stack-cube.mp4)

### ManiSkill 双臂接力

左臂将红色方块搬到桌面交接区，右臂重新抓取并抬到空中目标。ManiSkill 要求方块中心距目标不超过 2.5 cm，且右臂各关节的速度绝对值均不超过 0.2 rad/s。回合结束时右夹爪可以继续持块。

![ManiSkill 接力过程，左臂搬运红块，右臂重新抓取并抬向空中目标](media/frames/two-robot-pick-cube.png)

**种子 100100 · 第 81 步成功。** F 图右下角为右腕相机拍摄的持块近景。[完整视频（MP4）](media/videos/two-robot-pick-cube.mp4)

### VLABench 选水果

单台 Franka 根据语言指令，从干扰物中选出指定水果并移入目标盘。VLABench 对水果的参考位置进行容纳判定，夹爪张开前也可能达到成功条件。

![VLABench 的 Franka 抓取香蕉，将其移到盘子上方，直至达到容纳条件](media/frames/select-fruit.png)

**场景 00 · 种子 42000 · 香蕉 · 第 98 步成功。** [完整视频（MP4）](media/videos/select-fruit.mp4)

<details>
<summary>展开选梨和选橙子的失败时序图</summary>

两张拼接图分别展示一局选梨和选橙子的失败过程，每张包含 12 个控制时刻的三路相机画面。两局均在第 500 步结束，未达到环境的容纳条件。

![VLABench 选梨失败的三相机时序图，从重置到第 500 步](media/frames/select-fruit-pear-failure.jpg)

**场景 03 · 种子 42003 · 梨 · 第 500 步达到步数上限。** [完整视频（MP4）](media/videos/select-fruit-pear-failure.mp4)

![VLABench 选橙子失败的三相机时序图，从重置到第 500 步](media/frames/select-fruit-orange-failure.jpg)

**场景 04 · 种子 42004 · 橙子 · 第 500 步达到步数上限。** [完整视频（MP4）](media/videos/select-fruit-orange-failure.mp4)

</details>

### MuJoCo 红绿蓝排序

将红、绿、蓝三个方块依次从左向右排成一行。自建场景沿用 RoboTwin 的判定条件。方块顺序正确，每对相邻块的中心沿行间距小于 13 cm，垂直于行方向的偏差小于 3 cm，两只夹爪张开。配对的 RoboTwin 回合使用相同的方块中心坐标、尺寸和偏航角。

![MuJoCo 双臂把红绿蓝三个方块排成一行的各阶段画面](media/frames/blocks-ranking-rgb.png)

**种子 100000 · MuJoCo 第 299 步成功 · RoboTwin 第 296 步成功。** [MuJoCo 视频（MP4）](media/videos/blocks-ranking-rgb.mp4) · [配对的 RoboTwin 视频（MP4）](media/videos/blocks-ranking-rgb-robotwin.mp4)

## 评测结果

![六项任务的成功率、95% Wilson 区间与全部 300 局结果](figures/task_success.png)

**图 1　六项闭环任务的成功率。** 每项任务 50 局。柱高为成功率，误差线为二项模型下的 95% Wilson 区间。下方每个符号对应一局，按场景种子从左到右、从上到下排列。VLABench 使用 Track 1 的 50 个固定水果场景。配色与竖向排版参考 RoboTwin 2.0 论文图 9。[RoboTwin 2.0 论文](https://arxiv.org/pdf/2506.18088#page=8) · [PDF](figures/task_success.pdf) · [SVG](figures/task_success.svg)

| 平台与任务 | 成功率 | 平均控制步数 |
| --- | ---: | ---: |
| RoboTwin 双臂叠块 | 48/50（96%） | 332.60 |
| RoboTwin 按大小排序 | 13/50（26%） | 1065.68 |
| ManiSkill 靶区叠块 | 42/50（84%） | 90.26 |
| ManiSkill 双臂接力 | 50/50（100%） | 81.28 |
| VLABench 选水果 | 15/50（30%） | 388.92 |
| MuJoCo 红绿蓝排序 | 49/50（98%） | 323.84 |

### 回合终止步数

![六项任务的逐局控制步数箱线图，按成功和失败分组](figures/episode_steps.png)

**图 2　成功与失败回合的终止步数。** 每个点对应一局，箱体表示中位数和四分位距，须线采用 1.5 倍四分位距规则。各任务有各自的控制周期和步数上限。大小排序的 37 个失败回合均达到 1,200 步，水果选择的 35 个失败回合均达到 500 步。[PDF](figures/episode_steps.pdf) · [SVG](figures/episode_steps.svg) · [逐局数据](results/episodes.csv)

### 红绿蓝排序配对评测

![相同 50 组初态下 RoboTwin 和 MuJoCo 的配对结果矩阵](figures/paired_rgb.png)

**图 3　相同初态下的跨仿真器结果。** 两套环境共用 50 组方块初始位置、尺寸、朝向和成功判定阈值。44 局两边均成功，5 局仅 MuJoCo 成功，1 局仅 RoboTwin 成功。[PDF](figures/paired_rgb.pdf) · [SVG](figures/paired_rgb.svg) · [配对初态](results/robotwin_rgb_reference.json)

### 大小排序终态诊断

![RoboTwin 按大小排序的终态间距散点图和各项判据的未满足次数](figures/size_diagnostics.png)

**图 4　RoboTwin 大小排序终态判据。** 每个点对应一局。阴影区表示沿行最大间距小于 13 cm 且横向最大偏差小于 3 cm。50 局中有 30 局同时超出两项限制，13 局落入阴影区并满足完整任务判据。同一局可以有多项判据未满足。[PDF](figures/size_diagnostics.pdf) · [SVG](figures/size_diagnostics.svg) · [终态数据](results/blocks_ranking_size.json)

<details>
<summary>展开水果类别与控制动作来源图</summary>

![VLABench 按水果类别统计的成功率及 95% Wilson 区间](figures/fruit_success.png)

**图 5　各水果类别的成功率。** 香蕉 12/13、梨 3/11、橙子 0/13、苹果 0/13。苹果场景使用红色轮廓定位。[PDF](figures/fruit_success.pdf) · [SVG](figures/fruit_success.svg) · [逐局结果](results/select_fruit.json)

![各任务中 SmolVLA 动作与辅助动作的步数比例](figures/control_attribution.png)

**图 6　控制动作来源。** 每项任务汇总 50 局中的全部控制步，显示 SmolVLA 和辅助动作的步数比例。[PDF](figures/control_attribution.pdf) · [SVG](figures/control_attribution.svg)

</details>

RoboTwin 和 MuJoCo 读取仿真物体位姿进行阶段判断。ManiSkill 接力读取相机不可见的空中目标坐标。VLABench 使用盘子标注和单臂专用权重。日志逐步记录了模型与辅助动作。

评测使用 GTX 1650 Ti 4 GB 工作站，RoboTwin 采用 Windows SAPIEN 普通渲染。图表提供矢量 PDF、SVG 和 600 dpi PNG，可从逐局数据复现。发布包包含全部成功和失败视频和逐步日志。[图表目录](figures/) · [绘图命令](README.md#artifacts) · [结果 JSON](results/summary.json) · [学术引用](REFERENCES.bib)
