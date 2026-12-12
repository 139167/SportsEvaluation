# SportsEvaluation

[English](README.md) | **简体中文**

**面向体育与武术动作的参考动作评分**
MediaPipe Pose 关键点 → 六维关节角时间序列 → 与模板做 DTW 对齐 → 0–100 加权评分与实时叠加显示，全部在本机 CPU 上运行

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](#7-快速开始)
[![MediaPipe](https://img.shields.io/badge/MediaPipe_Pose-0.10.21-0097A7?logo=google&logoColor=white)](https://github.com/google-ai-edge/mediapipe)
[![OpenCV](https://img.shields.io/badge/OpenCV-library-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![NumPy](https://img.shields.io/badge/NumPy-library-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

> **项目类型**：计算机视觉动作评分原型；仓库未记录论文发表或会议信息。
>
> **作者**：`MMiter`，即 [LICENSE](LICENSE) 版权行中的署名；未注明单位。
>
> **技术栈**：Python 3.9+ · MediaPipe Pose 0.10.21 · OpenCV · NumPy · 可选 `fastdtw` · 纯 CPU
>
> **参考文档**：[项目说明](docs/PROJECT_DOCUMENTATION.md) · [中文修订版](docs/PROJECT_DOCUMENTATION_zh.md) · [评分公式](docs/SCORING_FORMULA.md) · [论文初稿](docs/paper_pose_dtw_sports_scoring.docx)（中文 DOCX）

本仓库是一个可运行的动作评分原型：包含核心特征与评分模块、模板生成 CLI、评分 CLI、预生成的 3,024 帧模板、演示拳击视频及其动图预览、四个用于角度标注、截图拼图与 DTW 绘图的辅助工具，以及中文设计与公式文档。读者可以从视频重建模板、对视频或摄像头画面评分，并重新生成图表。全部处理在本机 CPU 上完成，无需下载数据集或训练模型。

![演示拳击视频的短预览](assets/demo.gif)

---

## 目录

- [1. 背景与目标](#1-背景与目标)
- [2. 方法概览](#2-方法概览)
- [3. 关键结果与交付内容](#3-关键结果与交付内容)
- [4. 仓库结构](#4-仓库结构)
- [5. 代码结构](#5-代码结构)
- [6. 接口与配置](#6-接口与配置)
- [7. 快速开始](#7-快速开始)
- [8. 使用与复现](#8-使用与复现)
- [9. 代码与文档对应关系](#9-代码与文档对应关系)
- [10. 运行与部署](#10-运行与部署)
- [11. 已有方法与定位](#11-已有方法与定位)
- [12. 局限与后续工作](#12-局限与后续工作)
- [13. 许可与致谢](#13-许可与致谢)

---

## 1. 背景与目标

体育或武术动作的人工评分容易受观察位置、经验和评分一致性的影响。单目 RGB 摄像头比穿戴式传感器成本低、对用户干扰小，但原始关键点坐标会随体型、拍摄距离和画面位置变化。原型围绕三个目标：

1. 把标准示范动作转成可复用的模板，而不是逐帧比较原始画面。
2. 使用动态时间规整（Dynamic Time Warping，DTW），在用户与示范者速度、节奏不同时仍能比较动作。
3. 输出可解释的 0–100 分，拆成姿态相似度、动作稳定性、节奏完整度三项，并实时叠加在画面上。

演示动作是拳击、擒敌拳一类套路。只要存在标准视频且单人完整入镜，同一流程也适用于其他有明显关节运动的重复动作。

## 2. 方法概览

| 组件 | 设计 |
|---|---|
| 姿态后端 | MediaPipe Pose，输出 33 个归一化图像坐标关键点；检测与跟踪置信度均为 0.5 |
| 输入 | 视频文件或摄像头编号；纯数字字符串按摄像头编号处理 |
| 关键点子集 | 12 个关键点（肩、肘、腕、髋、膝、踝）构成六个角度 |
| 帧特征 | 六个关节角（度）：左／右肘、左／右膝、左／右髋 |
| 坐标 | `x`、`y` 按画面宽高缩放；`z` 按画面宽度缩放 |
| 平滑 | 滑动平均，窗口 5，逐角度列处理（`np.convolve`，`mode="same"`） |
| 标准化 | 逐维 z-score；标准差下限 `1e-6` |
| 对齐 | 能导入 `fastdtw` 时使用 `fastdtw`，否则使用带窗口的 NumPy DTW；最后才退回完整矩阵 |
| 融合 | 相似度 0.65、稳定性 0.20、节奏 0.15；按权重和归一化并截断到 0–100 |
| 实时就绪 | 滚动缓冲达到模板长度的 80% 后开始更新分数 |
| 叠加显示 | OpenCV 绘制骨架、500×215 评分面板、进度条与退出提示 |

DTW 在平滑并做 z-score 标准化后的序列上计算；稳定性项使用原始（未平滑）序列，节奏比较帧数而非时间戳。带窗口回退的窗口为 `max(abs(n - m), floor(0.12 * max(n, m)), 8)` 个单元格；若该窗口无法到达模板末尾，则退回完整 DTW 矩阵。模板保存原始角度序列，平滑与标准化在评分时进行。若视频在达到就绪比例前结束，`score_video_stream()` 仍会用非空缓冲计算一次最终分数。

## 3. 关键结果与交付内容

### 3.1 评分模型

| 分项 | 字段 | 定义 |
|---|---|---|
| 姿态相似度 | `similarity_score` | `max(0, 100 - 22 * D̄)`，`D̄ = D_DTW / max(n, m, 1)` |
| 动作稳定性 | `stability_score` | `max(0, 100 - 3 * abs(std(ΔX) - std(ΔT)))` |
| 节奏完整度 | `rhythm_score` | `max(0, 100 - 100 * abs(n - m) / m)` |
| 综合得分 | `final_score` | `clip((0.65*Sim + 0.20*Sta + 0.15*Rhy) / 1.00, 0, 100)` |

`n`、`m` 分别为用户与模板帧数。`std(ΔX)`、`std(ΔT)` 是对整个一阶差分矩阵求得的单一标准差，不是逐关节值。三个尺度系数（22、3、100）与三个权重都是代码默认值，未经拟合。

### 3.2 仓库中记录的演示快照

仓库中唯一记录的演示分数在 `docs/figures/live_scoring.png`：综合 **50.9**、相似度 **48.6**、稳定性 **91.7**、节奏 **6.0**、DTW 距离 **7058.46**，进度 **6%**。

![演示视频上的实时评分叠加层](docs/figures/live_scoring.png)

这是运行中途的快照，不是完整动作结束后的得分：叠加层自身显示进度 6%，滚动缓冲远短于 3,024 帧模板，与极低的节奏分一致。当前默认在模板 80% 处才开始显示分数，因此 6% 时出分需要大幅调低 `--ready-ratio`（或该图来自不同版本）；第 8 节的截图命令用 `--ready-ratio 0.05` 提前捕获带分数的画面。各分项只保留一位小数；用显示值加权求和为 50.8，而总分打印 50.9，因此无法用打印值精确复算总分。该图的运行配置与代码版本均未记录。仓库没有保存整段结束后的分数；本 README 也未运行基准测试：没有专家标注集、测试集划分，也没有 MAE／RMSE／相关系数日志。已验证的常量：`template_data.pkl` 为 `float32`、形状 `(3024, 6)`；`assets/CPAP_Boxing.mp4` 为 718×1280、30 fps、103.8 s；`requirements.txt` 共 7 项，仅固定 `mediapipe==0.10.21`。

### 3.3 随仓库提交的图

| 模板提取 | 关节角度标注 |
|---|---|
| ![模板提取时的骨架检测](docs/figures/template_extraction.png) | ![关键帧上的六个关节角标注](docs/figures/pose_annotation.png) |

![DTW 对齐前后的动作序列](docs/figures/dtw_alignment.png)

`pose_annotation.png` 由 `annotate_pose_angles.py` 生成，图中为中文标签。`dtw_alignment.png` 由 `plot_dtw_alignment.py` 生成，是示意性的时间弯曲，并非第二位受试者的记录。

## 4. 仓库结构

```
SportsEvaluation/
├── README.md                       英文版（本文件）
├── README.zh-CN.md                 中文版
├── LICENSE                         Apache License 2.0
├── requirements.txt                OpenCV、MediaPipe、NumPy、SciPy、fastdtw、Pillow、Matplotlib
├── .gitignore                      忽略 .venv/、__pycache__/ 与 outputs/
├── pose_scoring.py                 核心：角度、平滑、DTW、评分、视频循环、叠加层
├── getPoints.py                    CLI：从标准视频生成模板
├── MP.py                           CLI：对视频或摄像头评分
├── annotate_pose_angles.py         辅助：单帧六角度标注
├── getpoints_display_capture.py    辅助：画面 + 控制台拼图（由 getPoints.py 导入）
├── make_mp_scoring_grid.py         辅助：评分截图拼图
├── plot_dtw_alignment.py           辅助：DTW 对齐前后对比图
├── template_data.pkl               演示视频的预生成模板
├── assets/
│   ├── CPAP_Boxing.mp4             演示／测试视频
│   └── demo.gif                    视频的短动图预览
└── docs/
    ├── PROJECT_DOCUMENTATION.md / PROJECT_DOCUMENTATION_zh.md  设计说明（中文，两个修订版）
    ├── SCORING_FORMULA.md / .tex / scoring_formula_zh.pdf       公式推导（中文）
    ├── paper_pose_dtw_sports_scoring.docx / project_notes_zh.docx  论文初稿与项目笔记（中文）
    └── figures/                    dtw_alignment、live_scoring、pose_annotation、template_extraction（.png）
```

辅助脚本默认写入 `outputs/`；该目录被 `.gitignore` 忽略，新检出的仓库中不存在。`getPoints.py` 不会为 `--output` 创建父目录，因此使用这些路径前先运行一次 `mkdir -p outputs`。演示视频位于 `assets/`，但 `pose_scoring.py` 中的 `DEFAULT_VIDEO_PATH` 仍指向仓库根目录的 `CPAP_Boxing.mp4`，因此必须显式传路径；见 [7. 快速开始](#7-快速开始)。

## 5. 代码结构

### 5.1 分层

| 层 | 文件 | 职责 |
|---|---|---|
| **特征与评分核心** | `pose_scoring.py` | 关键点选择、六角度、平滑、z-score、DTW 后端、分数融合、视频采集循环、叠加层 |
| **模板路径** | `getPoints.py`、`pose_scoring.py` | 读取标准视频，对每个有效帧收集角度，写出 pickle |
| **评分路径** | `MP.py`、`pose_scoring.py` | 读取用户视频或摄像头，维护滚动缓冲，就绪后更新分数并打印结果 |
| **图表辅助** | `annotate_pose_angles.py`、`getpoints_display_capture.py`、`make_mp_scoring_grid.py`、`plot_dtw_alignment.py` | 关键帧标注、控制台拼图、截图拼图、DTW 图 |
| **数据与文档** | `template_data.pkl`、`assets/`、`docs/` | 预生成模板、演示素材、中文设计与公式文档 |

### 5.2 数据流

```mermaid
flowchart LR
    A[标准示范视频] --> B[MediaPipe Pose] --> C[extract_angles] --> D[(template_data.pkl 3024 x 6)]
    E[用户视频或摄像头 0] --> F[MediaPipe Pose] --> G[extract_angles] --> H[滚动缓冲]
    D --> I[平滑 + z-score]
    H --> I
    I --> J[DTW: fastdtw 或带窗口 NumPy] --> K[相似度 / 稳定性 / 节奏] --> L[加权 0-100 分] --> M[叠加显示 + 终端输出]
```

### 5.3 核心模块

| 文件 | 说明 |
|---|---|
| `pose_scoring.py` | 12 个关键点索引、六个角度三元组、`joint_angle()`、`extract_angles()`、`smooth_sequence()`（窗口 5）、`normalize_sequence()`（z-score）、`dtw_distance()`（fastdtw 或回退）、`calculate_score()`（权重 0.65/0.20/0.15）、`extract_sequence_from_video()`、`score_video_stream()`（就绪比例 0.8、缓冲上限）、`draw_score_panel()`（500×215） |
| `getPoints.py` | 模板生成 CLI：打印提取帧数、写出 pickle，支持显示、截图、逐帧角度输出与提前结束 |
| `MP.py` | 评分 CLI：加载模板，运行 `score_video_stream()`，用中文打印综合得分与三个分项 |
| `annotate_pose_angles.py` | 在单帧上绘制骨架、六条绿色角度弧线与中文标签，并加说明栏；从 `--frame-index` 起向后搜索有效姿态 |
| `getpoints_display_capture.py` | 不是独立 CLI。`save_display_console_screenshot()` 生成画面 + 控制台拼图，供 `getPoints.py --console-screenshot` 调用 |
| `make_mp_scoring_grid.py` | 把多张评分截图合成带标题的拼图，每个画面缩放到高 860 px |
| `plot_dtw_alignment.py` | 生成对齐前后对比图。“用户”序列由 `build_user_series()` 从模板合成，是示意性弯曲，不是第二位受试者的记录 |

## 6. 接口与配置

### 6.1 命令行参数

| 脚本 | 参数 | 默认值 | 行为 |
|---|---|---|---|
| `MP.py` | `--source` | `CPAP_Boxing.mp4`（旧根路径） | 视频路径或摄像头编号；纯数字字符串打开摄像头 |
| `MP.py` | `--template` | `template_data.pkl` | 要加载的模板 pickle |
| `MP.py` | `--no-display` | 关闭 | 不建 OpenCV 窗口，仍打印分数 |
| `MP.py` | `--ready-ratio` | `0.8` | 实时更新分数所需的模板帧比例 |
| `MP.py` | `--screenshot` | 无 | 保存一张带标注的评分画面 |
| `MP.py` | `--screenshot-frame` | `1` | 在第 N 个有效检测帧保存 |
| `MP.py` | `--max-detected-frames` | 无 | 检测到 N 帧后提前结束 |
| `getPoints.py` | `--video` | `CPAP_Boxing.mp4`（旧根路径） | 要提取的标准视频 |
| `getPoints.py` | `--output` | `template_data.pkl` | 输出 pickle；会覆盖已有文件 |
| `getPoints.py` | `--display` | 关闭 | 显示提取窗口；按 `q` 提前退出 |
| `getPoints.py` | `--screenshot` | 无 | 保存一张 33 个关键点的骨架画面 |
| `getPoints.py` | `--screenshot-frame` | `20` | 在第 N 个有效检测帧保存 |
| `getPoints.py` | `--print-angles` | 关闭 | 对每个有效帧打印六个角度 |
| `getPoints.py` | `--console-screenshot` | 无 | 保存画面 + 控制台拼图；不需要图形界面 |
| `getPoints.py` | `--max-detected-frames` | 无 | 检测到 N 帧后提前结束 |

| 辅助脚本 | 主要参数与输出 |
|---|---|
| `annotate_pose_angles.py` | `--video`、`--output`（`outputs/pose_angle_annotation.png`）、`--frame-index`（80）、`--max-search`（120）；输出带六条弧线与中文说明的关键帧 |
| `plot_dtw_alignment.py` | `--template`、`--angle`（`right_elbow`）、`--output`、`--before-output`、`--after-output`、`--points`（150）；输出总图与两张分图 |
| `make_mp_scoring_grid.py` | `--output`、位置参数（图片路径）；输出评分截图拼图 |
| `getpoints_display_capture.py` | 无 CLI；其拼图由 `--console-screenshot` 写出 |

### 6.2 特征映射与评分参数

使用的 MediaPipe 索引：11/12 肩、13/14 肘、15/16 腕、23/24 髋、25/26 膝、27/28 踝（每对依次为左／右）。

| 角度 | 关键点索引（A–B–C） | 含义 |
|---|---|---|
| `left_elbow` | 11–13–15 | 左肩–左肘–左腕 |
| `right_elbow` | 12–14–16 | 右肩–右肘–右腕 |
| `left_knee` | 23–25–27 | 左髋–左膝–左踝 |
| `right_knee` | 24–26–28 | 右髋–右膝–右踝 |
| `left_hip` | 11–23–25 | 左肩–左髋–左膝 |
| `right_hip` | 12–24–26 | 右肩–右髋–右膝 |

| 参数 | 取值 | 位置 |
|---|---|---|
| 平滑窗口 | 5 帧 | `smooth_sequence()` 默认值 |
| z-score 标准差下限 | `1e-6` | `normalize_sequence()` |
| 尺度系数：相似度／稳定性／节奏 | 22 / 3 / 100 | `calculate_score()` |
| 权重：相似度／稳定性／节奏 | 0.65 / 0.20 / 0.15 | `calculate_score()` 默认值 |
| 实时就绪比例 | 模板帧数的 0.8 | `score_video_stream()`、`MP.py` |
| DTW 窗口 | `max(abs(n-m), floor(0.12*max(n,m)), 8)` | `_banded_dtw_distance()` |
| 姿态置信度 | 检测 0.5 / 跟踪 0.5 | `extract_sequence_from_video()`、`score_video_stream()` |
| 分数范围 | 0–100 | `calculate_score()` 中的 `np.clip()` |

## 7. 快速开始

环境要求：Python 3.9+（仓库未记录实际测试的解释器版本），且当前平台有可用的 `mediapipe==0.10.21` wheel。显示叠加层需要图形界面；加 `--no-display` 可无界面评分视频。依赖清单中没有 GPU 项。

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
mkdir -p outputs                   # Windows: mkdir outputs
```

用预生成模板给演示视频评分：

```bash
python3 MP.py --source assets/CPAP_Boxing.mp4 --template template_data.pkl
```

窗口显示骨架与评分面板，按 `q` 退出；`--no-display` 为纯终端运行。`MP.py` 固定输出中文，格式为：

```text
最终得分：{final_score:.2f}，姿态相似度：{similarity_score:.2f}，动作稳定性：{stability_score:.2f}，节奏完整度：{rhythm_score:.2f}
```

两个入口的默认路径仍是旧的仓库根路径；在当前目录结构中请显式传 `--source` 或 `--video`。模板重建与所有辅助命令见 [8. 使用与复现](#8-使用与复现)。

## 8. 使用与复现

| 任务 | 命令 | 输出 |
|---|---|---|
| 给演示视频评分 | `python3 MP.py --source assets/CPAP_Boxing.mp4 --template template_data.pkl` | 窗口 + 终端分数 |
| 无界面评分 | `python3 MP.py --source assets/CPAP_Boxing.mp4 --template template_data.pkl --no-display` | 仅终端分数 |
| 摄像头评分 | `python3 MP.py --source 0 --template template_data.pkl` | 实时窗口 |
| 保存一张评分画面 | `python3 MP.py --source assets/CPAP_Boxing.mp4 --template template_data.pkl --no-display --ready-ratio 0.05 --screenshot outputs/scoring_frame.png --screenshot-frame 180 --max-detected-frames 180` | 带提前分数的标注 PNG |
| 重建模板 | `python3 getPoints.py --video assets/CPAP_Boxing.mp4 --output template_data.pkl` | 新的 `template_data.pkl` |
| 逐帧打印六个角度 | `python3 getPoints.py --video assets/CPAP_Boxing.mp4 --output outputs/scratch_template.pkl --print-angles --max-detected-frames 5` | 控制台表格 + 临时模板 |
| 标注六个角度 | `python3 annotate_pose_angles.py --video assets/CPAP_Boxing.mp4 --output outputs/pose_angle_annotation.png --frame-index 120` | 标注 PNG |
| DTW 对齐前后图 | `python3 plot_dtw_alignment.py --template template_data.pkl --angle right_elbow --output outputs/figure4_dtw_alignment_comparison.png` | 三张 PNG |
| 控制台拼图 | `python3 getPoints.py --video assets/CPAP_Boxing.mp4 --output outputs/template.pkl --console-screenshot outputs/getPoints_display_console_frame_020.png --max-detected-frames 20` | 拼图 PNG |

`plot_dtw_alignment.py` 的“用户”序列由模板合成（`build_user_series` 施加幂次时间弯曲、正弦偏移、循环移位与缩放／平移），因此该图演示对齐机制，并非真实用户的测量数据。生成评分拼图时，先用 `--screenshot-frame 120` 与 `180` 截两帧，再运行 `python3 make_mp_scoring_grid.py`；其默认输入路径要求 `outputs/MP_video_scoring_full_frame_*.png` 两个文件。

## 9. 代码与文档对应关系

| 文档说法 | 对应代码 | 状态 |
|---|---|---|
| 12 个关键点构成六个关节角 | `JOINT_INDEX`、`ANGLE_TRIPLETS`、`extract_angles()` | ✅ |
| 比较前做滑动平均平滑 | `smooth_sequence()`，窗口 5 | ✅ |
| 逐维 z-score 标准化 | `normalize_sequence()` | ✅ |
| 优先 `fastdtw`，否则带窗口 NumPy 回退 | `dtw_distance()`、`_banded_dtw_distance()`、`_full_dtw_distance()` | ✅ |
| 相似度／稳定性／节奏公式与权重 | `calculate_score()` | ✅ |
| 达到模板帧数 0.8 后更新分数 | `score_video_stream()`、`--ready-ratio` | ✅ |
| 带评分面板与进度条的实时叠加层 | `draw_score_panel()` | ✅ |
| `docs/SCORING_FORMULA.md` 将 DTW 距离除以 `max(n, m, 1)` | `path_length = max(len(user), len(template), 1)` | ✅ |
| 两份项目说明描述同一组角度与权重 | [PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md)、[PROJECT_DOCUMENTATION_zh.md](docs/PROJECT_DOCUMENTATION_zh.md) | ✅（两份均为中文正文） |
| 文档目录树／命令把 `CPAP_Boxing.mp4` 放在根目录 | `DEFAULT_VIDEO_PATH = "CPAP_Boxing.mp4"` 仍然如此 | ⚠️ 移动到 `assets/` 后已过期 |
| 论文初稿表 4 称六项功能测试全部通过 | 该表为自述结果；仓库未附测试脚本、测试数据或结果日志 | ⚠️ 无法从仓库复现 |
| `docs/figures/dtw_alignment.png` 比较两段真实动作 | `build_user_series()` 从模板合成用户序列 | ⚠️ 示意数据，非实测 |
| “Python 3.9+”要求 | 没有 `pyproject.toml`、`setup.py`、`runtime.txt` 或 CI 文件固定或测试解释器 | ⚠️ 仓库未强制 |

## 10. 运行与部署

| 方面 | 行为 |
|---|---|
| 执行模型 | 单进程、纯 CPU；逐帧解码与处理，无批处理或并行 |
| 显示 | `cv2.imshow()` 窗口名为 "Sports Intelligent Scoring"；按 `q` 退出；需要图形会话 |
| 无界面 | `--no-display` 不建窗口；`--screenshot` 仍会绘制叠加层 |
| 摄像头 | `--source 0`（或其他纯数字）打开摄像头；需要系统相机权限 |
| 数据处理 | 未导入任何 HTTP 客户端；画面只留在本机，仅在使用截图参数时写盘 |
| 模板信任 | 模板用 `pickle.load()` 读取；只加载可信的 `template_data.pkl`，不可信的 pickle 可能执行代码 |
| 叠加层尺寸 | 固定 500×215 面板位于 (12, 12)；窄于约 512 px 的画面会被裁切（演示视频宽 718 px） |
| 输出语言 | 终端与叠加层文本固定为中文 |

## 11. 已有方法与定位

仓库没有独立的文献综述；唯一的参考文献表是中文论文初稿末尾的 5 条文献。下表只列出代码实际调用的外部组件。

| 组件 | 作用 |
|---|---|
| [MediaPipe Pose](https://github.com/google-ai-edge/mediapipe) | 33 个关键点，使用其中 12 个 |
| [fastdtw](https://github.com/slaypni/fastdtw) 与内置带窗口 DTW | 评分前吸收时间差异 |
| [OpenCV](https://opencv.org/)、[NumPy](https://numpy.org/)、[Pillow](https://python-pillow.org/)、[Matplotlib](https://matplotlib.org/) | 采集、数组、拼图与 DTW 绘图 |

本项目的设计差异在特征层：六个关节角 + DTW，并显式拆成三项分数，而不是学习式分类器。它不是学习式动作质量模型，也未与这类模型对比。

## 12. 局限与后续工作

1. **单人、全身入镜。** MediaPipe Pose 只返回一组关键点；多人、严重遮挡或身体被裁切时角度不可靠。
2. **分数只相对于模板。** 含义是“与这个模板接近”，不是绝对质量等级；不同模板或不同示范者的分数不可比。
3. **仅凭角度无法判断发力、速度与风格。** 特征只编码关节几何。节奏是帧数比，不是物理时间，帧率变化与漏检都会改变它；滚动缓冲又被限制在模板长度内，较长动作的节奏分会饱和。
4. **无定量验证。** 没有专家标注数据集、测试划分或指标日志；权重与尺度系数均为手工设定。唯一记录的分数是运行中途的叠加层快照。
5. **距离依赖后端。** `fastdtw` 与带窗口回退是不同算法，不保证返回相同距离；12%／8 格窗口可能错过更优对齐，因此不固定后端时分数不能逐位复现。
6. **稳定性项较粗。** `std(ΔX)` 是对所有关节差分的单一全局标准差，单个高方差关节可能主导；不是逐关节稳定性。
7. **演示素材来源未落实。** `assets/CPAP_Boxing.mp4`、`assets/demo.gif` 以及 `docs/figures/` 下的视频画面截图带有抖音、bilibili、优酷水印和账号 ID；仓库未记录许可或授权，`template_data.pkl` 又由该素材导出。
8. **文档与默认值滞后于目录结构。** `docs/PROJECT_DOCUMENTATION.md` 文件名是英文但正文为中文；`_zh` 文件、DOCX 初稿与 PDF 亦然。部分文档命令／目录树以及 `DEFAULT_VIDEO_PATH` 仍使用仓库根目录的 `CPAP_Boxing.mp4`，而该文件已不存在。

后续工作：用专家评分标定权重与尺度；把节奏改为基于时间、稳定性改为逐关节；增加多人／遮挡处理；把整套动作分段；在再分发前解决演示素材许可。

## 13. 许可与致谢

### 引用

仓库未提供 `CITATION.cff`、DOI、发表信息或引用记录。仓库内有中文论文初稿 [docs/paper_pose_dtw_sports_scoring.docx](docs/paper_pose_dtw_sports_scoring.docx)，但本 README 不为其编造引用条目。

### 许可

- 源代码以 **Apache License 2.0** 发布，见 [LICENSE](LICENSE)；版权声明为 `Copyright 2026 MMiter`。
- `assets/CPAP_Boxing.mp4`、`assets/demo.gif`、`docs/figures/` 下的视频画面截图，以及由视频导出的 `template_data.pkl` 属于演示素材。其来源与许可未记录，仅用于演示；再分发前请自行核实原始权利。
- `docs/` 下的文档（Markdown、TeX、PDF、DOCX）没有单独许可声明，权利归各自作者。

### 致谢

原型使用 [MediaPipe](https://github.com/google-ai-edge/mediapipe) 做姿态估计、[fastdtw](https://github.com/slaypni/fastdtw) 提供快速对齐路径，并使用 OpenCV、NumPy、Pillow、Matplotlib 完成视频读写、数值计算与绘图。演示视频为第三方素材，非本仓库作者拍摄。
