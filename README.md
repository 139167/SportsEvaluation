# SportsEvaluation

[**English**](README.md) | [简体中文](README.zh-CN.md)

**Reference-based scoring for sports and martial-arts movements**
MediaPipe Pose landmarks → six joint-angle time series → DTW alignment against a template → weighted 0–100 score with a live overlay, all locally on CPU

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](#7-quick-start)
[![MediaPipe](https://img.shields.io/badge/MediaPipe_Pose-0.10.21-0097A7?logo=google&logoColor=white)](https://github.com/google-ai-edge/mediapipe)
[![OpenCV](https://img.shields.io/badge/OpenCV-library-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![NumPy](https://img.shields.io/badge/NumPy-library-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

> **Project type**: computer-vision prototype for movement scoring; no venue or publication is recorded.
>
> **Author**: `MMiter`, the name on the copyright line of [LICENSE](LICENSE); no affiliation is stated.
>
> **Stack**: Python 3.9+ · MediaPipe Pose 0.10.21 · OpenCV · NumPy · optional `fastdtw` · CPU only
>
> **Reference material**: [project documentation](docs/PROJECT_DOCUMENTATION.md) · [Chinese revision](docs/PROJECT_DOCUMENTATION_zh.md) · [scoring formula](docs/SCORING_FORMULA.md) · [paper draft](docs/paper_pose_dtw_sports_scoring.docx) (Chinese DOCX)

This repository is a runnable prototype of a movement scorer: a core feature/scoring module, a template-builder CLI, a scoring CLI, a pre-built 3,024-frame template, the demo boxing clip and its animated preview, four helper utilities for annotation, screenshot composites and DTW plots, and the Chinese design and formula documents. A reader can rebuild the template from a clip, score a video or camera feed, and regenerate the figures. Everything runs locally on a CPU; no dataset download or model training is required.

![Short preview of the demo boxing clip](assets/demo.gif)

---

## Table of contents

- [1. Background and goals](#1-background-and-goals)
- [2. Method overview](#2-method-overview)
- [3. Key results and what it delivers](#3-key-results-and-what-it-delivers)
- [4. Repository layout](#4-repository-layout)
- [5. Code structure](#5-code-structure)
- [6. Interfaces and configuration](#6-interfaces-and-configuration)
- [7. Quick start](#7-quick-start)
- [8. Usage and reproduction](#8-usage-and-reproduction)
- [9. Code and documentation mapping](#9-code-and-documentation-mapping)
- [10. Runtime and deployment](#10-runtime-and-deployment)
- [11. Prior art and positioning](#11-prior-art-and-positioning)
- [12. Limitations and future work](#12-limitations-and-future-work)
- [13. License and acknowledgements](#13-license-and-acknowledgements)

---

## 1. Background and goals

Manual scoring of a sports or martial-arts movement depends on the observer's position, experience and consistency. A single RGB camera is cheaper and less intrusive than wearable sensors, but raw landmark coordinates change with body size, distance and position in frame. The prototype is built around three goals:

1. Turn a reference performance into a reusable template instead of comparing raw frames.
2. Compare a learner's movement to that template even when speed or timing differs, using Dynamic Time Warping (DTW).
3. Return an interpretable 0–100 score with three named components — pose similarity, stability and rhythm — and show it live over the video.

The demo case is a boxing / combat-style form. The same pipeline applies to any repeated movement with clear joint motion, provided a reference clip exists and one person is fully visible.

## 2. Method overview

| Component | Design |
|---|---|
| Pose backend | MediaPipe Pose, 33 landmarks in normalized image coordinates; detection and tracking confidence both 0.5 |
| Input | Video file or camera index; a digit-only source string is treated as a camera index |
| Landmark subset | 12 landmarks (shoulders, elbows, wrists, hips, knees, ankles) form six angles |
| Frame feature | Six joint angles in degrees: left/right elbow, left/right knee, left/right hip |
| Coordinates | `x`, `y` scaled by frame width and height; `z` scaled by frame width |
| Smoothing | Moving average, window 5, per angle column (`np.convolve`, `mode="same"`) |
| Normalisation | Per-dimension z-score over the sequence; standard deviation floored at `1e-6` |
| Alignment | `fastdtw` when importable, otherwise a banded NumPy DTW; a full matrix is the last resort |
| Fusion | Similarity 0.65, stability 0.20, rhythm 0.15; normalised by their sum and clipped to 0–100 |
| Live readiness | Score updates once the rolling buffer reaches 80% of the template length |
| Overlay | Skeleton, 500×215 score panel, progress bar and quit hint drawn with OpenCV |

DTW runs on the smoothed, z-scored sequences; the stability term uses the raw (unsmoothed) sequences, and rhythm compares frame counts rather than timestamps. The banded fallback uses `max(abs(n - m), floor(0.12 * max(n, m)), 8)` cells and falls back to a full DTW matrix if the band cannot reach the template end. The template stores raw angles; smoothing and normalisation happen at scoring time. If the stream ends before the readiness threshold, `score_video_stream()` still computes one final score from the non-empty buffer.

## 3. Key results and what it delivers

### 3.1 Score model

| Component | Field | Definition |
|---|---|---|
| Similarity | `similarity_score` | `max(0, 100 - 22 * D̄)`, `D̄ = D_DTW / max(n, m, 1)` |
| Stability | `stability_score` | `max(0, 100 - 3 * abs(std(ΔX) - std(ΔT)))` |
| Rhythm | `rhythm_score` | `max(0, 100 - 100 * abs(n - m) / m)` |
| Final | `final_score` | `clip((0.65*Sim + 0.20*Sta + 0.15*Rhy) / 1.00, 0, 100)` |

`n` and `m` are the user and template frame counts. `std(ΔX)` and `std(ΔT)` are single standard deviations over the whole first-difference matrix, not per-joint values. The scale factors (22, 3, 100) and weights are code defaults, not fitted parameters.

### 3.2 Demo snapshot recorded in the repository

`docs/figures/live_scoring.png` is the only recorded demo score: final **50.9**, similarity **48.6**, stability **91.7**, rhythm **6.0**, DTW distance **7058.46**, at **6%** progress.

![Live score overlay on the demo clip](docs/figures/live_scoring.png)

This is a mid-run snapshot, not a completed-run score: the overlay reports 6% progress, with a rolling buffer far shorter than the 3,024-frame template — consistent with the low rhythm score. The current default gates the overlay at 80% of the template, so a 6% score requires a much lower `--ready-ratio` (or a different build); the screenshot command in section 8 uses `--ready-ratio 0.05` to capture a scored frame early. The displayed components are rounded to one decimal; their weighted sum is 50.8 while the overlay prints 50.9, so the total cannot be recomputed exactly from the printed values. The figure's exact run configuration and code version are not recorded. No end-of-clip score is stored, and no benchmark was run for this README: there is no expert-labelled set, no test split and no MAE/RMSE/correlation log. Verified constants: `template_data.pkl` is a `float32` array of shape `(3024, 6)`; `assets/CPAP_Boxing.mp4` is 718×1280, 30 fps, 103.8 s; `requirements.txt` has seven entries and pins only `mediapipe==0.10.21`.

### 3.3 Figures committed with the repository

| Template extraction | Joint-angle annotation |
|---|---|
| ![Skeleton detected during template extraction](docs/figures/template_extraction.png) | ![Six joint angles annotated on a key frame](docs/figures/pose_annotation.png) |

![DTW alignment before and after warping](docs/figures/dtw_alignment.png)

`pose_annotation.png` is produced by `annotate_pose_angles.py` and carries Chinese labels. `dtw_alignment.png` is the illustrative warp generated by `plot_dtw_alignment.py`; it is not a recording of a second performer.

## 4. Repository layout

```
SportsEvaluation/
├── README.md                       English (this file)
├── README.zh-CN.md                 Chinese
├── LICENSE                         Apache License 2.0
├── requirements.txt                OpenCV, MediaPipe, NumPy, SciPy, fastdtw, Pillow, Matplotlib
├── .gitignore                      Ignores .venv/, __pycache__/ and outputs/
├── pose_scoring.py                 Core: angles, smoothing, DTW, scoring, video loops, overlay
├── getPoints.py                    CLI: build a template from a reference video
├── MP.py                           CLI: score a video or camera stream
├── annotate_pose_angles.py         Helper: six-angle annotation on one frame
├── getpoints_display_capture.py    Helper: frame + console composite (imported by getPoints.py)
├── make_mp_scoring_grid.py         Helper: contact sheet from scoring screenshots
├── plot_dtw_alignment.py           Helper: before/after DTW alignment figure
├── template_data.pkl               Pre-built template for the demo clip
├── assets/
│   ├── CPAP_Boxing.mp4             Demo reference / test clip
│   └── demo.gif                    Short animated preview of the clip
└── docs/
    ├── PROJECT_DOCUMENTATION.md / PROJECT_DOCUMENTATION_zh.md  Design notes (Chinese, two revisions)
    ├── SCORING_FORMULA.md / .tex / scoring_formula_zh.pdf       Formula derivation (Chinese)
    ├── paper_pose_dtw_sports_scoring.docx / project_notes_zh.docx  Paper draft and notes (Chinese)
    └── figures/                    dtw_alignment, live_scoring, pose_annotation, template_extraction (.png)
```

Helper scripts default to writing into `outputs/`, which is git-ignored and absent from a fresh checkout; `getPoints.py` does not create the parent directory for `--output`, so run `mkdir -p outputs` once before using those paths. The demo clip lives in `assets/`, but `DEFAULT_VIDEO_PATH` in `pose_scoring.py` still names `CPAP_Boxing.mp4` at the repository root, so pass the explicit path; see [7. Quick start](#7-quick-start).

## 5. Code structure

### 5.1 Layers

| Layer | Files | Responsibility |
|---|---|---|
| **Feature and score core** | `pose_scoring.py` | Landmark selection, six angles, smoothing, z-score, DTW backends, score fusion, capture loops, overlay |
| **Template path** | `getPoints.py`, `pose_scoring.py` | Read a reference clip, collect angles per detected frame, write the pickle |
| **Scoring path** | `MP.py`, `pose_scoring.py` | Read a user clip or camera, keep the rolling buffer, update after readiness, print the result |
| **Figure helpers** | `annotate_pose_angles.py`, `getpoints_display_capture.py`, `make_mp_scoring_grid.py`, `plot_dtw_alignment.py` | Annotated key frames, console composites, screenshot grids, DTW plots |
| **Data and docs** | `template_data.pkl`, `assets/`, `docs/` | Pre-built template, demo media, Chinese design and formula documents |

### 5.2 Data flow

```mermaid
flowchart LR
    A[reference clip] --> B[MediaPipe Pose] --> C[extract_angles] --> D[(template_data.pkl 3024 x 6)]
    E[user clip or camera 0] --> F[MediaPipe Pose] --> G[extract_angles] --> H[rolling buffer]
    D --> I[smooth + z-score]
    H --> I
    I --> J[DTW: fastdtw or banded NumPy] --> K[similarity / stability / rhythm] --> L[weighted 0-100 score] --> M[overlay + stdout]
```

### 5.3 Core modules

| File | Description |
|---|---|
| `pose_scoring.py` | 12 landmark indices, six angle triplets, `joint_angle()`, `extract_angles()`, `smooth_sequence()` (window 5), `normalize_sequence()` (z-score), `dtw_distance()` (fastdtw or fallback), `calculate_score()` (weights 0.65/0.20/0.15), `extract_sequence_from_video()`, `score_video_stream()` (readiness 0.8, buffer cap), `draw_score_panel()` (500×215) |
| `getPoints.py` | Template-builder CLI: prints the extracted frame count, writes the pickle, supports display, screenshots, per-frame angles and an early stop |
| `MP.py` | Scoring CLI: loads the template, runs `score_video_stream()`, prints the final score and the three components in Chinese |
| `annotate_pose_angles.py` | Draws the skeleton, six green angle arcs and Chinese labels on one frame, then adds a caption band; searches forward for a valid pose |
| `getpoints_display_capture.py` | Not a standalone CLI. `save_display_console_screenshot()` builds a frame + console image for `getPoints.py --console-screenshot` |
| `make_mp_scoring_grid.py` | Combines scoring screenshots into a titled contact sheet, resizing each to 860 px height |
| `plot_dtw_alignment.py` | Builds the before/after figure. The "user" series is synthesized by `build_user_series()`, so it is an illustrative warp, not a second performer |

## 6. Interfaces and configuration

### 6.1 Command-line flags

| Script | Flag | Default | Behaviour |
|---|---|---|---|
| `MP.py` | `--source` | `CPAP_Boxing.mp4` (stale root path) | Video path or camera index; digit-only strings open a camera |
| `MP.py` | `--template` | `template_data.pkl` | Template pickle to load |
| `MP.py` | `--no-display` | off | No OpenCV window; still prints the score |
| `MP.py` | `--ready-ratio` | `0.8` | Fraction of template frames required before live score updates |
| `MP.py` | `--screenshot` | none | Save one annotated scoring frame |
| `MP.py` | `--screenshot-frame` | `1` | Save at the Nth detected frame |
| `MP.py` | `--max-detected-frames` | none | Stop after N detected frames |
| `getPoints.py` | `--video` | `CPAP_Boxing.mp4` (stale root path) | Reference video to extract |
| `getPoints.py` | `--output` | `template_data.pkl` | Output pickle; overwrites an existing file |
| `getPoints.py` | `--display` | off | Show the extraction window; `q` stops early |
| `getPoints.py` | `--screenshot` | none | Save one 33-landmark skeleton frame |
| `getPoints.py` | `--screenshot-frame` | `20` | Save at the Nth detected frame |
| `getPoints.py` | `--print-angles` | off | Print six angles for every valid frame |
| `getPoints.py` | `--console-screenshot` | none | Save a frame + console composite; no GUI needed |
| `getPoints.py` | `--max-detected-frames` | none | Stop after N detected frames |

| Helper | Main flags and output |
|---|---|
| `annotate_pose_angles.py` | `--video`, `--output` (`outputs/pose_angle_annotation.png`), `--frame-index` (80), `--max-search` (120); writes an annotated key frame with six arcs and a Chinese caption |
| `plot_dtw_alignment.py` | `--template`, `--angle` (`right_elbow`), `--output`, `--before-output`, `--after-output`, `--points` (150); writes combined and separate before/after figures |
| `make_mp_scoring_grid.py` | `--output`, positional images; writes a contact sheet of scoring frames |
| `getpoints_display_capture.py` | no CLI; its composite PNG is written by `--console-screenshot` |

### 6.2 Feature map and scoring parameters

MediaPipe indices used: 11/12 shoulders, 13/14 elbows, 15/16 wrists, 23/24 hips, 25/26 knees, 27/28 ankles (left/right in each pair).

| Angle | Landmark indices (A–B–C) | Meaning |
|---|---|---|
| `left_elbow` | 11–13–15 | Left shoulder–elbow–wrist |
| `right_elbow` | 12–14–16 | Right shoulder–elbow–wrist |
| `left_knee` | 23–25–27 | Left hip–knee–ankle |
| `right_knee` | 24–26–28 | Right hip–knee–ankle |
| `left_hip` | 11–23–25 | Left shoulder–hip–knee |
| `right_hip` | 12–24–26 | Right shoulder–hip–knee |

| Parameter | Value | Location |
|---|---|---|
| Smoothing window | 5 frames | `smooth_sequence()` default |
| Z-score deviation floor | `1e-6` | `normalize_sequence()` |
| Scale factors: similarity / stability / rhythm | 22 / 3 / 100 | `calculate_score()` |
| Weights: similarity / stability / rhythm | 0.65 / 0.20 / 0.15 | `calculate_score()` defaults |
| Live readiness | 0.8 of template frames | `score_video_stream()`, `MP.py` |
| DTW band | `max(abs(n-m), floor(0.12*max(n,m)), 8)` | `_banded_dtw_distance()` |
| Pose confidence | 0.5 detection / 0.5 tracking | `extract_sequence_from_video()`, `score_video_stream()` |
| Score range | 0–100 | `np.clip()` in `calculate_score()` |

## 7. Quick start

Prerequisites: Python 3.9+ (the tested interpreter version is not recorded in the repository) and a working `mediapipe==0.10.21` wheel. A display is needed for the overlay; scoring a video works headless with `--no-display`. No GPU dependency is listed.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
mkdir -p outputs                   # Windows: mkdir outputs
```

Score the bundled clip with the bundled template:

```bash
python3 MP.py --source assets/CPAP_Boxing.mp4 --template template_data.pkl
```

The window shows the skeleton and score panel; press `q` to stop. `--no-display` gives the terminal-only run. `MP.py` prints Chinese labels in this exact format:

```text
最终得分：{final_score:.2f}，姿态相似度：{similarity_score:.2f}，动作稳定性：{stability_score:.2f}，节奏完整度：{rhythm_score:.2f}
```

Omitting `--video` or `--source` falls back to the stale root constant and fails in this layout; pass the path explicitly. Template rebuilding and all helper commands are in [8. Usage and reproduction](#8-usage-and-reproduction).

## 8. Usage and reproduction

| Task | Command | Output |
|---|---|---|
| Score the demo clip | `python3 MP.py --source assets/CPAP_Boxing.mp4 --template template_data.pkl` | Window + printed score |
| Score headless | `python3 MP.py --source assets/CPAP_Boxing.mp4 --template template_data.pkl --no-display` | Printed score only |
| Score a webcam | `python3 MP.py --source 0 --template template_data.pkl` | Live window |
| Save one scoring frame | `python3 MP.py --source assets/CPAP_Boxing.mp4 --template template_data.pkl --no-display --ready-ratio 0.05 --screenshot outputs/scoring_frame.png --screenshot-frame 180 --max-detected-frames 180` | Annotated PNG with an early score |
| Rebuild the template | `python3 getPoints.py --video assets/CPAP_Boxing.mp4 --output template_data.pkl` | New `template_data.pkl` |
| Print six angles per frame | `python3 getPoints.py --video assets/CPAP_Boxing.mp4 --output outputs/scratch_template.pkl --print-angles --max-detected-frames 5` | Console table + scratch template |
| Annotate six angles | `python3 annotate_pose_angles.py --video assets/CPAP_Boxing.mp4 --output outputs/pose_angle_annotation.png --frame-index 120` | Annotated PNG |
| DTW before/after figure | `python3 plot_dtw_alignment.py --template template_data.pkl --angle right_elbow --output outputs/figure4_dtw_alignment_comparison.png` | Three PNGs |
| Console composite | `python3 getPoints.py --video assets/CPAP_Boxing.mp4 --output outputs/template.pkl --console-screenshot outputs/getPoints_display_console_frame_020.png --max-detected-frames 20` | Composite PNG |

`plot_dtw_alignment.py` synthesizes its "user" series from the template (power warp, sine offset, roll, scale/shift), so the DTW figure demonstrates the alignment mechanism rather than measuring a real learner. For the scoring contact sheet, capture two frames with `--screenshot-frame 120` and `180`, then run `python3 make_mp_scoring_grid.py`; its default input paths expect the two `outputs/MP_video_scoring_full_frame_*.png` files.

## 9. Code and documentation mapping

| Documentation claim | Code | Status |
|---|---|---|
| 12 landmarks form six joint angles | `JOINT_INDEX`, `ANGLE_TRIPLETS`, `extract_angles()` | ✅ |
| Moving-average smoothing before comparison | `smooth_sequence()`, window 5 | ✅ |
| Per-dimension z-score normalisation | `normalize_sequence()` | ✅ |
| `fastdtw` preferred, banded NumPy fallback | `dtw_distance()`, `_banded_dtw_distance()`, `_full_dtw_distance()` | ✅ |
| Similarity / stability / rhythm formulas and weights | `calculate_score()` | ✅ |
| Score updates after 0.8 of template frames | `score_video_stream()`, `--ready-ratio` | ✅ |
| Live overlay with panel and progress bar | `draw_score_panel()` | ✅ |
| `docs/SCORING_FORMULA.md` divides DTW distance by `max(n, m, 1)` | `path_length = max(len(user), len(template), 1)` | ✅ |
| Both project docs describe the same angles and weights | [PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md), [PROJECT_DOCUMENTATION_zh.md](docs/PROJECT_DOCUMENTATION_zh.md) | ✅ (Chinese content in both) |
| Documentation trees/commands put `CPAP_Boxing.mp4` at the root | `DEFAULT_VIDEO_PATH = "CPAP_Boxing.mp4"` still does | ⚠️ stale after the move to `assets/` |
| Paper draft Table 4: six functional tests all passed | The table is self-reported; no test script, fixtures or result log is included | ⚠️ not reproducible from the repository |
| `docs/figures/dtw_alignment.png` compares two performances | `build_user_series()` synthesizes the user series from the template | ⚠️ illustrative, not measured data |
| "Python 3.9+" requirement | No `pyproject.toml`, `setup.py`, `runtime.txt` or CI file pins or tests an interpreter | ⚠️ not enforced by the repository |

## 10. Runtime and deployment

| Aspect | Behaviour |
|---|---|
| Execution model | One process, CPU only; frames decoded and processed sequentially, no batching or parallelism |
| Display | `cv2.imshow()` window titled "Sports Intelligent Scoring"; `q` quits; requires a GUI session |
| Headless use | `--no-display` avoids the window; `--screenshot` still renders the overlay |
| Camera input | `--source 0` (or another digit string) opens a camera; OS permission is required |
| Data handling | No HTTP client is imported; frames stay on the machine and are written only when a screenshot flag is used |
| Template trust | Templates load with `pickle.load()`; only load `template_data.pkl` files you trust, because an untrusted pickle can execute code |
| Overlay geometry | Fixed 500×215 panel at (12, 12); frames narrower than about 512 px clip it (the demo is 718 px wide) |
| Output language | Console and overlay strings are hard-coded Chinese |

## 11. Prior art and positioning

The repository has no standalone literature review. The only bibliography is the five-item reference list at the end of the Chinese paper draft; the table below records the external building blocks the code actually calls.

| Component | Role |
|---|---|
| [MediaPipe Pose](https://github.com/google-ai-edge/mediapipe) | 33 landmarks; 12 are used |
| [fastdtw](https://github.com/slaypni/fastdtw), plus the built-in banded DTW | Absorbs timing differences before scoring |
| [OpenCV](https://opencv.org/), [NumPy](https://numpy.org/), [Pillow](https://python-pillow.org/), [Matplotlib](https://matplotlib.org/) | Capture, arrays, composites and DTW plots |

The design choice is the feature layer: six joint angles plus DTW, with an explicit three-part score rather than a learned classifier. It is not a learned action-quality model and does not compare against one.

## 12. Limitations and future work

1. **Single person, full body.** MediaPipe Pose returns one landmark set; multiple people, heavy occlusion or a cropped body produce unreliable angles.
2. **Template-relative scores.** A score means "close to this template", not an absolute quality grade; scores from different templates or performers are not comparable.
3. **Angles alone cannot judge force, speed or style.** The features encode joint geometry only; rhythm is a frame-count ratio, not physical time, so frame rate and dropped detections change it; the rolling buffer is capped at template length, which saturates rhythm for longer performances.
4. **No quantitative validation.** There is no expert-labelled dataset, test split or recorded metric; the weights and scale factors are hand-set. The only recorded score is a mid-run overlay snapshot.
5. **Backend-dependent distance.** `fastdtw` and the banded fallback are different algorithms and need not return the same distance; the 12% / 8-cell band can miss a better warp, so scores are not bit-reproducible unless the backend is fixed.
6. **Coarse stability term.** `std(ΔX)` is one global standard deviation across all joint differences, so a single high-variance joint can dominate; it is not per-joint.
7. **Demo provenance is unresolved.** `assets/CPAP_Boxing.mp4`, `assets/demo.gif` and the video-frame screenshots under `docs/figures/` contain footage with Douyin, Bilibili and Youku watermarks and account IDs. No licence or permission is recorded, and `template_data.pkl` is derived from that footage.
8. **Documentation and defaults lag the layout.** `docs/PROJECT_DOCUMENTATION.md` has an English filename but Chinese content — as do the `_zh` file, the DOCX drafts and the PDF. Several doc commands/trees and `DEFAULT_VIDEO_PATH` still use `CPAP_Boxing.mp4` at the repository root, where it no longer exists.

Future work follows from these limits: calibrate weights against expert scores, make rhythm time-based and stability per-joint, add multi-person and occlusion handling, segment a routine into phases, and resolve the demo-media licence before redistribution.

## 13. License and acknowledgements

### Citation

No `CITATION.cff`, DOI, venue or citation record is included. The repository contains a Chinese paper draft at [docs/paper_pose_dtw_sports_scoring.docx](docs/paper_pose_dtw_sports_scoring.docx), but this README does not invent a citation for it.

### License

- Source code is released under the **Apache License 2.0**; see [LICENSE](LICENSE). The copyright line reads `Copyright 2026 MMiter`.
- `assets/CPAP_Boxing.mp4`, `assets/demo.gif`, the video-frame screenshots under `docs/figures/` and `template_data.pkl` (derived from the clip) are demonstration media. Their provenance and licence are not recorded; they are included for demonstration only and should not be redistributed without checking the original rights.
- The documents under `docs/` (Markdown, TeX, PDF, DOCX) have no separate licence statement; they remain with their authors.

### Acknowledgements

The prototype builds on [MediaPipe](https://github.com/google-ai-edge/mediapipe) for pose estimation, [fastdtw](https://github.com/slaypni/fastdtw) for the fast alignment path, and the OpenCV, NumPy, Pillow and Matplotlib projects for video I/O, numerics and figures. The demo footage is third-party material and is not authored by this repository.
