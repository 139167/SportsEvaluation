# SportsEvaluation

A computer-vision prototype that scores a sports or martial-arts movement against
a reference performance. It extracts body landmarks with MediaPipe Pose, converts
them into six joint-angle time series, aligns the performer's sequence to the
template with Dynamic Time Warping (DTW), and returns an interpretable score out
of 100.

The default demo uses a boxing / combat-style clip (`CPAP_Boxing.mp4`) and works
for any repetitive movement with clear joint motion, such as fitness routines or
physical-education test movements.

![Live scoring](docs/figures/live_scoring.png)

## How it works

```text
reference video ──► MediaPipe Pose ──► 6 joint angles ──► template_data.pkl
                                                                  │
user video / webcam ──► MediaPipe Pose ──► 6 joint angles ──► DTW alignment
                                                                  │
                     similarity 0.65 · stability 0.20 · rhythm 0.15 ──► score
```

- **Landmarks** – MediaPipe Pose detects 33 body landmarks; 12 of them form six
  angles: left/right elbow, left/right knee, and left/right hip.
- **Features** – each frame becomes a 6-dimensional angle vector; sequences are
  smoothed with a moving average and z-score normalised.
- **Alignment** – `fastdtw` is used when installed, otherwise the module falls
  back to a banded NumPy DTW implementation, so the scorer still runs with only
  the base dependencies.
- **Score** – similarity `0.65` + stability `0.20` + rhythm `0.15`, each mapped to
  0–100 and averaged by the total weight.

The full derivation is in [docs/SCORING_FORMULA.md](docs/SCORING_FORMULA.md)
(Chinese, with a LaTeX source and PDF).

## Features

- Build a reusable template from a reference video.
- Score a recorded video or a live camera stream.
- Real-time overlay: skeleton, score panel, progress bar and hints.
- Optional screenshots for reports (`--screenshot`).
- Headless mode for batch use (`--no-display`).
- Helper scripts for angle annotation, DTW alignment plots and scoring grids.

## Quick start

Python 3.9+ is recommended. A virtual environment keeps MediaPipe isolated:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Build the reference template

```bash
python3 getPoints.py --video CPAP_Boxing.mp4 --output template_data.pkl --display
```

Drop `--display` to run without a window. A ready-made template,
`template_data.pkl`, is included, so this step is optional for the demo.

### 2. Score a movement

```bash
# from a video file
python3 MP.py --source CPAP_Boxing.mp4 --template template_data.pkl

# from the default camera
python3 MP.py --source 0 --template template_data.pkl

# final score only, no window
python3 MP.py --source CPAP_Boxing.mp4 --template template_data.pkl --no-display
```

Press `q` in the preview window to stop early.

### Useful options

| Script | Option | Purpose |
| --- | --- | --- |
| `getPoints.py` | `--screenshot PATH` | Save a frame with the 33 landmarks and skeleton |
| `getPoints.py` | `--print-angles` | Print the six angles for every valid frame |
| `getPoints.py` | `--console-screenshot PATH` | Save a screenshot that also shows console output |
| `MP.py` | `--ready-ratio 0.8` | Fraction of the template needed before scoring starts |
| `MP.py` | `--screenshot PATH` | Save one annotated scoring frame |
| `MP.py` | `--max-detected-frames N` | Stop after N valid frames |

Run either script with `--help` for the complete list.

## Results

| Template extraction | Joint-angle annotation |
| --- | --- |
| ![Template extraction](docs/figures/template_extraction.png) | ![Pose annotation](docs/figures/pose_annotation.png) |

![DTW alignment](docs/figures/dtw_alignment.png)

*DTW warping path before and after alignment; the scorer compares the aligned
angle sequences rather than raw frames.*

Sample screenshots produced by the scripts are kept locally in `outputs/`, which
is not tracked by Git.

## Project structure

```
SportsEvaluation/
├── pose_scoring.py               # Core: landmarks, angles, DTW, scoring
├── getPoints.py                  # CLI: build a template from a video
├── MP.py                         # CLI: score a video or camera stream
├── template_data.pkl             # Pre-built template for the demo clip
├── CPAP_Boxing.mp4               # Demo reference clip
├── requirements.txt
├── docs/
│   ├── PROJECT_DOCUMENTATION.md  # Design, experiments and paper outline
│   ├── SCORING_FORMULA.md/.tex   # Scoring formula derivation
│   ├── scoring_formula_zh.pdf    # Formula document (PDF)
│   ├── paper_pose_dtw_sports_scoring.docx
│   ├── project_notes_zh.docx
│   └── figures/                  # Images used in this README
├── annotate_pose_angles.py       # Dev tool: angle labels on a frame
├── getpoints_display_capture.py  # Dev tool: capture extraction frames
├── make_mp_scoring_grid.py       # Dev tool: contact sheet of scoring frames
├── plot_dtw_alignment.py         # Dev tool: before/after DTW plots
└── outputs/                      # Generated screenshots (git-ignored)
```

## Documentation

- [Project documentation](docs/PROJECT_DOCUMENTATION.md) – background, design,
  test plan and paper outline (Chinese).
- [Scoring formula](docs/SCORING_FORMULA.md) – metrics, weights and worked
  examples (Chinese).
- [Paper draft](docs/paper_pose_dtw_sports_scoring.docx) – full write-up in
  Word format (Chinese).

## Limitations

- Designed for a single person in frame with the whole body visible.
- Scores are meaningful only relative to the template they were built from.
- Angle features discard translation and scale, which is intended, but they
  cannot judge force, speed or stylistic quality.
- The demo clip is included for demonstration only; check its source before
  redistributing it.

## Acknowledgements

- [MediaPipe](https://github.com/google-ai-edge/mediapipe) for pose estimation.
- [fastdtw](https://github.com/slaypni/fastdtw) for the fast DTW implementation.

## License

Released under the [Apache License 2.0](LICENSE). The licence covers the source
code; the demo clip and the documents under `docs/` are included for
demonstration, so check their provenance before redistributing them.
