# Workout Rep & Velocity Form Grader

Turn a 10–15 second stationary side-on gym lift clip into a **dark-HUD biomechanical telemetry video** — live 33-landmark pose skeleton, height-calibrated lifting velocity (`m/s`), 3-phase rep segmentation (`Concentric / Squeeze / Eccentric`), Velocity Loss % fatigue tracking, and a transparent `0–100` form score per rep.

Built by **Ian Hudson Vieira** (supports **Dumbbell Curl**, **Dumbbell Row**, **Lat Pulldown**, **Squat**, and **Pull-Up**).

## What This Project Does

Given a short side-on gym clip and your real standing height (`USER_HEIGHT_CM`):

1. **Tracks 33 body landmarks** per frame using Google's **MediaPipe Pose Landmarker Heavy** (`mediapipe.tasks.vision.PoseLandmarker`, `RunningMode.VIDEO`) and auto-selects whichever side (`left` or `right`) faces the camera cleanly.
2. **Calibrates pixels to real centimeters** using anthropometric standing-height scaling (nose-to-ankle `0.87 × height` for full-body standing clips, with automatic torso `0.30 × height` scaling for bent-over, seated, pull-up, or cropped upper-body sets) and smooths jitter with zero-phase Savitzky-Golay filtering.
3. **Segments reps & 3 lifting phases** using hysteresis + minimum ROM gating (rejects micro-bounces between reps), separating **Concentric** (lifting or pulling), **Squeeze** (turnaround), and **Eccentric** (lowering or return).
4. **Computes Velocity-Based Training (VBT) & Form Scores:**
   - **Mean Concentric Velocity (`MCV`, m/s)** (direction-aware: upward for curls/rows/squats/pull-ups, downward for lat pulldowns) and **Velocity Loss %** across the set (real fatigue curve).
   - **Transparent `0–100` Rep Rubric:** ROM Depth (`35 pts`) + Eccentric Tempo Control (`25 pts`) + Joint Stability / Low Drift (`25 pts`) + Peak Squeeze (`15 pts`), outputting one concrete coaching cue per rep.
5. **Renders a dark telemetry split-screen H.264 MP4** (`yuv420p`, `+faststart`) plus an automatic **0.5-second QA contact sheet** so every frame can be verified visually.

## Open-Source Stack (Zero Paid API Keys)

| Component | Package / Model |
|---|---|
| 33-Landmark pose model | Google MediaPipe `pose_landmarker_heavy.task` (`mediapipe >= 0.10.20`, Tasks Vision API) |
| Signal smoothing & velocity | `scipy.signal.savgol_filter`, `numpy.gradient` |
| Biomechanics & scoring | `src/form_utils.py` (tested locally in `tests/test_form_utils.py`) |
| Video & dark HUD rendering | OpenCV (`cv2`) + `ffmpeg` (`libx264`, `yuv420p`, `+faststart`) |
| Compute | Google Colab (T4/L4 GPU or CPU) |

## Repository Layout

```text
workout-form-grader/
├── README.md                    # Project overview & quickstart
├── GUIDE.md                     # 80/20 plain-English biomechanics & CV walkthrough
├── workout_grader_colab.ipynb   # Standalone Google Colab notebook (Steps 0–5)
├── src/
│   ├── __init__.py
│   └── form_utils.py            # Pure NumPy/SciPy calibration, rep segmentation & scoring
└── tests/
    └── test_form_utils.py       # Unit tests on synthetic noisy lift clips
```

## Quickstart (Google Colab)

1. Upload `workout_grader_colab.ipynb` to [Google Colab](https://colab.research.google.com).
2. In **Step 1**, set `USER_HEIGHT_CM` to your height, pick `EXERCISE` (`"dumbbell_curl"`, `"dumbbell_row"`, `"lat_pulldown"`, `"squat"`, or `"pullup"`), and upload a 10–15s stationary side-on gym clip (`.mp4` or `.mov`).
3. Run **Step 0 → Step 5**. Inspect Step 2's skeleton check, Step 3's 3-phase waveform chart, and Step 5's **0.5s QA contact sheet** alongside the auto-downloaded MP4.

## Running Unit Tests Locally

```bash
python3 -m unittest discover -s tests -v
```
