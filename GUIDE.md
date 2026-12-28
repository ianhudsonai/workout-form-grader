# 80/20 Companion Guide: Gym Video to 0–100 Form Grader

This guide follows **80/20 execution**: get the minimal loop working first, and only unpack the math when it directly unblocks the next step.

---

## The 5-Step Pipeline (What Actually Happens)

### Step 1 — Clean Input (Stationary Side-On Camera)
- **Why stationary side-on matters:** Unlike broadcast soccer (where a panning camera needed 3D tripod math), a phone propped on a gym bench doesn't move. Every pixel stays at a fixed scale for the whole set.
- **Auto-normalization:** iPhone `.mov` clips often store portrait video sideways with a rotation tag. Step 1 re-encodes to clean 30 fps upright H.264 so MediaPipe never sees rotated coordinates.

### Step 2 — 33 Landmarks + Height Calibration (`cm/px`)
- **MediaPipe Pose Landmarker Heavy (`RunningMode.VIDEO`):** Outputs 33 body landmarks `(x, y, visibility)` per frame. Using `VIDEO` mode feeds the previous frame's pose as a prior so joints jump far less than single-image mode.
- **Auto side selection:** Compares average visibility of left vs right joints so you can film from either side.
- **Turning pixels into real meters per second:** A joint moving `120 pixels/sec` means nothing without scale. Knowing your real height (`USER_HEIGHT_CM`):
  - Full body visible: `nose → ankle ≈ 87%` of standing height (taken at the 85th percentile so squat bottom frames don't shrink your measured height).
  - Upper-body cropped, seated, bent-over, or pull-up clips (including `lat_pulldown`, `dumbbell_row`, and `pullup`): automatically uses `shoulder → hip ≈ 30%` of standing height so tucked legs never skew scale.
- **Zero-phase Savitzky-Golay smoothing:** Fits a tiny local parabola over 9 frames (`0.3s`). Unlike a trailing moving average, it removes jitter **without delaying** the exact turnaround frame of each rep.

### Step 3 — 3-Phase Rep Segmentation & 0–100 Rubric
- **Why simple angle thresholds fail:** If you count a rep every time the elbow crosses `90°`, one tiny bounce or camera twitch logs 2 fake reps.
- **Hysteresis gating:** A rep only starts once the joint drops `22%` off rest, must commit past `58%` of range, must exceed the exercise's minimum ROM (e.g., `55°` on curls), and must last `>= 0.75s`.
- **3 Phases:**
  - **Concentric (Green):** Primary drive phase (`up` on curls/rows/pull-ups, `standing up` on squats, `pull` downward on lat pulldowns).
  - **Squeeze / Turnaround (Amber):** Frames within `6°` of peak contraction or bottom depth.
  - **Eccentric (Sky Blue):** Controlled lowering or overhead `return` phase.
- **Velocity Loss %:** Compares each rep's direction-aware **Mean Concentric Velocity (`MCV`, m/s)** against the fastest rep in the set (positive upward `vy` for curls/rows/squats/pull-ups, downward `-vy` for lat pulldowns). In real Velocity-Based Training (VBT), a `20%+` drop signals meaningful neuromuscular fatigue.
- **Transparent 0–100 Score:**
  - `35 pts` Range of Motion (actual ROM vs exercise target)
  - `25 pts` Eccentric Tempo Control (controlled lowering >= target seconds)
  - `25 pts` Joint Stability (horizontal drift of elbow/shoulder/bar path in cm)
  - `15 pts` Turnaround Squeeze / Control

### Step 4 & 5 — Dark Broadcast HUD + 0.5s Verification Gate
- **Universal H.264 (`yuv420p`, `+faststart`):** Guarantees smooth playback on Instagram Reels, LinkedIn, and iOS.
- **Automatic 0.5s Contact Sheet (Step 5):** Extracts a frame every half-second into a visual QA grid so you catch clipped limbs, flipped sides, or missed reps before sharing anything.
