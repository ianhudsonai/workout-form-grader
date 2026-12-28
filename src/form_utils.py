"""Pure NumPy/SciPy biomechanics helpers for workout rep and velocity grading.

Supports stationary side-on gym clips analyzed with MediaPipe Pose (33 landmarks):
- Automatic visible-side selection (left or right)
- Height-based pixel-to-centimeter calibration (full-body or torso fallback)
- Zero-phase Savitzky-Golay trajectory smoothing with NaN-safe fallback
- Hysteresis-gated 3-phase rep segmentation (concentric / peak squeeze / eccentric)
- Velocity-Based Training metrics (MCV, PCV, velocity loss %) and 0-100 form grading
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from scipy.signal import savgol_filter

MEDIAPIPE_POSE_HEAVY_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
)
MEDIAPIPE_POSE_HEAVY_SHA256 = (
    "64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b"
)

# MediaPipe Pose 33-landmark indices (consistent across MediaPipe Tasks Vision)
LM = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
}

# Anthropometric ratios relative to standing height (Winter, Biomechanics of Human Movement)
NOSE_TO_ANKLE_HEIGHT_RATIO = 0.87
TORSO_HEIGHT_RATIO = 0.30
UPPER_ARM_HEIGHT_RATIO = 0.186


@dataclass(frozen=True)
class ExerciseSpec:
    name: str
    display_name: str
    # Joint triplet (a, b, c) where angle is measured at vertex b
    primary_joints: Tuple[str, str, str]
    # Landmark tracked for vertical velocity (m/s)
    velocity_landmark: str
    # Landmark checked for horizontal stability drift (cm) or torso sway
    stability_landmark: str
    # Start-first order: "concentric_first" (curl, row, pullup) or "eccentric_first" (squat)
    rep_order: str
    # Prefer torso calibration when body is bent-over or legs are tucked
    prefer_torso_calibration: bool
    # Angle thresholds (degrees) for clean rep detection
    rest_angle_deg: float
    peak_angle_deg: float
    min_rom_deg: float
    target_rom_deg: float
    min_eccentric_sec: float
    ideal_eccentric_sec: float
    max_stability_drift_cm: float
    cue_rom: str
    cue_tempo: str
    cue_stability: str
    # Sign of vertical velocity during concentric phase (+1.0 upward, -1.0 downward pull)
    concentric_velocity_sign: float = 1.0
    # HUD phase legend labels: (concentric, squeeze/hold, eccentric)
    phase_labels: Tuple[str, str, str] = ("UP", "HOLD", "DOWN")


EXERCISE_SPECS: Dict[str, ExerciseSpec] = {
    "dumbbell_curl": ExerciseSpec(
        name="dumbbell_curl",
        display_name="Dumbbell Curl",
        primary_joints=("shoulder", "elbow", "wrist"),
        velocity_landmark="wrist",
        stability_landmark="elbow",
        rep_order="concentric_first",
        prefer_torso_calibration=False,
        rest_angle_deg=155.0,
        peak_angle_deg=48.0,
        min_rom_deg=55.0,
        target_rom_deg=105.0,
        min_eccentric_sec=1.4,
        ideal_eccentric_sec=2.2,
        max_stability_drift_cm=8.5,
        cue_rom="Extend fuller at bottom & squeeze higher",
        cue_tempo="Slow down the lowering phase (>1.5s)",
        cue_stability="Pin elbow closer to ribs (less swing)",
    ),
    "dumbbell_row": ExerciseSpec(
        name="dumbbell_row",
        display_name="Dumbbell Row",
        primary_joints=("shoulder", "elbow", "wrist"),
        velocity_landmark="wrist",
        stability_landmark="shoulder",
        rep_order="concentric_first",
        prefer_torso_calibration=True,
        rest_angle_deg=155.0,
        peak_angle_deg=72.0,
        min_rom_deg=45.0,
        target_rom_deg=82.0,
        min_eccentric_sec=1.3,
        ideal_eccentric_sec=2.0,
        max_stability_drift_cm=9.0,
        cue_rom="Pull elbow higher past torso",
        cue_tempo="Control the stretch on the way down",
        cue_stability="Keep torso angle steadier (less heave)",
    ),
    "squat": ExerciseSpec(
        name="squat",
        display_name="Squat",
        primary_joints=("hip", "knee", "ankle"),
        velocity_landmark="hip",
        stability_landmark="shoulder",
        rep_order="eccentric_first",
        prefer_torso_calibration=False,
        rest_angle_deg=165.0,
        peak_angle_deg=82.0,
        min_rom_deg=50.0,
        target_rom_deg=85.0,
        min_eccentric_sec=1.5,
        ideal_eccentric_sec=2.4,
        max_stability_drift_cm=11.0,
        cue_rom="Sink deeper (hip crease below knee)",
        cue_tempo="Control descent before driving up",
        cue_stability="Keep bar path stacked over mid-foot",
    ),
    "pullup": ExerciseSpec(
        name="pullup",
        display_name="Pull-Up",
        primary_joints=("shoulder", "elbow", "wrist"),
        velocity_landmark="shoulder",
        stability_landmark="hip",
        rep_order="concentric_first",
        prefer_torso_calibration=True,
        rest_angle_deg=165.0,
        peak_angle_deg=60.0,
        min_rom_deg=60.0,
        target_rom_deg=105.0,
        min_eccentric_sec=1.4,
        ideal_eccentric_sec=2.2,
        max_stability_drift_cm=10.5,
        cue_rom="Pull chin cleanly past bar & full dead-hang",
        cue_tempo="Lower with control (avoid dropping)",
        cue_stability="Brace core to cut body swing",
    ),
    "lat_pulldown": ExerciseSpec(
        name="lat_pulldown",
        display_name="Lat Pulldown",
        primary_joints=("shoulder", "elbow", "wrist"),
        velocity_landmark="wrist",
        stability_landmark="shoulder",
        rep_order="concentric_first",
        prefer_torso_calibration=True,
        rest_angle_deg=155.0,
        peak_angle_deg=45.0,
        min_rom_deg=55.0,
        target_rom_deg=100.0,
        min_eccentric_sec=1.3,
        ideal_eccentric_sec=2.0,
        max_stability_drift_cm=9.0,
        cue_rom="Pull bar cleaner to upper chest & full stretch",
        cue_tempo="Control the return overhead (>1.3s)",
        cue_stability="Keep torso steady (less lean-back)",
        concentric_velocity_sign=-1.0,
        phase_labels=("PULL", "HOLD", "RETURN"),
    ),
}


@dataclass
class CalibrationResult:
    cm_per_px: float
    method: str
    span_px: float
    side: str


@dataclass
class RepMetrics:
    rep_index: int
    start_frame: int
    peak_frame: int
    end_frame: int
    start_angle_deg: float
    peak_angle_deg: float
    rom_deg: float
    concentric_sec: float
    squeeze_sec: float
    eccentric_sec: float
    mean_concentric_vel_ms: float
    peak_concentric_vel_ms: float
    velocity_loss_pct: float
    stability_drift_cm: float
    rom_score: float
    tempo_score: float
    stability_score: float
    squeeze_score: float
    total_score: int
    cue: str


def _fill_non_finite_1d(arr: np.ndarray, default_val: float = 0.0) -> np.ndarray:
    """Linearly interpolate any NaN/Inf values in a 1D array, falling back to default_val if all-NaN."""
    out = np.asarray(arr, dtype=np.float64).copy()
    good = np.isfinite(out)
    if np.all(good):
        return out
    idx = np.where(good)[0]
    if len(idx) == 0:
        return np.full_like(out, float(default_val))
    return np.interp(np.arange(len(out), dtype=np.float64), idx.astype(np.float64), out[idx])


def compute_joint_angle_deg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Return the interior angle ABC in degrees [0, 180], guarding NaN/degenerate joints."""
    va = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    vc = np.asarray(c, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(va))
    nc = float(np.linalg.norm(vc))
    if not (np.isfinite(na) and np.isfinite(nc)) or na < 1e-6 or nc < 1e-6:
        return 180.0
    cos_val = float(np.dot(va, vc) / (na * nc))
    if not np.isfinite(cos_val):
        return 180.0
    return float(np.degrees(np.arccos(np.clip(cos_val, -1.0, 1.0))))


def pick_visible_side(vis_seq: np.ndarray) -> str:
    """Choose 'left' or 'right' based on mean landmark visibility across the clip.

    vis_seq shape: (T, 33) float visibility scores in [0, 1].
    """
    if vis_seq.ndim != 2 or vis_seq.shape[1] < 29 or len(vis_seq) == 0:
        return "right"
    left_ids = [LM["left_shoulder"], LM["left_elbow"], LM["left_wrist"], LM["left_hip"], LM["left_knee"]]
    right_ids = [LM["right_shoulder"], LM["right_elbow"], LM["right_wrist"], LM["right_hip"], LM["right_knee"]]
    left_score = float(np.nanmean(vis_seq[:, left_ids]))
    right_score = float(np.nanmean(vis_seq[:, right_ids]))
    return "left" if left_score > right_score else "right"


def smooth_landmarks_savgol(
    xy_px: np.ndarray,
    vis_seq: np.ndarray,
    min_vis: float = 0.35,
    max_gap: int = 10,
    window: int = 9,
    polyorder: int = 2,
) -> np.ndarray:
    """Interpolate short low-visibility gaps and smooth (T, 33, 2) pixel landmarks safely."""
    out = np.array(xy_px, dtype=np.float64, copy=True)
    n_frames, n_lm, _ = out.shape
    if n_frames < 2:
        return out

    idx_all = np.arange(n_frames, dtype=np.float64)
    w_eff = min(int(window), n_frames)
    if w_eff % 2 == 0:
        w_eff -= 1

    for lm_i in range(n_lm):
        finite = np.isfinite(out[:, lm_i, 0]) & np.isfinite(out[:, lm_i, 1])
        good = (vis_seq[:, lm_i] >= min_vis) & finite
        valid_idx = np.where(good)[0]
        if len(valid_idx) < 3:
            # Fallback to any finite detections so missed-pose NaNs never crash downstream math/HUD
            finite_idx = np.where(finite)[0]
            if len(finite_idx) >= 1:
                for dim in range(2):
                    out[:, lm_i, dim] = np.interp(
                        idx_all, finite_idx.astype(np.float64), out[finite_idx, lm_i, dim]
                    )
            continue

        for dim in range(2):
            vals = out[valid_idx, lm_i, dim]
            interp_full = np.interp(idx_all, valid_idx.astype(np.float64), vals)
            filled = out[:, lm_i, dim].copy()
            filled[:valid_idx[0]] = vals[0]
            filled[valid_idx[-1] + 1:] = vals[-1]
            for seg in range(len(valid_idx) - 1):
                i0, i1 = int(valid_idx[seg]), int(valid_idx[seg + 1])
                if 1 < (i1 - i0) <= max_gap:
                    filled[i0 + 1:i1] = interp_full[i0 + 1:i1]
                elif (i1 - i0) > max_gap:
                    nan_mask = ~np.isfinite(filled[i0 + 1:i1])
                    if np.any(nan_mask):
                        filled[i0 + 1:i1][nan_mask] = interp_full[i0 + 1:i1][nan_mask]

            bad_final = ~np.isfinite(filled)
            if np.any(bad_final):
                filled[bad_final] = interp_full[bad_final]

            if w_eff >= 5 and w_eff > polyorder:
                out[:, lm_i, dim] = savgol_filter(filled, window_length=w_eff, polyorder=polyorder)
            else:
                out[:, lm_i, dim] = filled

    return out


def calibrate_cm_per_pixel(
    xy_px: np.ndarray,
    vis_seq: np.ndarray,
    user_height_cm: float,
    side: Optional[str] = None,
    exercise: Optional[str] = None,
) -> CalibrationResult:
    """Convert pixel space to real centimeters using standing height anthropometry.

    Uses full-body nose-to-ankle span (~87% of standing height) for upright lifts when
    ankles are clearly visible; uses torso (shoulder-to-hip ~30% height) for bent-over /
    tucked-leg lifts (dumbbell_row, pullup) or cropped upper-body gym clips.
    """
    if user_height_cm <= 80.0 or user_height_cm >= 250.0:
        raise ValueError(f"user_height_cm={user_height_cm} is outside plausible human range (80-250 cm).")

    chosen_side = side if side in ("left", "right") else pick_visible_side(vis_seq)
    sh_i = LM[f"{chosen_side}_shoulder"]
    el_i = LM[f"{chosen_side}_elbow"]
    hp_i = LM[f"{chosen_side}_hip"]
    an_i = LM[f"{chosen_side}_ankle"]
    no_i = LM["nose"]

    prefer_torso = bool(exercise in EXERCISE_SPECS and EXERCISE_SPECS[exercise].prefer_torso_calibration)

    def _finite_pair(i1: int, i2: int) -> np.ndarray:
        return (
            np.isfinite(xy_px[:, i1, 0]) & np.isfinite(xy_px[:, i1, 1])
            & np.isfinite(xy_px[:, i2, 0]) & np.isfinite(xy_px[:, i2, 1])
        )

    # 1. Full-body vertical span (nose -> ankle) on upright standing clips
    if not prefer_torso:
        full_mask = (vis_seq[:, no_i] >= 0.55) & (vis_seq[:, an_i] >= 0.55) & _finite_pair(no_i, an_i)
        if int(full_mask.sum()) >= max(5, int(0.15 * len(xy_px))):
            spans = np.linalg.norm(xy_px[full_mask, no_i] - xy_px[full_mask, an_i], axis=1)
            span_px = float(np.percentile(spans, 85))
            if span_px > 40.0:
                cm_per_px = (user_height_cm * NOSE_TO_ANKLE_HEIGHT_RATIO) / span_px
                return CalibrationResult(cm_per_px=cm_per_px, method="full_body_nose_ankle", span_px=span_px, side=chosen_side)

    # 2. Torso length (shoulder -> hip) for bent-over, pull-up, or cropped clips
    torso_mask = (vis_seq[:, sh_i] >= 0.50) & (vis_seq[:, hp_i] >= 0.50) & _finite_pair(sh_i, hp_i)
    if int(torso_mask.sum()) >= 5:
        spans = np.linalg.norm(xy_px[torso_mask, sh_i] - xy_px[torso_mask, hp_i], axis=1)
        span_px = float(np.median(spans))
        if span_px > 25.0:
            cm_per_px = (user_height_cm * TORSO_HEIGHT_RATIO) / span_px
            return CalibrationResult(cm_per_px=cm_per_px, method="torso_shoulder_hip", span_px=span_px, side=chosen_side)

    # 3. Last resort: upper-arm length (shoulder -> elbow)
    arm_mask = (vis_seq[:, sh_i] >= 0.40) & (vis_seq[:, el_i] >= 0.40) & _finite_pair(sh_i, el_i)
    if int(arm_mask.sum()) >= 3:
        spans = np.linalg.norm(xy_px[arm_mask, sh_i] - xy_px[arm_mask, el_i], axis=1)
        span_px = float(np.median(spans))
        if span_px > 15.0:
            cm_per_px = (user_height_cm * UPPER_ARM_HEIGHT_RATIO) / span_px
            return CalibrationResult(cm_per_px=cm_per_px, method="upper_arm_fallback", span_px=span_px, side=chosen_side)

    raise ValueError("Unable to calibrate pixel scale: insufficient visible body landmarks.")


def compute_exercise_signals(
    xy_px: np.ndarray,
    cm_per_px: float,
    fps: float,
    exercise: str,
    side: str,
) -> Dict[str, np.ndarray]:
    """Compute NaN-free per-frame joint angle (deg), signed vertical velocity (m/s),
    speed magnitude (m/s), and stability coordinate (cm)."""
    if exercise not in EXERCISE_SPECS:
        raise ValueError(f"Unknown exercise '{exercise}'. Choose from: {list(EXERCISE_SPECS)}")
    spec = EXERCISE_SPECS[exercise]
    ja, jb, jc = (LM[f"{side}_{j}"] for j in spec.primary_joints)
    vel_i = LM[f"{side}_{spec.velocity_landmark}"]
    stab_i = LM[f"{side}_{spec.stability_landmark}"]

    n_frames = len(xy_px)
    angles_deg = np.zeros(n_frames, dtype=np.float64)
    for t in range(n_frames):
        angles_deg[t] = compute_joint_angle_deg(xy_px[t, ja], xy_px[t, jb], xy_px[t, jc])
    angles_deg = _fill_non_finite_1d(angles_deg, default_val=180.0)

    w_a = min(11, n_frames)
    if w_a % 2 == 0:
        w_a -= 1
    if w_a >= 5:
        angles_deg = savgol_filter(angles_deg, window_length=w_a, polyorder=2)

    dt = 1.0 / max(float(fps), 1.0)
    vel_x_px = _fill_non_finite_1d(xy_px[:, vel_i, 0], default_val=0.0)
    vel_y_px = _fill_non_finite_1d(xy_px[:, vel_i, 1], default_val=0.0)
    # Image Y grows downward, so upward movement has POSITIVE vertical velocity (-dy)
    y_m = -vel_y_px * (cm_per_px / 100.0)
    x_m = vel_x_px * (cm_per_px / 100.0)
    vy_ms = np.gradient(y_m, dt)
    vx_ms = np.gradient(x_m, dt)
    speed_ms = np.hypot(vx_ms, vy_ms)

    w_v = min(9, n_frames)
    if w_v % 2 == 0:
        w_v -= 1
    if w_v >= 5:
        vy_ms = savgol_filter(vy_ms, window_length=w_v, polyorder=2)
        speed_ms = np.clip(savgol_filter(speed_ms, window_length=w_v, polyorder=2), 0.0, 6.0)

    stab_x_cm = _fill_non_finite_1d(xy_px[:, stab_i, 0], default_val=0.0) * cm_per_px
    return {
        "angles_deg": angles_deg,
        "vy_ms": vy_ms,
        "speed_ms": speed_ms,
        "vel_xy_px": np.stack([vel_x_px, vel_y_px], axis=1),
        "stab_x_cm": stab_x_cm,
    }


def _score_single_rep(
    spec: ExerciseSpec,
    rom_deg: float,
    eccentric_sec: float,
    squeeze_sec: float,
    stability_drift_cm: float,
    velocity_loss_pct: float,
) -> Tuple[float, float, float, float, int, str]:
    """Transparent 0-100 biomechanical rep rubric:
    - ROM (35 pts)
    - Eccentric tempo control (25 pts)
    - Stability / low drift (25 pts)
    - Peak squeeze / turnaround control (15 pts, full credit at >= 0.25s)
    """
    rom_frac = float(np.clip(rom_deg / max(spec.target_rom_deg, 1.0), 0.0, 1.0))
    rom_score = 35.0 * rom_frac

    if eccentric_sec >= spec.ideal_eccentric_sec:
        tempo_score = 25.0
    elif eccentric_sec >= spec.min_eccentric_sec:
        frac = (eccentric_sec - spec.min_eccentric_sec) / max(spec.ideal_eccentric_sec - spec.min_eccentric_sec, 0.1)
        tempo_score = 18.0 + 7.0 * frac
    else:
        tempo_score = 18.0 * float(np.clip(eccentric_sec / max(spec.min_eccentric_sec, 0.1), 0.0, 1.0))

    if stability_drift_cm <= spec.max_stability_drift_cm * 0.6:
        stability_score = 25.0
    elif stability_drift_cm <= spec.max_stability_drift_cm:
        frac = 1.0 - (stability_drift_cm - spec.max_stability_drift_cm * 0.6) / (spec.max_stability_drift_cm * 0.4)
        stability_score = 17.0 + 8.0 * frac
    else:
        over = (stability_drift_cm - spec.max_stability_drift_cm) / max(spec.max_stability_drift_cm, 1.0)
        stability_score = float(np.clip(17.0 * (1.0 - 0.85 * over), 4.0, 17.0))

    squeeze_score = 15.0 * float(np.clip(squeeze_sec / 0.25, 0.35, 1.0))
    total = int(round(np.clip(rom_score + tempo_score + stability_score + squeeze_score, 0.0, 100.0)))

    pillars = [
        (rom_score / 35.0, spec.cue_rom),
        (tempo_score / 25.0, spec.cue_tempo),
        (stability_score / 25.0, spec.cue_stability),
    ]
    pillars.sort(key=lambda item: item[0])
    if total >= 88:
        if velocity_loss_pct >= 20.0:
            cue = f"Clean form | {velocity_loss_pct:.0f}% velocity loss (fatigue)"
        else:
            ecc_desc = "return" if spec.phase_labels[2].lower() == "return" else "eccentric"
            cue = f"Clean rep | {eccentric_sec:.1f}s controlled {ecc_desc}"
    else:
        cue = pillars[0][1]

    return rom_score, tempo_score, stability_score, squeeze_score, total, cue


def compute_balanced_crop_x(
    xy_px: np.ndarray,
    vis_seq: np.ndarray,
    frame_w: int,
    frame_h: int,
    target_vid_w: int = 1360,
    target_h: int = 1080,
    side: Optional[str] = None,
) -> Tuple[int, int]:
    """Compute a pose-centered horizontal crop [x0, x1) for wide (16:9) clips so the
    split-screen output stays a balanced 1920x1080 (1360 video + 560 HUD).

    Vertical or narrow clips (whose scaled width <= target_vid_w) are never cropped
    and return (0, frame_w).
    """
    if frame_w <= 0 or frame_h <= 0:
        return 0, max(int(frame_w), 0)

    scale_v = float(target_h) / float(frame_h)
    scaled_w = frame_w * scale_v
    if scaled_w <= float(target_vid_w) + 2.0:
        return 0, int(frame_w)

    crop_w = int(round(float(target_vid_w) / scale_v))
    if crop_w % 2 != 0:
        crop_w -= 1
    crop_w = max(2, min(crop_w, int(frame_w)))

    chosen_side = side if side in ("left", "right") else pick_visible_side(vis_seq)
    key_ids = [
        LM["nose"],
        LM[f"{chosen_side}_shoulder"],
        LM[f"{chosen_side}_elbow"],
        LM[f"{chosen_side}_wrist"],
        LM[f"{chosen_side}_hip"],
    ]
    xs = []
    for k in key_ids:
        if k < xy_px.shape[1]:
            mask = np.isfinite(xy_px[:, k, 0]) & (vis_seq[:, k] >= 0.35)
            if np.any(mask):
                xs.append(xy_px[mask, k, 0])

    if xs:
        all_x = np.concatenate(xs)
        # Center on midpoint of subject's full motion envelope (5th..95th pct)
        x_lo = float(np.percentile(all_x, 5))
        x_hi = float(np.percentile(all_x, 95))
        center_x = 0.5 * (x_lo + x_hi)
    else:
        center_x = 0.5 * float(frame_w)

    x0 = int(round(center_x - 0.5 * crop_w))
    x0 = max(0, min(x0, int(frame_w) - crop_w))
    return x0, x0 + crop_w


def segment_reps_and_phases(
    angles_deg: np.ndarray,
    vy_ms: np.ndarray,
    stab_x_cm: np.ndarray,
    fps: float,
    exercise: str,
) -> Tuple[List[RepMetrics], List[str]]:
    """Segment a continuous lift clip into clean reps and per-frame phases.

    Returns:
      - reps: list of RepMetrics (with 0-100 scores and Velocity Loss % vs fastest rep)
      - phases: list of length T with values in {'IDLE', 'CONCENTRIC', 'SQUEEZE', 'ECCENTRIC'}
    """
    spec = EXERCISE_SPECS[exercise]
    n_frames = len(angles_deg)
    phases = ["IDLE"] * n_frames
    if n_frames < 10:
        return [], phases

    ang_clean = _fill_non_finite_1d(angles_deg, default_val=180.0)
    vy_clean = _fill_non_finite_1d(vy_ms, default_val=0.0)
    stab_clean = _fill_non_finite_1d(stab_x_cm, default_val=0.0)

    fps_val = max(float(fps), 1.0)
    # 98th / 2nd percentiles safely capture even 1-rep clips on already SavGol-smoothed angles
    high_ref = float(np.nanpercentile(ang_clean, 98))
    low_ref = float(np.nanpercentile(ang_clean, 2))
    span_total = high_ref - low_ref
    if not np.isfinite(span_total) or span_total < spec.min_rom_deg * 0.75:
        return [], phases

    enter_thresh = high_ref - 0.22 * span_total
    commit_thresh = high_ref - 0.58 * span_total
    exit_thresh = high_ref - 0.20 * span_total

    raw_reps = []
    in_rep = False
    committed = False
    start_f = 0
    min_f = 0
    min_val = 999.0

    for t in range(n_frames):
        ang = float(ang_clean[t])
        if not in_rep:
            if ang <= enter_thresh:
                in_rep = True
                committed = False
                back = t
                while back > 0 and ang_clean[back - 1] > ang_clean[back] and (t - back) < int(0.45 * fps_val):
                    back -= 1
                start_f = back
                min_f = t
                min_val = ang
        else:
            if ang < min_val:
                min_val = ang
                min_f = t
            if ang <= commit_thresh:
                committed = True
            if ang >= exit_thresh:
                end_f = t
                while end_f + 1 < n_frames and ang_clean[end_f + 1] > ang_clean[end_f] and (end_f - t) < int(0.35 * fps_val):
                    end_f += 1
                start_ang = float(max(ang_clean[start_f], ang_clean[end_f]))
                rom = start_ang - min_val
                dur_sec = (end_f - start_f) / fps_val
                if committed and rom >= spec.min_rom_deg and dur_sec >= 0.75:
                    raw_reps.append((start_f, min_f, end_f, start_ang, min_val, rom))
                in_rep = False
                committed = False
                min_val = 999.0

    # Flush a final committed rep if the clip ended slightly before full return (>= 65% recovered)
    if in_rep and committed and (n_frames - 1) > min_f:
        end_f = n_frames - 1
        recovered_frac = (float(ang_clean[end_f]) - min_val) / max(high_ref - min_val, 1.0)
        start_ang = float(max(ang_clean[start_f], ang_clean[end_f]))
        rom = start_ang - min_val
        dur_sec = (end_f - start_f) / fps_val
        if recovered_frac >= 0.65 and rom >= spec.min_rom_deg and dur_sec >= 0.75:
            raw_reps.append((start_f, min_f, end_f, start_ang, min_val, rom))

    reps: List[RepMetrics] = []
    best_mcv: Optional[float] = None

    for idx_r, (s_f, p_f, e_f, s_ang, p_ang, rom) in enumerate(raw_reps, start=1):
        sq_lo = p_f
        while sq_lo > s_f and ang_clean[sq_lo - 1] <= p_ang + 6.0:
            sq_lo -= 1
        sq_hi = p_f
        while sq_hi < e_f and ang_clean[sq_hi + 1] <= p_ang + 6.0:
            sq_hi += 1

        if spec.rep_order == "concentric_first":
            conc_lo, conc_hi = s_f, max(s_f + 1, sq_lo)
            ecc_lo, ecc_hi = min(sq_hi, e_f - 1), e_f
            for t in range(s_f, sq_lo):
                phases[t] = "CONCENTRIC"
            for t in range(sq_lo, sq_hi + 1):
                phases[t] = "SQUEEZE"
            for t in range(sq_hi + 1, e_f + 1):
                phases[t] = "ECCENTRIC"
        else:
            ecc_lo, ecc_hi = s_f, max(s_f + 1, sq_lo)
            conc_lo, conc_hi = min(sq_hi, e_f - 1), e_f
            for t in range(s_f, sq_lo):
                phases[t] = "ECCENTRIC"
            for t in range(sq_lo, sq_hi + 1):
                phases[t] = "SQUEEZE"
            for t in range(sq_hi + 1, e_f + 1):
                phases[t] = "CONCENTRIC"

        conc_sec = max((conc_hi - conc_lo) / fps_val, 0.1)
        sq_sec = max((sq_hi - sq_lo) / fps_val, 0.03)
        ecc_sec = max((ecc_hi - ecc_lo) / fps_val, 0.1)

        conc_vy = vy_clean[conc_lo:conc_hi + 1] * spec.concentric_velocity_sign
        active_vy = conc_vy[conc_vy > 0.02]
        if len(active_vy) > 0:
            mcv = float(np.mean(active_vy))
            pcv = float(np.max(active_vy))
        else:
            mcv = float(np.mean(np.abs(conc_vy)))
            pcv = float(np.max(np.abs(conc_vy)))

        if best_mcv is None:
            best_mcv = max(mcv, 0.05)
            vel_loss = 0.0
        else:
            best_mcv = max(best_mcv, mcv)
            vel_loss = float(np.clip(100.0 * (best_mcv - mcv) / max(best_mcv, 0.05), 0.0, 80.0))

        stab_seg = stab_clean[s_f:e_f + 1]
        drift_cm = float(np.nanpercentile(stab_seg, 95) - np.nanpercentile(stab_seg, 5))

        rom_s, tmp_s, stb_s, sq_s, total_s, cue = _score_single_rep(
            spec, rom, ecc_sec, sq_sec, drift_cm, vel_loss
        )
        reps.append(
            RepMetrics(
                rep_index=idx_r,
                start_frame=s_f,
                peak_frame=p_f,
                end_frame=e_f,
                start_angle_deg=s_ang,
                peak_angle_deg=p_ang,
                rom_deg=rom,
                concentric_sec=conc_sec,
                squeeze_sec=sq_sec,
                eccentric_sec=ecc_sec,
                mean_concentric_vel_ms=mcv,
                peak_concentric_vel_ms=pcv,
                velocity_loss_pct=vel_loss,
                stability_drift_cm=drift_cm,
                rom_score=rom_s,
                tempo_score=tmp_s,
                stability_score=stb_s,
                squeeze_score=sq_s,
                total_score=total_s,
                cue=cue,
            )
        )

    return reps, phases


def verify_file_sha256(
    path: Union[str, Path],
    expected_sha256: str,
    chunk_size: int = 1024 * 1024,
) -> str:
    """Verify a file's SHA-256 hex digest in constant time before loading it.

    Raises:
        FileNotFoundError: If ``path`` does not exist or is not a regular file.
        ValueError: If ``expected_sha256`` is not a valid 64-char hex digest
            or does not match the file's computed SHA-256 digest.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"File not found for SHA-256 verification: {file_path}")

    expected = expected_sha256.strip().lower()
    if len(expected) != 64 or any(ch not in "0123456789abcdef" for ch in expected):
        raise ValueError("expected_sha256 must be a 64-character hexadecimal SHA-256 digest.")

    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            hasher.update(chunk)

    actual = hasher.hexdigest()
    if not hmac.compare_digest(actual, expected):
        raise ValueError(
            f"SHA-256 mismatch for {file_path.name}: expected {expected}, got {actual}"
        )
    return actual


def sanitize_filename(
    name: str,
    default_name: str = "input.mp4",
    strict: bool = False,
) -> str:
    """Sanitize a filename against path traversal and CLI flag injection.

    - Rejects null bytes, ASCII control characters, empty strings, ``.``, and ``..``.
    - When ``strict=False`` (default, for uploaded filenames), strips any POSIX or
      Windows directory components via ``Path(...).name`` and neutralizes leading
      hyphens (``-``) so tools like ``ffmpeg`` cannot misparse them as options.
    - When ``strict=True`` (for CLI flags), raises ``ValueError`` if ``name`` contains
      any path separator, ``..``, or leading hyphen.
    """
    if not isinstance(name, str):
        raise ValueError("Filename must be a string.")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in name):
        raise ValueError("Filename contains null byte or control characters.")

    stripped = name.strip()
    if not stripped:
        raise ValueError("Filename must not be empty.")

    if strict:
        if "/" in stripped or "\\" in stripped or ".." in stripped:
            raise ValueError(f"Unsafe filename contains path traversal or separator: {name!r}")
        if stripped in (".", "..") or stripped.startswith("-"):
            raise ValueError(f"Unsafe filename starts with '-' or is reserved: {name!r}")
        base = Path(stripped).name
        if base != stripped or base in ("", ".", ".."):
            raise ValueError(f"Unsafe filename: {name!r}")
        return base

    normalized = stripped.replace("\\", "/")
    base = Path(normalized).name
    if base in ("", ".", ".."):
        raise ValueError(f"Invalid filename: {name!r}")

    if base.startswith("-"):
        remainder = base.lstrip("-")
        if remainder in ("", ".", ".."):
            return default_name
        base = f"file_{remainder}"

    return base
