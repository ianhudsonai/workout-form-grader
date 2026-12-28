"""Unit tests for src/form_utils.py (pure NumPy/SciPy biomechanics helpers)."""

from __future__ import annotations

import hashlib
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from form_utils import (  # noqa: E402
    EXERCISE_SPECS,
    LM,
    MEDIAPIPE_POSE_HEAVY_SHA256,
    calibrate_cm_per_pixel,
    compute_balanced_crop_x,
    compute_exercise_signals,
    compute_joint_angle_deg,
    pick_visible_side,
    sanitize_filename,
    segment_reps_and_phases,
    smooth_landmarks_savgol,
    verify_file_sha256,
)


def _make_synthetic_curl_clip(
    fps: float = 30.0,
    reps_cfg=None,
    cm_per_px: float = 0.25,
    noise_px: float = 1.2,
    crop_ankles: bool = False,
):
    """Build a realistic (T, 33, 2) dumbbell curl sequence with known ground-truth geometry."""
    if reps_cfg is None:
        # (conc_sec, sq_sec, ecc_sec, min_angle_deg, elbow_drift_px)
        reps_cfg = [
            (0.9, 0.30, 2.2, 42.0, 6.0),
            (1.1, 0.25, 2.0, 44.0, 8.0),
            (1.5, 0.20, 0.7, 50.0, 45.0),  # fatigued, fast drop, elbow swing!
        ]

    rng = np.random.default_rng(42)
    angles = [160.0] * int(0.8 * fps)
    drift_profile = [0.0] * int(0.8 * fps)

    for conc_s, sq_s, ecc_s, peak_deg, drift_px in reps_cfg:
        n_c = max(3, int(round(conc_s * fps)))
        n_s = max(2, int(round(sq_s * fps)))
        n_e = max(3, int(round(ecc_s * fps)))
        c_curve = np.linspace(160.0, peak_deg, n_c)
        s_curve = np.full(n_s, peak_deg)
        e_curve = np.linspace(peak_deg, 160.0, n_e)
        rep_ang = np.concatenate([c_curve, s_curve, e_curve])
        angles.extend(rep_ang.tolist())

        # Smooth sinusoidal elbow drift during the rep
        d_curve = drift_px * np.sin(np.linspace(0, np.pi, len(rep_ang)))
        drift_profile.extend(d_curve.tolist())

        # Brief pause between reps
        angles.extend([160.0] * int(0.5 * fps))
        drift_profile.extend([0.0] * int(0.5 * fps))

    # Add a small false micro-bounce (20 deg) that must NOT count as a rep
    micro = np.concatenate([np.linspace(160.0, 140.0, 8), np.linspace(140.0, 160.0, 8)])
    angles.extend(micro.tolist())
    drift_profile.extend([0.0] * len(micro))
    angles.extend([160.0] * 12)
    drift_profile.extend([0.0] * 12)

    n_frames = len(angles)
    xy = np.zeros((n_frames, 33, 2), dtype=np.float64)
    vis = np.full((n_frames, 33), 0.15, dtype=np.float64)

    # Standing lifter facing right on a 1920x1080 frame (180cm height -> nose-ankle ~156.6cm -> ~626px at 0.25 cm/px)
    height_px = (180.0 * 0.87) / cm_per_px
    nose_xy = np.array([960.0, 180.0])
    sh_xy = np.array([950.0, 180.0 + 0.14 * height_px])
    hip_xy = np.array([945.0, 180.0 + 0.48 * height_px])
    knee_xy = np.array([950.0, 180.0 + 0.74 * height_px])
    ankle_xy = np.array([945.0, 180.0 + height_px])

    upper_arm_px = (180.0 * 0.186) / cm_per_px
    forearm_px = (180.0 * 0.146) / cm_per_px

    for t in range(n_frames):
        xy[t, LM["nose"]] = nose_xy
        xy[t, LM["right_shoulder"]] = sh_xy
        xy[t, LM["right_hip"]] = hip_xy
        xy[t, LM["right_knee"]] = knee_xy
        xy[t, LM["right_ankle"]] = ankle_xy

        el_x = sh_xy[0] + drift_profile[t]
        el_y = sh_xy[1] + upper_arm_px
        el_xy = np.array([el_x, el_y])
        xy[t, LM["right_elbow"]] = el_xy

        # Compute wrist from shoulder->elbow vector rotated by interior angle
        v_up = sh_xy - el_xy
        v_up = v_up / np.linalg.norm(v_up)
        theta = np.radians(angles[t])
        # Rotate v_up forward (+x direction) by theta
        rot = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
        v_wr = rot @ v_up
        xy[t, LM["right_wrist"]] = el_xy + v_wr * forearm_px

        for k in ["nose", "right_shoulder", "right_elbow", "right_wrist", "right_hip", "right_knee"]:
            vis[t, LM[k]] = 0.92
        vis[t, LM["right_ankle"]] = 0.10 if crop_ankles else 0.92

    if noise_px > 0:
        xy += rng.normal(0.0, noise_px, size=xy.shape)

    return xy, vis


class TestFormUtils(unittest.TestCase):
    def test_compute_joint_angle_right_straight_acute(self):
        self.assertAlmostEqual(
            compute_joint_angle_deg(np.array([0, 1]), np.array([0, 0]), np.array([1, 0])),
            90.0,
            places=4,
        )
        self.assertAlmostEqual(
            compute_joint_angle_deg(np.array([0, 1]), np.array([0, 0]), np.array([0, -1])),
            180.0,
            places=4,
        )
        self.assertAlmostEqual(
            compute_joint_angle_deg(np.array([1, 0]), np.array([0, 0]), np.array([1, 1])),
            45.0,
            places=4,
        )

    def test_pick_visible_side_auto_selects_dominant_side(self):
        vis = np.full((30, 33), 0.1)
        for k in ["left_shoulder", "left_elbow", "left_wrist", "left_hip", "left_knee"]:
            vis[:, LM[k]] = 0.90
        self.assertEqual(pick_visible_side(vis), "left")

    def test_calibrate_full_body_and_torso_fallback(self):
        xy, vis = _make_synthetic_curl_clip(cm_per_px=0.25, noise_px=0.0, crop_ankles=False)
        cal = calibrate_cm_per_pixel(xy, vis, user_height_cm=180.0)
        self.assertEqual(cal.method, "full_body_nose_ankle")
        self.assertEqual(cal.side, "right")
        self.assertAlmostEqual(cal.cm_per_px, 0.25, delta=0.015)

        xy_crop, vis_crop = _make_synthetic_curl_clip(cm_per_px=0.25, noise_px=0.0, crop_ankles=True)
        cal_crop = calibrate_cm_per_pixel(xy_crop, vis_crop, user_height_cm=180.0)
        self.assertEqual(cal_crop.method, "torso_shoulder_hip")
        self.assertTrue(0.18 <= cal_crop.cm_per_px <= 0.34)

    def test_smooth_landmarks_bridges_dropout_and_reduces_jitter(self):
        xy, vis = _make_synthetic_curl_clip(noise_px=3.0)
        # Inject a 4-frame tracking dropout
        xy[50:54, LM["right_wrist"]] = np.nan
        vis[50:54, LM["right_wrist"]] = 0.05
        sm = smooth_landmarks_savgol(xy, vis, window=9, polyorder=2)
        self.assertTrue(np.isfinite(sm[50:54, LM["right_wrist"]]).all())
        raw_diff = np.nanstd(np.diff(xy[:45, LM["right_wrist"], 1]))
        sm_diff = np.std(np.diff(sm[:45, LM["right_wrist"], 1]))
        self.assertLess(sm_diff, raw_diff)

    def test_curl_rep_segmentation_scoring_and_fatigue_velocity_loss(self):
        xy, vis = _make_synthetic_curl_clip(fps=30.0, cm_per_px=0.25, noise_px=1.0)
        sm = smooth_landmarks_savgol(xy, vis)
        cal = calibrate_cm_per_pixel(sm, vis, user_height_cm=180.0)
        sig = compute_exercise_signals(sm, cal.cm_per_px, fps=30.0, exercise="dumbbell_curl", side=cal.side)
        reps, phases = segment_reps_and_phases(
            sig["angles_deg"], sig["vy_ms"], sig["stab_x_cm"], fps=30.0, exercise="dumbbell_curl"
        )
        # Must find exact 3 real reps and ignore the trailing 20-degree micro-bounce
        self.assertEqual(len(reps), 3)
        self.assertIn("CONCENTRIC", phases)
        self.assertIn("SQUEEZE", phases)
        self.assertIn("ECCENTRIC", phases)
        # Rep 1 should score high (controlled 2.2s eccentric, low drift, full ROM)
        self.assertGreaterEqual(reps[0].total_score, 88)
        # Rep 3 (fast 0.7s drop + big elbow swing) must score clearly lower than Rep 1
        self.assertLess(reps[2].total_score, reps[0].total_score - 12)
        # Rep 3 slower concentric -> measurable positive velocity loss vs Rep 1
        self.assertGreater(reps[2].velocity_loss_pct, 15.0)
        self.assertGreater(reps[0].mean_concentric_vel_ms, 0.20)

    def test_squat_eccentric_first_phase_order(self):
        # Synthetic 2-rep squat angle curve (168 -> 78 -> 168 deg) + vertical hip velocity
        fps = 30.0
        ecc = np.linspace(168.0, 78.0, 60)   # 2.0s descent
        bot = np.full(8, 78.0)               # 0.27s bottom pause
        conc = np.linspace(78.0, 168.0, 30)  # 1.0s drive up
        rest = np.full(20, 168.0)
        ang = np.concatenate([rest, ecc, bot, conc, rest, ecc, bot, conc, rest])
        # Upward hip velocity is negative on descent, positive on ascent
        vy = np.gradient(- (168.0 - ang) * 0.008, 1.0 / fps)
        stab = np.full_like(ang, 100.0)

        reps, phases = segment_reps_and_phases(ang, vy, stab, fps=fps, exercise="squat")
        self.assertEqual(len(reps), 2)
        self.assertEqual(phases[reps[0].start_frame + 10], "ECCENTRIC")
        self.assertEqual(phases[reps[0].end_frame - 10], "CONCENTRIC")
        self.assertGreater(reps[0].eccentric_sec, 1.4)
        self.assertGreaterEqual(reps[0].total_score, 90)

    def test_nan_joint_with_low_vis_never_propagates_nan(self):
        xy, vis = _make_synthetic_curl_clip(noise_px=0.5)
        # Simulate ankle with only 1 visible frame and NaN gaps on a squat/curl clip
        xy[:, LM["right_wrist"]] = np.nan
        vis[:, LM["right_wrist"]] = 0.05
        xy[10, LM["right_wrist"]] = [1000.0, 500.0]
        sm = smooth_landmarks_savgol(xy, vis)
        sig = compute_exercise_signals(sm, cm_per_px=0.25, fps=30.0, exercise="dumbbell_curl", side="right")
        self.assertTrue(np.isfinite(sig["angles_deg"]).all())
        self.assertTrue(np.isfinite(sig["vy_ms"]).all())
        self.assertTrue(np.isfinite(sig["stab_x_cm"]).all())

    def test_single_rep_and_truncated_final_rep_and_zero_rep_clips(self):
        fps = 30.0
        # 0-rep static clip
        ang_flat = np.full(120, 160.0)
        reps0, _ = segment_reps_and_phases(ang_flat, np.zeros(120), np.full(120, 50.0), fps=fps, exercise="dumbbell_curl")
        self.assertEqual(len(reps0), 0)

        # 1-rep clip with long idle margins (previously broke 8th-percentile)
        rep1 = np.concatenate([
            np.full(150, 160.0),
            np.linspace(160.0, 48.0, 28),
            np.full(8, 48.0),
            np.linspace(48.0, 160.0, 55),
            np.full(150, 160.0),
        ])
        vy1 = np.gradient((160.0 - rep1) * 0.004, 1.0 / fps)
        reps1, _ = segment_reps_and_phases(rep1, vy1, np.full_like(rep1, 50.0), fps=fps, exercise="dumbbell_curl")
        self.assertEqual(len(reps1), 1)

        # Final rep truncated at 75% recovery before hitting full rest
        trunc = np.concatenate([
            np.full(20, 160.0),
            np.linspace(160.0, 48.0, 28),
            np.full(8, 48.0),
            np.linspace(48.0, 132.0, 40),  # 75% recovered (132 vs 160)
        ])
        vy_t = np.gradient((160.0 - trunc) * 0.004, 1.0 / fps)
        reps_t, _ = segment_reps_and_phases(trunc, vy_t, np.full_like(trunc, 50.0), fps=fps, exercise="dumbbell_curl")
        self.assertEqual(len(reps_t), 1)

    def test_velocity_loss_tracks_running_fastest_rep_and_row_prefers_torso_calib(self):
        # Rep 1 slow (groove-in), Rep 2 fast (best), Rep 3 fatigued -> must report real loss vs Rep 2!
        xy, vis = _make_synthetic_curl_clip(
            fps=30.0,
            reps_cfg=[
                (1.4, 0.25, 2.0, 45.0, 6.0),  # slower groove-in
                (0.8, 0.25, 2.0, 45.0, 6.0),  # fastest rep
                (1.5, 0.25, 2.0, 45.0, 6.0),  # fatigued
            ],
            noise_px=0.2,
        )
        sm = smooth_landmarks_savgol(xy, vis)
        cal_row = calibrate_cm_per_pixel(sm, vis, user_height_cm=180.0, exercise="dumbbell_row")
        self.assertEqual(cal_row.method, "torso_shoulder_hip")

        cal = calibrate_cm_per_pixel(sm, vis, user_height_cm=180.0, exercise="dumbbell_curl")
        sig = compute_exercise_signals(sm, cal.cm_per_px, fps=30.0, exercise="dumbbell_curl", side=cal.side)
        reps, _ = segment_reps_and_phases(sig["angles_deg"], sig["vy_ms"], sig["stab_x_cm"], fps=30.0, exercise="dumbbell_curl")
        self.assertEqual(len(reps), 3)
        self.assertEqual(reps[1].velocity_loss_pct, 0.0)
        self.assertGreater(reps[2].velocity_loss_pct, 25.0)

    def test_coaching_cues_are_strictly_printable_ascii(self):
        # OpenCV Hershey fonts render non-ASCII characters (like middle-dot) as '?'
        xy, vis = _make_synthetic_curl_clip(
            fps=30.0,
            reps_cfg=[
                (0.8, 0.30, 2.2, 42.0, 5.0),   # clean rep (>=88)
                (1.5, 0.30, 2.2, 42.0, 5.0),   # clean form + >=20% velocity loss
                (1.4, 0.20, 0.8, 52.0, 42.0),  # low score -> pillar cue
            ],
            noise_px=0.3,
        )
        sm = smooth_landmarks_savgol(xy, vis)
        cal = calibrate_cm_per_pixel(sm, vis, user_height_cm=180.0, exercise="dumbbell_curl")
        sig = compute_exercise_signals(sm, cal.cm_per_px, fps=30.0, exercise="dumbbell_curl", side=cal.side)
        reps, _ = segment_reps_and_phases(sig["angles_deg"], sig["vy_ms"], sig["stab_x_cm"], fps=30.0, exercise="dumbbell_curl")
        self.assertEqual(len(reps), 3)
        for r in reps:
            self.assertTrue(all(32 <= ord(ch) <= 126 for ch in r.cue), f"Non-ASCII cue: {r.cue!r}")

    def test_compute_balanced_crop_x_wide_vs_portrait(self):
        # 16:9 clip (1280x720) with subject shifted toward left-center (x ~ 420)
        xy = np.full((30, 33, 2), np.nan)
        vis = np.zeros((30, 33))
        for name, x_val, y_val in [
            ("nose", 410.0, 120.0),
            ("left_shoulder", 425.0, 200.0),
            ("left_elbow", 420.0, 330.0),
            ("left_wrist", 380.0, 300.0),
            ("left_hip", 430.0, 450.0),
        ]:
            xy[:, LM[name]] = [x_val, y_val]
            vis[:, LM[name]] = 0.95

        x0, x1 = compute_balanced_crop_x(xy, vis, frame_w=1280, frame_h=720, target_vid_w=1360, target_h=1080, side="left")
        self.assertGreaterEqual(x0, 0)
        self.assertLessEqual(x1, 1280)
        self.assertEqual((x1 - x0) % 2, 0)
        # Subject envelope [380, 430] must be safely inside crop with generous margin
        self.assertLess(x0, 300)
        self.assertGreater(x1, 550)
        self.assertAlmostEqual((x1 - x0) * (1080.0 / 720.0), 1360.0, delta=4.0)

        # Portrait 9:16 clip (608x1080) must NOT be cropped
        px0, px1 = compute_balanced_crop_x(xy, vis, frame_w=608, frame_h=1080, target_vid_w=1360, target_h=1080, side="left")
        self.assertEqual((px0, px1), (0, 608))

    def test_verify_file_sha256_match_mismatch_and_missing(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            model_file = Path(tmpdir) / "pose_landmarker_heavy.task"
            payload = b"mediapipe-pose-landmarker-verified-bytes"
            model_file.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()

            self.assertEqual(verify_file_sha256(model_file, digest), digest)
            self.assertEqual(verify_file_sha256(str(model_file), digest.upper()), digest)
            self.assertEqual(len(MEDIAPIPE_POSE_HEAVY_SHA256), 64)

            with self.assertRaises(ValueError):
                verify_file_sha256(model_file, "0" * 64)
            with self.assertRaises(ValueError):
                verify_file_sha256(model_file, "short-hex")
            with self.assertRaises(FileNotFoundError):
                verify_file_sha256(Path(tmpdir) / "missing.task", digest)

    def test_sanitize_filename_upload_and_strict_cli_modes(self):
        self.assertEqual(sanitize_filename("../../etc/passwd"), "passwd")
        self.assertEqual(sanitize_filename("..\\..\\gym\\curl.mov"), "curl.mov")
        self.assertEqual(sanitize_filename("-evil.mp4"), "file_evil.mp4")
        self.assertEqual(sanitize_filename("---", default_name="input.mp4"), "input.mp4")
        self.assertEqual(sanitize_filename("dumbbell_curl_side.mp4"), "dumbbell_curl_side.mp4")

        for bad in ["", "   ", ".", "..", "../../..", "clip\x00.mp4", "bad\rname.mp4"]:
            with self.assertRaises(ValueError):
                sanitize_filename(bad)

        self.assertEqual(sanitize_filename("demo_v1.mp4", strict=True), "demo_v1.mp4")
        self.assertEqual(sanitize_filename("qa_sheet_v1", strict=True), "qa_sheet_v1")
        for bad_cli in ["../evil.mp4", "-evil.mp4", "../bad", "sub/out.mp4", "sub\\out.mp4", "a..b"]:
            with self.assertRaises(ValueError):
                sanitize_filename(bad_cli, strict=True)

    def test_lat_pulldown_downward_velocity_fatigue_and_ascii_cues(self):
        spec = EXERCISE_SPECS["lat_pulldown"]
        self.assertEqual(spec.display_name, "Lat Pulldown")
        self.assertEqual(spec.concentric_velocity_sign, -1.0)
        self.assertEqual(spec.phase_labels, ("PULL", "HOLD", "RETURN"))
        self.assertTrue(spec.prefer_torso_calibration)

        # Synthetic 3-rep seated lat pulldown: overhead extension (155 deg, high wrist)
        # -> downward pull (40 deg, lower wrist, negative vy) -> controlled overhead return.
        fps = 30.0
        reps_cfg = [
            (1.1, 0.35, 1.8, 40.0, 2.5),  # Rep 1: crisp fast pull, controlled return
            (1.2, 0.35, 1.8, 42.0, 3.0),  # Rep 2: steady
            (1.8, 0.30, 1.6, 44.0, 3.5),  # Rep 3: fatigued slower downward pull (>25% loss)
        ]
        angles = [155.0] * int(0.8 * fps)
        vy_list = [0.0] * int(0.8 * fps)
        stab_list = [100.0] * int(0.8 * fps)
        pull_travel_m = 0.55

        for conc_s, sq_s, ecc_s, peak_deg, drift_cm in reps_cfg:
            n_c = int(round(conc_s * fps))
            n_s = int(round(sq_s * fps))
            n_e = int(round(ecc_s * fps))
            c_ang = np.linspace(155.0, peak_deg, n_c)
            s_ang = np.full(n_s, peak_deg)
            e_ang = np.linspace(peak_deg, 155.0, n_e)
            rep_ang = np.concatenate([c_ang, s_ang, e_ang])
            angles.extend(rep_ang.tolist())

            # Negative vy during concentric pull down, tiny +vy jitter at turnaround, positive vy on return up
            c_vy = -np.full(n_c, pull_travel_m / conc_s) * np.sin(np.linspace(0.25, np.pi - 0.25, n_c))
            s_vy = np.zeros(n_s)
            e_vy = np.full(n_e, pull_travel_m / ecc_s) * np.sin(np.linspace(0.25, np.pi - 0.25, n_e))
            vy_list.extend(np.concatenate([c_vy, s_vy, e_vy]).tolist())

            d_curve = 100.0 + drift_cm * np.sin(np.linspace(0.0, np.pi, len(rep_ang)))
            stab_list.extend(d_curve.tolist())

            angles.extend([155.0] * int(0.6 * fps))
            vy_list.extend([0.0] * int(0.6 * fps))
            stab_list.extend([100.0] * int(0.6 * fps))

        reps, phases = segment_reps_and_phases(
            np.asarray(angles, dtype=np.float64),
            np.asarray(vy_list, dtype=np.float64),
            np.asarray(stab_list, dtype=np.float64),
            fps=fps,
            exercise="lat_pulldown",
        )
        self.assertEqual(len(reps), 3)
        self.assertEqual(phases[reps[0].start_frame + 5], "CONCENTRIC")
        self.assertEqual(phases[reps[0].peak_frame], "SQUEEZE")
        self.assertEqual(phases[reps[0].end_frame - 5], "ECCENTRIC")

        # Downward concentric speed must be accurately measured as positive MCV/PCV
        self.assertGreater(reps[0].mean_concentric_vel_ms, 0.30)
        self.assertGreater(reps[0].peak_concentric_vel_ms, reps[0].mean_concentric_vel_ms)
        # Rep 3 slower pull must register >= 25% velocity loss vs Rep 1
        self.assertEqual(reps[0].velocity_loss_pct, 0.0)
        self.assertGreater(reps[2].velocity_loss_pct, 25.0)
        # Clean reps should score >= 88, mention "controlled return" or fatigue, and be strictly ASCII
        self.assertGreaterEqual(reps[0].total_score, 88)
        self.assertIn("controlled return", reps[0].cue)
        self.assertIn("velocity loss", reps[2].cue)
        for r in reps:
            self.assertTrue(all(32 <= ord(ch) <= 126 for ch in r.cue), f"Non-ASCII cue: {r.cue!r}")

        # Verify torso calibration is preferred even when ankles are visible
        xy_full, vis_full = _make_synthetic_curl_clip(cm_per_px=0.25, noise_px=0.0, crop_ankles=False)
        cal_lp = calibrate_cm_per_pixel(xy_full, vis_full, user_height_cm=178.0, exercise="lat_pulldown")
        self.assertEqual(cal_lp.method, "torso_shoulder_hip")


if __name__ == "__main__":
    unittest.main()
