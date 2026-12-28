"""Headless local runner for the Workout Rep & Velocity Form Grader.

Runs the MediaPipe Tasks PoseLandmarker Heavy + src/form_utils.py + dark
telemetry HUD pipeline and exports full-clip <=0.5s QA contact sheets.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from form_utils import (  # noqa: E402
    EXERCISE_SPECS,
    LM,
    MEDIAPIPE_POSE_HEAVY_SHA256,
    calibrate_cm_per_pixel,
    compute_balanced_crop_x,
    compute_exercise_signals,
    sanitize_filename,
    segment_reps_and_phases,
    smooth_landmarks_savgol,
    verify_file_sha256,
)

PHASE_BGR = {
    "CONCENTRIC": (128, 222, 74),   # Emerald Green
    "SQUEEZE":    (55, 210, 250),   # Amber Gold
    "ECCENTRIC":  (248, 189, 56),   # Sky Blue
    "IDLE":       (138, 148, 162),  # Muted Slate
}
BG_DARK = (24, 17, 11)              # Deep Obsidian Navy (BGR)
CARD_DARK = (38, 28, 20)
BORDER_DARK = (70, 56, 44)
GRID_DARK = (54, 43, 33)
TEXT_HI = (246, 248, 252)
TEXT_LO = (156, 168, 182)


def draw_box(img, x1, y1, x2, y2, fill, alpha=0.82, border=None):
    ov = img.copy()
    cv2.rectangle(ov, (x1, y1), (x2, y2), fill, -1)
    cv2.addWeighted(ov, alpha, img, 1.0 - alpha, 0, img)
    if border is not None:
        cv2.rectangle(img, (x1, y1), (x2, y2), border, 1, cv2.LINE_AA)


def draw_dashed_line(img, p1, p2, color, thickness=1, dash_len=8, gap_len=6):
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    dist = float(np.hypot(x2 - x1, y2 - y1))
    if dist < 1.0:
        return
    ux, uy = (x2 - x1) / dist, (y2 - y1) / dist
    cur = 0.0
    step = float(dash_len + gap_len)
    while cur < dist:
        seg_end = min(dist, cur + dash_len)
        a = (int(round(x1 + ux * cur)), int(round(y1 + uy * cur)))
        b = (int(round(x1 + ux * seg_end)), int(round(y1 + uy * seg_end)))
        cv2.line(img, a, b, color, thickness, cv2.LINE_AA)
        cur += step


def draw_angle_arc(img, p_a, p_b, p_c, color, radius=42):
    """Draw a translucent filled interior angle sector and crisp arc rim at joint vertex p_b."""
    if not (np.isfinite(p_a).all() and np.isfinite(p_b).all() and np.isfinite(p_c).all()):
        return
    va = p_a - p_b
    vc = p_c - p_b
    if np.linalg.norm(va) < 12.0 or np.linalg.norm(vc) < 12.0:
        return
    a1 = float(np.degrees(np.arctan2(va[1], va[0]))) % 360.0
    a2 = float(np.degrees(np.arctan2(vc[1], vc[0]))) % 360.0
    diff = (a2 - a1) % 360.0
    if diff <= 180.0:
        start_deg, end_deg = a1, a1 + diff
    else:
        start_deg, end_deg = a2, a2 + (360.0 - diff)
    center = (int(round(p_b[0])), int(round(p_b[1])))
    ov = img.copy()
    cv2.ellipse(ov, center, (radius, radius), 0.0, start_deg, end_deg, color, -1, cv2.LINE_AA)
    cv2.addWeighted(ov, 0.24, img, 0.76, 0.0, img)
    cv2.ellipse(img, center, (radius, radius), 0.0, start_deg, end_deg, color, 2, cv2.LINE_AA)


def draw_score_ring(img, center, radius, score_val):
    col = (128, 222, 74) if score_val >= 88 else ((55, 210, 250) if score_val >= 72 else (95, 105, 248))
    cv2.circle(img, center, radius, (52, 42, 34), 8, cv2.LINE_AA)
    sweep = int(round(360.0 * np.clip(score_val / 100.0, 0.0, 1.0)))
    if sweep > 0:
        cv2.ellipse(img, center, (radius, radius), -90, 0, sweep, col, 8, cv2.LINE_AA)
    txt = f"{score_val}" if score_val > 0 else "--"
    (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 1.05, 2)
    cv2.putText(img, txt, (center[0] - tw // 2, center[1] + th // 2 - 4), cv2.FONT_HERSHEY_SIMPLEX, 1.05, TEXT_HI, 2, cv2.LINE_AA)
    (sw, _), _ = cv2.getTextSize("/100", cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
    cv2.putText(img, "/100", (center[0] - sw // 2, center[1] + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_LO, 1, cv2.LINE_AA)


def export_qa_contact_sheets(
    video_path: Path,
    out_dir: Path,
    sheet_prefix: str = "qa_sheet",
    interval_sec: float = 0.5,
    tile_w: int = 640,
    cols: int = 4,
    chunk_size: int = 16,
) -> List[Path]:
    """Extract full-clip <=0.5s contact sheets chunked so no trailing frames are dropped."""
    safe_prefix = sanitize_filename(sheet_prefix, default_name="qa_sheet", strict=True)
    out_dir_resolved = out_dir.resolve()
    cap = cv2.VideoCapture(str(video_path.resolve()))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames <= 0:
        cap.release()
        raise RuntimeError(f"Could not read frames from {video_path}")

    duration_sec = (total_frames - 1) / max(fps, 1.0)
    sample_times: List[float] = []
    t_cur = 0.0
    while t_cur <= duration_sec + 1e-6:
        sample_times.append(t_cur)
        t_cur += interval_sec
    if duration_sec - sample_times[-1] > 0.15:
        sample_times.append(duration_sec)

    tiles = []
    for t_s in sample_times:
        f_idx = min(total_frames - 1, max(0, int(round(t_s * fps))))
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        fh, fw = frame.shape[:2]
        th = int(round(fh * (tile_w / float(fw))))
        if th % 2 != 0:
            th += 1
        tile = cv2.resize(frame, (tile_w, th), interpolation=cv2.INTER_AREA)
        badge = f"t={t_s:04.1f}s (f{f_idx})"
        (bw, bh), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(tile, (6, th - bh - 12), (14 + bw, th - 4), (12, 12, 12), -1)
        cv2.putText(tile, badge, (10, th - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 240, 255), 1, cv2.LINE_AA)
        tiles.append(tile)
    cap.release()

    saved: List[Path] = []
    for s_idx, start_k in enumerate(range(0, len(tiles), chunk_size), start=1):
        chunk = tiles[start_k:start_k + chunk_size]
        h_q, w_q = chunk[0].shape[:2]
        rows = (len(chunk) + cols - 1) // cols
        grid = np.zeros((rows * h_q, cols * w_q, 3), dtype=np.uint8)
        for idx_q, im_q in enumerate(chunk):
            rq, cq = divmod(idx_q, cols)
            grid[rq * h_q:(rq + 1) * h_q, cq * w_q:(cq + 1) * w_q] = im_q
        sheet_path = (out_dir_resolved / f"{safe_prefix}_part{s_idx}.jpg").resolve()
        if not sheet_path.is_relative_to(out_dir_resolved):
            raise ValueError(f"Refusing to write contact sheet outside out_dir: {sheet_path}")
        cv2.imwrite(str(sheet_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        saved.append(sheet_path)
    return saved


def run_pipeline(
    clip_path: Path,
    model_path: Path,
    output_dir: Path,
    output_name: str,
    exercise: str = "dumbbell_curl",
    height_cm: float = 178.0,
    side_override: Optional[str] = None,
    sheet_prefix: str = "qa_sheet",
    qa_interval: float = 0.5,
    expected_model_sha256: Optional[str] = MEDIAPIPE_POSE_HEAVY_SHA256,
) -> dict:
    assert exercise in EXERCISE_SPECS, f"Choose exercise from {list(EXERCISE_SPECS)}"
    safe_output_name = sanitize_filename(output_name, default_name="demo.mp4", strict=True)
    safe_sheet_prefix = sanitize_filename(sheet_prefix, default_name="qa_sheet", strict=True)

    resolved_model_path = model_path.resolve()
    if expected_model_sha256:
        verify_file_sha256(resolved_model_path, expected_model_sha256)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_dir_resolved = output_dir.resolve()
    raw_out = (output_dir_resolved / f"raw_{safe_output_name}").resolve()
    final_mp4 = (output_dir_resolved / safe_output_name).resolve()
    metrics_path = (output_dir_resolved / f"{Path(safe_output_name).stem}_metrics.json").resolve()
    for out_path in (raw_out, final_mp4, metrics_path):
        if not out_path.is_relative_to(output_dir_resolved):
            raise ValueError(f"Refusing to write outside output_dir: {out_path}")

    cap = cv2.VideoCapture(str(clip_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if frame_w <= 0 or frame_h <= 0:
        raise RuntimeError(f"Could not open input clip: {clip_path}")

    print(f"Input clip: {clip_path.name} ({frame_w}x{frame_h} @ {fps:.2f} fps, {total_frames} frames)")

    # Step 2: MediaPipe Pose Landmarker Heavy (VIDEO mode)
    base_opts = mp_python.BaseOptions(model_asset_path=str(resolved_model_path))
    landmarker_opts = mp_vision.PoseLandmarkerOptions(
        base_options=base_opts,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.45,
        min_pose_presence_confidence=0.45,
        min_tracking_confidence=0.45,
    )

    raw_xy = []
    raw_vis = []
    cap = cv2.VideoCapture(str(clip_path))
    with mp_vision.PoseLandmarker.create_from_options(landmarker_opts) as landmarker:
        f_i = 0
        prev_ts_ms = -1
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = max(prev_ts_ms + 1, int(round(f_i * 1000.0 / max(fps, 1.0))))
            prev_ts_ms = ts_ms
            res = landmarker.detect_for_video(mp_img, ts_ms)

            xy_f = np.full((33, 2), np.nan, dtype=np.float64)
            vis_f = np.zeros(33, dtype=np.float64)
            if res.pose_landmarks and len(res.pose_landmarks) > 0:
                for k, lm in enumerate(res.pose_landmarks[0]):
                    xy_f[k, 0] = lm.x * frame_w
                    xy_f[k, 1] = lm.y * frame_h
                    vis_raw = getattr(lm, "visibility", None)
                    in_frame = (-0.02 <= lm.x <= 1.02) and (-0.02 <= lm.y <= 1.02)
                    vis_f[k] = (float(vis_raw) if vis_raw is not None else 1.0) if in_frame else 0.0
            raw_xy.append(xy_f)
            raw_vis.append(vis_f)
            f_i += 1
    cap.release()

    raw_xy = np.asarray(raw_xy, dtype=np.float64)
    raw_vis = np.asarray(raw_vis, dtype=np.float64)
    n_detected = int(np.sum(np.isfinite(raw_xy[:, LM["right_shoulder"], 0])))
    print(f"Pose detected on {n_detected}/{len(raw_xy)} frames ({100.0 * n_detected / max(len(raw_xy), 1):.1f}%)")

    smooth_xy = smooth_landmarks_savgol(raw_xy, raw_vis, min_vis=0.35, max_gap=10, window=9, polyorder=2)
    calib = calibrate_cm_per_pixel(smooth_xy, raw_vis, user_height_cm=height_cm, side=side_override, exercise=exercise)
    signals = compute_exercise_signals(smooth_xy, calib.cm_per_px, fps=fps, exercise=exercise, side=calib.side)

    print(f"Auto-selected camera side: {calib.side.upper()}")
    print(f"Calibration: {calib.cm_per_px:.4f} cm/px via {calib.method} (span = {calib.span_px:.1f} px)")

    # Step 3: 3-Phase Rep Segmentation & 0-100 Form Grading
    reps, phases = segment_reps_and_phases(
        signals["angles_deg"],
        signals["vy_ms"],
        signals["stab_x_cm"],
        fps=fps,
        exercise=exercise,
    )

    spec = EXERCISE_SPECS[exercise]
    p_conc, p_hold, p_ecc = spec.phase_labels
    tempo_col = f"Tempo ({p_conc[0]}/{p_hold[0]}/{p_ecc[0]})"
    print(f"\n=== {spec.display_name.upper()} — {len(reps)} REPS GRADED ===")
    print(f"{'Rep':>3} | {'Score':>7} | {'ROM':>7} | {tempo_col:>15} | {'MCV':>8} | {'PCV':>8} | {'V-Loss':>7} | {'Drift':>7} | Coaching Cue")
    print("-" * 116)
    for r in reps:
        tempo_str = f"{r.concentric_sec:.1f}/{r.squeeze_sec:.1f}/{r.eccentric_sec:.1f}s"
        print(
            f"#{r.rep_index:>2} | {r.total_score:>3}/100 | {r.rom_deg:>4.0f}deg | {tempo_str:>15} | "
            f"{r.mean_concentric_vel_ms:>5.2f}m/s | {r.peak_concentric_vel_ms:>5.2f}m/s | {r.velocity_loss_pct:>5.1f}% | "
            f"{r.stability_drift_cm:>5.1f}cm | {r.cue}"
        )

    # Step 4: Render Dark Telemetry Broadcast HUD MP4 (balanced 1920x1080 on 16:9, natural on 9:16)
    target_h = 1080
    hud_w = 560
    crop_x0, crop_x1 = compute_balanced_crop_x(
        smooth_xy, raw_vis, frame_w, frame_h, target_vid_w=1360, target_h=target_h, side=calib.side
    )
    crop_w = crop_x1 - crop_x0
    scale_v = target_h / float(frame_h)
    vid_w = 1360 if crop_w < frame_w else int(round(crop_w * scale_v))
    if vid_w % 2 != 0:
        vid_w += 1
    scale_x = vid_w / float(crop_w)
    scale_y = target_h / float(frame_h)
    out_w = vid_w + hud_w
    out_h = target_h

    writer = cv2.VideoWriter(str(raw_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (out_w, out_h))
    ja, jb, jc = (LM[f"{calib.side}_{j}"] for j in spec.primary_joints)
    sh_i = LM[f"{calib.side}_shoulder"]
    hp_i = LM[f"{calib.side}_hip"]
    kn_i = LM[f"{calib.side}_knee"]
    an_i = LM[f"{calib.side}_ankle"]

    # Draw lower leg only if full leg is cleanly visible (prevents floating half-thigh stubs)
    show_lower_leg = bool(
        exercise == "squat"
        or (np.nanmean(raw_vis[:, kn_i]) >= 0.65 and np.nanmean(raw_vis[:, an_i]) >= 0.55)
    )

    # Determine consistent facing direction once per clip so the joint-angle pill
    # stays smoothly anchored on the outer side of the joint without flipping mid-rep
    no_i = LM["nose"]
    wr_i = LM[f"{calib.side}_wrist"]
    face_dx = float(np.nanmedian(smooth_xy[:, no_i, 0] - smooth_xy[:, sh_i, 0]))
    if not np.isfinite(face_dx) or abs(face_dx) < 4.0:
        face_dx = float(np.nanmedian(smooth_xy[:, wr_i, 0] - smooth_xy[:, sh_i, 0]))
    pill_on_right = bool(face_dx <= 0.0)

    vel_trail = []
    wave_win_frames = int(round(5.0 * fps))

    def latest_rep_at(f_idx: int):
        done = [r for r in reps if r.end_frame <= f_idx]
        return done[-1] if done else None

    cap = cv2.VideoCapture(str(clip_path))
    for f_idx in range(len(smooth_xy)):
        ok, frame = cap.read()
        if not ok:
            break
        cropped = frame[:, crop_x0:crop_x1]
        left = cv2.resize(
            cropped,
            (vid_w, out_h),
            interpolation=cv2.INTER_LINEAR if scale_y > 1.0 else cv2.INTER_AREA,
        )
        pts = smooth_xy[f_idx].copy()
        pts[:, 0] = (pts[:, 0] - float(crop_x0)) * scale_x
        pts[:, 1] = pts[:, 1] * scale_y
        vis_f = raw_vis[f_idx]
        ph = phases[f_idx] if f_idx < len(phases) else "IDLE"
        ph_col = PHASE_BGR[ph]

        # 1. Clean active-side biomechanical reference chain (zero far-side ghost overlap)
        anchor_edges = [(sh_i, hp_i)]
        if show_lower_leg:
            anchor_edges.extend([(hp_i, kn_i), (kn_i, an_i)])
        for u, v in anchor_edges:
            if vis_f[u] >= 0.45 and vis_f[v] >= 0.45 and np.isfinite(pts[u]).all() and np.isfinite(pts[v]).all():
                cv2.line(left, tuple(pts[u].astype(int)), tuple(pts[v].astype(int)), (30, 36, 44), 5, cv2.LINE_AA)
                cv2.line(left, tuple(pts[u].astype(int)), tuple(pts[v].astype(int)), (145, 162, 178), 2, cv2.LINE_AA)
        if vis_f[hp_i] >= 0.45 and np.isfinite(pts[hp_i]).all():
            cv2.circle(left, tuple(pts[hp_i].astype(int)), 5, (145, 162, 178), -1, cv2.LINE_AA)

        # Subtle vertical plumb reference line from shoulder for upper-body stability visibility
        if exercise in ("dumbbell_curl", "dumbbell_row", "lat_pulldown") and np.isfinite(pts[sh_i]).all() and np.isfinite(pts[hp_i]).all():
            plumb_top = (pts[sh_i, 0], pts[sh_i, 1])
            plumb_bot = (pts[sh_i, 0], max(pts[hp_i, 1], pts[jb, 1] + 24.0))
            draw_dashed_line(left, plumb_top, plumb_bot, (115, 130, 145), thickness=1, dash_len=8, gap_len=7)

        # Glowing interior angle arc at active vertex joint
        draw_angle_arc(left, pts[ja], pts[jb], pts[jc], ph_col, radius=44)

        # Highlighted active lift limb
        for u, v in [(ja, jb), (jb, jc)]:
            if np.isfinite(pts[u]).all() and np.isfinite(pts[v]).all():
                cv2.line(left, tuple(pts[u].astype(int)), tuple(pts[v].astype(int)), (18, 22, 26), 10, cv2.LINE_AA)
                cv2.line(left, tuple(pts[u].astype(int)), tuple(pts[v].astype(int)), ph_col, 5, cv2.LINE_AA)
        for j_i in [ja, jb, jc]:
            if np.isfinite(pts[j_i]).all():
                p_int = tuple(pts[j_i].astype(int))
                cv2.circle(left, p_int, 10, (20, 24, 30), -1, cv2.LINE_AA)
                cv2.circle(left, p_int, 7, ph_col, -1, cv2.LINE_AA)
                cv2.circle(left, p_int, 7, (255, 255, 255), 2, cv2.LINE_AA)

        # Live joint angle callout anchored smoothly on the outer side of the joint
        ang_now = float(signals["angles_deg"][f_idx]) if np.isfinite(signals["angles_deg"][f_idx]) else 180.0
        if np.isfinite(pts[jb]).all():
            jx, jy = float(pts[jb, 0]), float(pts[jb, 1])
            lbl_a = f"{ang_now:.0f} deg"
            (atw, _), _ = cv2.getTextSize(lbl_a, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
            box_w = atw + 22
            offset_x = 24.0 if pill_on_right else -(box_w + 24.0)
            offset_y = -14.0
            bx1 = int(np.clip(round(jx + offset_x), 14, max(14, vid_w - box_w - 14)))
            by1 = int(np.clip(round(jy + offset_y), 74, out_h - 44))
            draw_box(left, bx1, by1, bx1 + box_w, by1 + 28, BG_DARK, alpha=0.86, border=ph_col)
            cv2.putText(left, lbl_a, (bx1 + 10, by1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.56, TEXT_HI, 2, cv2.LINE_AA)

        # Smooth glowing bar / wrist path trail (last 1.2s)
        vpt_raw = signals["vel_xy_px"][f_idx]
        if np.isfinite(vpt_raw).all():
            vpt = np.array([(vpt_raw[0] - float(crop_x0)) * scale_x, vpt_raw[1] * scale_y], dtype=np.float64)
            vel_trail.append((f_idx, vpt, ph_col))
        vel_trail = [item for item in vel_trail if f_idx - item[0] <= int(1.2 * fps)]
        if len(vel_trail) >= 2:
            for k in range(1, len(vel_trail)):
                p1 = tuple(vel_trail[k - 1][1].astype(int))
                p2 = tuple(vel_trail[k][1].astype(int))
                if np.hypot(p2[0] - p1[0], p2[1] - p1[1]) < 160:
                    thk = max(1, int(round(4.5 * k / len(vel_trail))))
                    cv2.line(left, p1, p2, vel_trail[k][2], thk, cv2.LINE_AA)

        # Top-left live phase & speed pill
        vy_now = float(signals["vy_ms"][f_idx]) if np.isfinite(signals["vy_ms"][f_idx]) else 0.0
        pill_txt = f"{ph} | {abs(vy_now):.2f} m/s"
        (ptw, _), _ = cv2.getTextSize(pill_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
        pill_x2 = min(vid_w - 18, 56 + ptw + 20)
        draw_box(left, 18, 18, pill_x2, 62, BG_DARK, alpha=0.85, border=ph_col)
        cv2.circle(left, (38, 40), 7, ph_col, -1, cv2.LINE_AA)
        cv2.putText(left, pill_txt, (56, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.58, TEXT_HI, 2, cv2.LINE_AA)

        # 2. RIGHT PANEL: DARK TELEMETRY HUD
        hud = np.full((out_h, hud_w, 3), BG_DARK, dtype=np.uint8)
        cv2.line(hud, (0, 0), (0, out_h), BORDER_DARK, 2)
        hx = 26
        hw = hud_w - 52
        y = 40

        completed_reps = [r for r in reps if r.end_frame <= f_idx]
        cur_rep = latest_rep_at(f_idx)
        cv2.putText(hud, "BIOMECHANICS ENGINE", (hx, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, TEXT_LO, 1, cv2.LINE_AA)
        y += 32
        title_txt = spec.display_name.upper()
        rep_tag = f"REP {len(completed_reps)}/{len(reps)}"
        (rtw, _), _ = cv2.getTextSize(rep_tag, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 2)
        title_scale = 0.72
        while title_scale > 0.48 and cv2.getTextSize(title_txt, cv2.FONT_HERSHEY_SIMPLEX, title_scale, 2)[0][0] > (hw - rtw - 16):
            title_scale -= 0.04
        cv2.putText(hud, title_txt, (hx, y), cv2.FONT_HERSHEY_SIMPLEX, title_scale, TEXT_HI, 2, cv2.LINE_AA)
        cv2.putText(hud, rep_tag, (hx + hw - rtw, y), cv2.FONT_HERSHEY_SIMPLEX, 0.62, PHASE_BGR["CONCENTRIC"], 2, cv2.LINE_AA)
        y += 18
        cv2.line(hud, (hx, y), (hx + hw, y), BORDER_DARK, 1)
        y += 22

        # Score Ring + 4 Sub-score Bars Card
        card_h = 186
        cv2.rectangle(hud, (hx, y), (hx + hw, y + card_h), CARD_DARK, -1)
        cv2.rectangle(hud, (hx, y), (hx + hw, y + card_h), BORDER_DARK, 1)
        ring_cx = hx + 92
        ring_cy = y + card_h // 2
        draw_score_ring(hud, (ring_cx, ring_cy), 62, cur_rep.total_score if cur_rep else 0)

        bx_start = hx + 184
        bw_bar = hw - 204
        sub_items = [
            ("ROM DEPTH",     cur_rep.rom_score / 35.0 if cur_rep else 0.0,       (128, 222, 74)),
            ("ECCENTRIC",     cur_rep.tempo_score / 25.0 if cur_rep else 0.0,     (248, 189, 56)),
            ("STABILITY",     cur_rep.stability_score / 25.0 if cur_rep else 0.0, (55, 210, 250)),
            ("PEAK SQUEEZE",  cur_rep.squeeze_score / 15.0 if cur_rep else 0.0,   (216, 148, 250)),
        ]
        by_cur = y + 26
        for lbl_s, frac_s, col_s in sub_items:
            cv2.putText(hud, lbl_s, (bx_start, by_cur), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_LO, 1, cv2.LINE_AA)
            pct_txt = f"{int(round(frac_s * 100))}%" if cur_rep else "--"
            (pw, _), _ = cv2.getTextSize(pct_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            cv2.putText(hud, pct_txt, (bx_start + bw_bar - pw, by_cur), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_HI, 1, cv2.LINE_AA)
            by_cur += 8
            cv2.rectangle(hud, (bx_start, by_cur), (bx_start + bw_bar, by_cur + 8), BG_DARK, -1)
            fill_w = int(round(bw_bar * np.clip(frac_s, 0.0, 1.0)))
            if fill_w > 0:
                cv2.rectangle(hud, (bx_start, by_cur), (bx_start + fill_w, by_cur + 8), col_s, -1)
            by_cur += 32

        y += card_h + 22

        # 2x2 VBT Telemetry Cards
        gap = 14
        cw = (hw - gap) // 2
        ch = 92
        mcv_txt = f"{cur_rep.mean_concentric_vel_ms:.2f} m/s" if cur_rep else f"{abs(vy_now):.2f} m/s"
        mcv_sub = f"Peak {cur_rep.peak_concentric_vel_ms:.2f} m/s" if cur_rep else f"Live {spec.velocity_landmark} speed"
        if cur_rep and cur_rep.velocity_loss_pct >= 0.5:
            vloss_txt = f"-{cur_rep.velocity_loss_pct:.0f}%"
        else:
            vloss_txt = "0%"
        tempo_txt = f"{cur_rep.concentric_sec:.1f} / {cur_rep.squeeze_sec:.1f} / {cur_rep.eccentric_sec:.1f}s" if cur_rep else "--"
        drift_txt = f"{cur_rep.stability_drift_cm:.1f} cm" if cur_rep else "--"
        drift_col = (95, 105, 248) if (cur_rep and cur_rep.stability_drift_cm > spec.max_stability_drift_cm) else PHASE_BGR["SQUEEZE"]
        ecc_verb = p_ecc.lower()
        tempo_hdr = f"TEMPO ({p_conc[0]}/{p_hold[0]}/{p_ecc[0]})"
        cards = [
            ("CONCENTRIC SPEED", mcv_txt, mcv_sub, PHASE_BGR["CONCENTRIC"]),
            ("VELOCITY LOSS",    vloss_txt, "Fatigue vs fastest rep", (95, 105, 248) if (cur_rep and cur_rep.velocity_loss_pct >= 20) else PHASE_BGR["SQUEEZE"]),
            (tempo_hdr,          tempo_txt, f"Target {ecc_verb} >= {spec.min_eccentric_sec:.1f}s", PHASE_BGR["ECCENTRIC"]),
            ("JOINT DRIFT",      drift_txt, f"Limit <= {spec.max_stability_drift_cm:.1f} cm", drift_col),
        ]
        for ci, (t_c, v_c, s_c, a_c) in enumerate(cards):
            rr, cc = divmod(ci, 2)
            cx1 = hx + cc * (cw + gap)
            cy1 = y + rr * (ch + gap)
            cv2.rectangle(hud, (cx1, cy1), (cx1 + cw, cy1 + ch), CARD_DARK, -1)
            cv2.rectangle(hud, (cx1, cy1), (cx1 + cw, cy1 + ch), BORDER_DARK, 1)
            cv2.rectangle(hud, (cx1, cy1), (cx1 + 4, cy1 + ch), a_c, -1)
            cv2.putText(hud, t_c, (cx1 + 14, cy1 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.42, TEXT_LO, 1, cv2.LINE_AA)
            cv2.putText(hud, v_c, (cx1 + 14, cy1 + 56), cv2.FONT_HERSHEY_SIMPLEX, 0.70, TEXT_HI, 2, cv2.LINE_AA)
            cv2.putText(hud, s_c, (cx1 + 14, cy1 + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.40, a_c, 1, cv2.LINE_AA)

        y += 2 * ch + gap + 28

        # Live Scrolling 3-Phase Rep Waveform Graph (last 5 seconds) with gridlines & dynamic legend
        cv2.putText(hud, "ANGLE WAVEFORM (5s)", (hx, y), cv2.FONT_HERSHEY_SIMPLEX, 0.44, TEXT_LO, 1, cv2.LINE_AA)
        legend_items = [
            (p_conc, PHASE_BGR["CONCENTRIC"]),
            (p_hold, PHASE_BGR["SQUEEZE"]),
            (p_ecc, PHASE_BGR["ECCENTRIC"]),
        ]
        leg_widths = [
            14 + cv2.getTextSize(lbl_l, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)[0][0]
            for lbl_l, _ in legend_items
        ]
        leg_gap = 14
        leg_total_w = sum(leg_widths) + leg_gap * (len(legend_items) - 1)
        leg_x = hx + hw - leg_total_w
        for (leg_lbl, leg_col), item_w in zip(legend_items, leg_widths):
            cv2.circle(hud, (leg_x + 4, y - 4), 4, leg_col, -1, cv2.LINE_AA)
            cv2.putText(hud, leg_lbl, (leg_x + 12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, TEXT_LO, 1, cv2.LINE_AA)
            leg_x += item_w + leg_gap
        y += 12
        gh = 164
        cv2.rectangle(hud, (hx, y), (hx + hw, y + gh), CARD_DARK, -1)
        cv2.rectangle(hud, (hx, y), (hx + hw, y + gh), BORDER_DARK, 1)

        plot_x0 = hx + 38
        plot_w = hw - 50
        for ref_deg in (160, 100, 45):
            norm_ref = float(np.clip((ref_deg - 30.0) / 150.0, 0.0, 1.0))
            ry = y + gh - 14 - int(round((gh - 28) * norm_ref))
            draw_dashed_line(hud, (plot_x0, ry), (hx + hw - 10, ry), GRID_DARK, thickness=1, dash_len=5, gap_len=5)
            cv2.putText(hud, f"{ref_deg}", (hx + 6, ry + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.34, TEXT_LO, 1, cv2.LINE_AA)

        w_lo = max(0, f_idx - wave_win_frames + 1)
        ang_slice = signals["angles_deg"][w_lo:f_idx + 1]
        ph_slice = phases[w_lo:f_idx + 1]
        if len(ang_slice) >= 2:
            pts_wave = []
            for wi in range(len(ang_slice)):
                if not np.isfinite(ang_slice[wi]):
                    continue
                gx = plot_x0 + int(round(plot_w * (wi / max(wave_win_frames - 1, 1))))
                norm_a = float(np.clip((ang_slice[wi] - 30.0) / 150.0, 0.0, 1.0))
                gy = y + gh - 14 - int(round((gh - 28) * norm_a))
                pts_wave.append((gx, gy, PHASE_BGR[ph_slice[wi]]))
            if len(pts_wave) >= 2:
                for wi in range(1, len(pts_wave)):
                    cv2.line(hud, pts_wave[wi - 1][:2], pts_wave[wi][:2], pts_wave[wi][2], 3, cv2.LINE_AA)
                cv2.circle(hud, pts_wave[-1][:2], 6, TEXT_HI, -1, cv2.LINE_AA)
        y += gh + 24

        # Live Rep Scorecard & Coaching Cues Feed
        cv2.putText(hud, "REP GRADING & COACHING CUES", (hx, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, TEXT_LO, 1, cv2.LINE_AA)
        y += 12
        cv2.line(hud, (hx, y), (hx + hw, y), BORDER_DARK, 1)
        y += 28
        if not completed_reps:
            cv2.putText(hud, "Tracking first rep...", (hx, y), cv2.FONT_HERSHEY_SIMPLEX, 0.50, TEXT_LO, 1, cv2.LINE_AA)
        else:
            for r_item in completed_reps[-4:]:
                if y > out_h - 56:
                    break
                sc_col = (128, 222, 74) if r_item.total_score >= 88 else ((55, 210, 250) if r_item.total_score >= 72 else (95, 105, 248))
                row1 = f"Rep #{r_item.rep_index}  {r_item.total_score}/100  |  {r_item.mean_concentric_vel_ms:.2f} m/s  ({r_item.eccentric_sec:.1f}s {ecc_verb})"
                cv2.circle(hud, (hx + 6, y - 5), 5, sc_col, -1, cv2.LINE_AA)
                cv2.putText(hud, row1, (hx + 18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, TEXT_HI, 1, cv2.LINE_AA)
                y += 20
                cv2.putText(hud, r_item.cue[:54], (hx + 18, y), cv2.FONT_HERSHEY_SIMPLEX, 0.41, sc_col, 1, cv2.LINE_AA)
                y += 28

        # Footer calibration line
        cv2.putText(
            hud,
            f"Calib: {height_cm:.0f}cm ({calib.method}) | {calib.side.upper()} side",
            (hx, out_h - 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            TEXT_LO,
            1,
            cv2.LINE_AA,
        )

        writer.write(np.hstack([left, hud]))

    cap.release()
    writer.release()

    subprocess.check_call(
        [
            "ffmpeg", "-y", "-i", str(raw_out.resolve()),
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
            str(final_mp4.resolve()),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    qa_sheets = export_qa_contact_sheets(
        final_mp4,
        output_dir_resolved,
        sheet_prefix=safe_sheet_prefix,
        interval_sec=qa_interval,
    )

    summary = {
        "input_clip": str(clip_path),
        "output_mp4": str(final_mp4),
        "output_resolution": [out_w, out_h],
        "crop_x": [crop_x0, crop_x1],
        "fps": fps,
        "frames": len(smooth_xy),
        "frames_detected": n_detected,
        "side": calib.side,
        "calibration_method": calib.method,
        "cm_per_px": calib.cm_per_px,
        "span_px": calib.span_px,
        "angle_min_deg": float(np.nanmin(signals["angles_deg"])),
        "angle_max_deg": float(np.nanmax(signals["angles_deg"])),
        "qa_sheets": [str(p) for p in qa_sheets],
        "reps": [
            {
                "rep_index": r.rep_index,
                "start_frame": r.start_frame,
                "peak_frame": r.peak_frame,
                "end_frame": r.end_frame,
                "start_sec": round(r.start_frame / fps, 2),
                "peak_sec": round(r.peak_frame / fps, 2),
                "end_sec": round(r.end_frame / fps, 2),
                "start_angle_deg": round(r.start_angle_deg, 1),
                "peak_angle_deg": round(r.peak_angle_deg, 1),
                "rom_deg": round(r.rom_deg, 1),
                "concentric_sec": round(r.concentric_sec, 2),
                "squeeze_sec": round(r.squeeze_sec, 2),
                "eccentric_sec": round(r.eccentric_sec, 2),
                "mcv_ms": round(r.mean_concentric_vel_ms, 3),
                "pcv_ms": round(r.peak_concentric_vel_ms, 3),
                "velocity_loss_pct": round(r.velocity_loss_pct, 1),
                "stability_drift_cm": round(r.stability_drift_cm, 1),
                "rom_score": round(r.rom_score, 1),
                "tempo_score": round(r.tempo_score, 1),
                "stability_score": round(r.stability_score, 1),
                "squeeze_score": round(r.squeeze_score, 1),
                "total_score": r.total_score,
                "cue": r.cue,
            }
            for r in reps
        ],
    }
    metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nRendered {out_w}x{out_h} H.264 MP4 ({final_mp4.stat().st_size / 1e6:.2f} MB): {final_mp4}")
    print(f"QA sheets ({len(qa_sheets)}): {[p.name for p in qa_sheets]}")
    return summary


def main():
    parser = argparse.ArgumentParser(description="Run Workout Rep & Velocity Form Grader locally.")
    parser.add_argument("--input", required=True, type=Path, help="Input normalized MP4 clip")
    parser.add_argument("--model", required=True, type=Path, help="Path to pose_landmarker_heavy.task")
    parser.add_argument("--output-dir", required=True, type=Path, help="Directory for output video & QA sheets")
    parser.add_argument("--output-name", default="demo_v1.mp4", help="Output MP4 filename")
    parser.add_argument("--exercise", default="dumbbell_curl", choices=list(EXERCISE_SPECS))
    parser.add_argument("--height-cm", type=float, default=178.0)
    parser.add_argument("--side", default=None, choices=["left", "right"])
    parser.add_argument("--sheet-prefix", default="qa_sheet_v1")
    parser.add_argument("--qa-interval", type=float, default=0.5)
    parser.add_argument(
        "--model-sha256",
        default=MEDIAPIPE_POSE_HEAVY_SHA256,
        help="Expected SHA-256 hex digest for the MediaPipe .task model",
    )
    parser.add_argument(
        "--skip-model-checksum",
        action="store_true",
        help="Skip SHA-256 verification for custom local .task models",
    )
    args = parser.parse_args()

    try:
        run_pipeline(
            clip_path=args.input,
            model_path=args.model,
            output_dir=args.output_dir,
            output_name=args.output_name,
            exercise=args.exercise,
            height_cm=args.height_cm,
            side_override=args.side,
            sheet_prefix=args.sheet_prefix,
            qa_interval=args.qa_interval,
            expected_model_sha256=None if args.skip_model_checksum else args.model_sha256,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
