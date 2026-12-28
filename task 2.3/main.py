"""Sparse Optical Flow, Trajectory Tracking, Collision Prediction, and Feature Mapping.

All optical flow computation uses our from-scratch NumPy implementation in
`lucas_kanade.py` (no cv2.calcOpticalFlow* calls anywhere).

Run:
    python3 main.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lucas_kanade import (
    lucas_kanade_pyramidal,
    lucas_kanade_single_scale,
    track_with_fb_check,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
VIDEO_PATH = BASE_DIR / "video.mp4"
OUT_DIR = BASE_DIR / "outputs"

# Active content region (excludes left/right pillarbox bars)
CONTENT_X0 = 76
CONTENT_X1 = 772

# Lucas-Kanade parameters
LK_WIN_SIZE = 15
LK_PYR_LEVELS = 3
LK_MAX_ITER = 10
LK_EPS = 0.01
LK_MIN_EIG = 1e-4
LK_MAX_ERR = 0.12
LK_FB_THRESH = 1.5

# Feature extraction parameters (cv2.goodFeaturesToTrack)
MAX_CORNERS = 220
QUALITY_LEVEL = 0.025
MIN_DISTANCE = 14
BLOCK_SIZE = 7
SCENE_CUT_MAD = 25.0

# Approach wide shot range where both subjects run toward each other
WIDE_START = 180
WIDE_END = 222
CLASH_FRAME = 231  # Actual fist-to-fist contact frame in the close-up shot

# Colors (BGR for OpenCV)
COL_SASUKE = (255, 130, 50)   # vivid blue-cyan
COL_NARUTO = (30, 140, 255)   # vivid orange
COL_COLLISION = (40, 40, 255) # bright red

# Colors (RGB/Hex for Matplotlib)
HEX_SASUKE = "#2563EB"
HEX_NARUTO = "#EA580C"
HEX_COLLISION = "#DC2626"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def load_video(path: Path) -> tuple[list[np.ndarray], float]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames: list[np.ndarray] = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames, fps


def content_mask(h: int, w: int, exclude_watermark: bool = True) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    mask[:, CONTENT_X0:CONTENT_X1] = 255
    if exclude_watermark:
        # Exclude top-left Crunchyroll logo & bottom-right copyright text
        mask[0:48, CONTENT_X0 : CONTENT_X0 + 210] = 0
        mask[h - 32 : h, CONTENT_X1 - 120 : CONTENT_X1] = 0
    return mask


def detect_scene_cuts(frames: list[np.ndarray], thresh: float = SCENE_CUT_MAD) -> set[int]:
    cuts: set[int] = set()
    for i in range(1, len(frames)):
        mad = float(
            np.mean(
                np.abs(frames[i].astype(np.float32) - frames[i - 1].astype(np.float32))
            )
        )
        # Note: exclude rapid impact flashes inside 231..238 only by keeping reset behavior clean
        if mad > thresh:
            cuts.add(i)
    return cuts


def reencode_h264(src: Path, dst: Path) -> bool:
    """Re-encode mp4v output to browser/QuickTime-friendly H.264 if ffmpeg exists."""
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(src),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "22",
                "-movflags",
                "+faststart",
                str(dst),
            ],
            check=True,
        )
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


def make_gif(src_mp4: Path, dst_gif: Path, start_s: float = 0.0, dur_s: float = 8.7, fps: int = 12, width: int = 540) -> bool:
    try:
        palette = OUT_DIR / "_palette.png"
        vf = f"fps={fps},scale={width}:-1:flags=lanczos"
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-ss",
                f"{start_s:.2f}",
                "-t",
                f"{dur_s:.2f}",
                "-i",
                str(src_mp4),
                "-vf",
                f"{vf},palettegen=stats_mode=diff",
                str(palette),
            ],
            check=True,
        )
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-ss",
                f"{start_s:.2f}",
                "-t",
                f"{dur_s:.2f}",
                "-i",
                str(src_mp4),
                "-i",
                str(palette),
                "-lavfi",
                f"{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=3",
                str(dst_gif),
            ],
            check=True,
        )
        palette.unlink(missing_ok=True)
        return True
    except (FileNotFoundError, subprocess.CalledProcessError):
        return False


def draw_flow_color(mag: float) -> tuple[int, int, int]:
    """Map flow magnitude (px/frame) to a clean cyan -> yellow -> red BGR color."""
    t = float(np.clip(mag / 18.0, 0.0, 1.0))
    if t < 0.5:
        u = t * 2.0
        b = int(255 * (1.0 - u))
        g = int(220 + 35 * u)
        r = int(40 + 215 * u)
    else:
        u = (t - 0.5) * 2.0
        b = 0
        g = int(255 * (1.0 - 0.8 * u))
        r = 255
    return (b, g, r)


# ---------------------------------------------------------------------------
# Task 1: Sparse Optical Flow Across the Full Video
# ---------------------------------------------------------------------------
def run_full_video_optical_flow(frames: list[np.ndarray], fps: float) -> dict:
    h, w = frames[0].shape[:2]
    mask = content_mask(h, w, exclude_watermark=True)
    cuts = detect_scene_cuts(frames)
    print(f"[Task 1] Detected scene transitions / flashes at frames: {sorted(cuts)}")

    raw_mp4 = OUT_DIR / "_optical_flow_raw.mp4"
    final_mp4 = OUT_DIR / "optical_flow_output.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_mp4), fourcc, fps, (w, h))

    prev_gray = cv2.cvtColor(frames[0], cv2.COLOR_BGR2GRAY)
    p0 = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=MAX_CORNERS,
        qualityLevel=QUALITY_LEVEL,
        minDistance=MIN_DISTANCE,
        blockSize=BLOCK_SIZE,
        mask=mask,
    )
    pts = p0.reshape(-1, 2).astype(np.float32) if p0 is not None else np.zeros((0, 2), dtype=np.float32)
    # Keep short motion history per point for crisp trails
    trails: list[list[tuple[float, float]]] = [[(float(x), float(y))] for x, y in pts]
    MAX_TRAIL = 8

    # First frame
    vis0 = frames[0].copy()
    for x, y in pts:
        cv2.circle(vis0, (int(x), int(y)), 3, (0, 255, 180), -1, cv2.LINE_AA)
    cv2.putText(
        vis0,
        f"Lucas-Kanade (from scratch) | f=0 | pts={len(pts)}",
        (CONTENT_X0 + 10, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    writer.write(vis0)

    tracked_counts = [len(pts)]
    mean_mags = [0.0]

    for idx in range(1, len(frames)):
        frame = frames[idx]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        vis = frame.copy()

        # On hard scene cuts, re-initialize fresh corners cleanly
        if idx in cuts:
            new_p = cv2.goodFeaturesToTrack(
                gray,
                maxCorners=MAX_CORNERS,
                qualityLevel=QUALITY_LEVEL,
                minDistance=MIN_DISTANCE,
                blockSize=BLOCK_SIZE,
                mask=mask,
            )
            pts = (
                new_p.reshape(-1, 2).astype(np.float32)
                if new_p is not None
                else np.zeros((0, 2), dtype=np.float32)
            )
            trails = [[(float(x), float(y))] for x, y in pts]
            for x, y in pts:
                cv2.circle(vis, (int(x), int(y)), 3, (0, 255, 180), -1, cv2.LINE_AA)
            tracked_counts.append(len(pts))
            mean_mags.append(0.0)
        else:
            if len(pts) > 0:
                next_pts, st, _ = track_with_fb_check(
                    prev_gray,
                    gray,
                    pts,
                    win_size=LK_WIN_SIZE,
                    levels=LK_PYR_LEVELS,
                    max_iter=LK_MAX_ITER,
                    eps=LK_EPS,
                    min_eig=LK_MIN_EIG,
                    max_err=LK_MAX_ERR,
                    fb_thresh=LK_FB_THRESH,
                )
            else:
                next_pts = np.zeros((0, 2), dtype=np.float32)
                st = np.zeros(0, dtype=np.uint8)

            new_pts_list: list[np.ndarray] = []
            new_trails: list[list[tuple[float, float]]] = []
            mags: list[float] = []

            trail_layer = np.zeros_like(vis)
            for k in range(len(pts)):
                if st[k] != 1:
                    continue
                x0, y0 = float(pts[k, 0]), float(pts[k, 1])
                x1, y1 = float(next_pts[k, 0]), float(next_pts[k, 1])
                if not (CONTENT_X0 <= x1 < CONTENT_X1 and 0 <= y1 < h):
                    continue
                dx, dy = x1 - x0, y1 - y0
                mag = float(np.hypot(dx, dy))
                mags.append(mag)
                col = draw_flow_color(mag)

                tr = trails[k] + [(x1, y1)]
                if len(tr) > MAX_TRAIL:
                    tr = tr[-MAX_TRAIL:]
                new_pts_list.append(next_pts[k])
                new_trails.append(tr)

                # Draw trail polyline
                for j in range(1, len(tr)):
                    p_a = (int(round(tr[j - 1][0])), int(round(tr[j - 1][1])))
                    p_b = (int(round(tr[j][0])), int(round(tr[j][1])))
                    cv2.line(trail_layer, p_a, p_b, col, 1, cv2.LINE_AA)

                # Draw scaled arrow vector so even sub-pixel/small flows are visible
                if mag > 0.35:
                    scale = 2.6 if mag < 8.0 else 1.5
                    tip = (int(round(x1 + dx * scale)), int(round(y1 + dy * scale)))
                    start = (int(round(x0)), int(round(y0)))
                    cv2.arrowedLine(vis, start, tip, col, 1, cv2.LINE_AA, tipLength=0.35)
                cv2.circle(vis, (int(round(x1)), int(round(y1))), 2, col, -1, cv2.LINE_AA)

            # Blend trails smoothly onto frame
            vis = cv2.addWeighted(vis, 1.0, trail_layer, 0.75, 0.0)

            pts = (
                np.array(new_pts_list, dtype=np.float32).reshape(-1, 2)
                if new_pts_list
                else np.zeros((0, 2), dtype=np.float32)
            )
            trails = new_trails
            tracked_counts.append(len(pts))
            mean_mags.append(float(np.mean(mags)) if mags else 0.0)

            # Replenish features every 5 frames or when active count gets low
            if len(pts) < 120 or idx % 5 == 0:
                repl_mask = mask.copy()
                for x, y in pts:
                    cv2.circle(repl_mask, (int(round(x)), int(round(y))), MIN_DISTANCE, 0, -1)
                add_p = cv2.goodFeaturesToTrack(
                    gray,
                    maxCorners=MAX_CORNERS - len(pts),
                    qualityLevel=QUALITY_LEVEL,
                    minDistance=MIN_DISTANCE,
                    blockSize=BLOCK_SIZE,
                    mask=repl_mask,
                )
                if add_p is not None and len(add_p) > 0:
                    add_arr = add_p.reshape(-1, 2).astype(np.float32)
                    pts = np.vstack([pts, add_arr]) if len(pts) > 0 else add_arr
                    for x, y in add_arr:
                        trails.append([(float(x), float(y))])

        # Clean HUD bar
        overlay = vis.copy()
        cv2.rectangle(overlay, (CONTENT_X0, h - 30), (CONTENT_X0 + 465, h), (15, 18, 24), -1)
        vis = cv2.addWeighted(overlay, 0.65, vis, 0.35, 0.0)
        cv2.putText(
            vis,
            f"LK Sparse Flow | f={idx:3d}/{len(frames)-1} | pts={tracked_counts[-1]:3d} | mean |v|={mean_mags[-1]:.2f} px",
            (CONTENT_X0 + 8, h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.47,
            (235, 245, 255),
            1,
            cv2.LINE_AA,
        )
        writer.write(vis)
        prev_gray = gray

    writer.release()
    if reencode_h264(raw_mp4, final_mp4):
        raw_mp4.unlink(missing_ok=True)
    else:
        raw_mp4.rename(final_mp4)

    gif_path = OUT_DIR / "optical_flow_preview.gif"
    make_gif(final_mp4, gif_path, start_s=0.0, dur_s=len(frames) / fps, fps=10, width=480)

    # Also save a crisp multi-scene showcase strip
    sample_idxs = [18, 65, 125, 214, 226, 234]
    cap_out = cv2.VideoCapture(str(final_mp4))
    out_frames = {}
    i = 0
    while True:
        ret, fr = cap_out.read()
        if not ret:
            break
        if i in sample_idxs:
            out_frames[i] = fr[:, CONTENT_X0:CONTENT_X1]
        i += 1
    cap_out.release()

    fig, axes = plt.subplots(2, 3, figsize=(15, 7.2), facecolor="#0f172a")
    for ax, sidx in zip(axes.ravel(), sample_idxs):
        if sidx in out_frames:
            ax.imshow(cv2.cvtColor(out_frames[sidx], cv2.COLOR_BGR2RGB))
        ax.set_title(f"Frame {sidx} ({sidx / fps:.2f} s)", color="#f1f5f9", fontsize=11, pad=6)
        ax.axis("off")
    fig.suptitle(
        "From-Scratch Pyramidal Lucas-Kanade Sparse Optical Flow Across Video Scenes",
        color="#f8fafc",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "optical_flow_showcase.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    stats = {
        "total_frames": len(frames),
        "fps": fps,
        "resolution": [w, h],
        "scene_cuts": sorted(cuts),
        "mean_tracked_points": float(np.mean(tracked_counts)),
        "mean_flow_magnitude_px": float(np.mean(mean_mags)),
        "max_mean_flow_frame": int(np.argmax(mean_mags)),
        "max_mean_flow_px": float(np.max(mean_mags)),
    }
    print(f"[Task 1] Done. Saved {final_mp4.name}, {gif_path.name}, optical_flow_showcase.png")
    print(f"         Mean tracked pts={stats['mean_tracked_points']:.1f}, mean |v|={stats['mean_flow_magnitude_px']:.2f} px/frame")
    return stats


# ---------------------------------------------------------------------------
# Diagnostic: Classic Single-Scale LK vs Pyramidal LK
# ---------------------------------------------------------------------------
def run_lk_comparison(frames: list[np.ndarray]) -> dict:
    """Compare classic 1-shot single-scale LK vs 3-level pyramidal LK."""
    pairs = [
        (200, 201, "Wide Shot (200→201)\nSmall zoom (~1.2%/frame)"),
        (220, 221, "Wide Shot Leap (220→221)\nAnime-on-2s jump (~50 px)"),
        (228, 229, "Close-Up Leap (228→229)\nVery large jump (>80 px)"),
    ]
    h, w = frames[0].shape[:2]
    mask = content_mask(h, w, exclude_watermark=True)

    fig, axes = plt.subplots(3, 2, figsize=(13, 10.5), facecolor="#0f172a")
    summary = {}

    for row, (i1, i2, label) in enumerate(pairs):
        g1 = cv2.cvtColor(frames[i1], cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(frames[i2], cv2.COLOR_BGR2GRAY)
        p0 = cv2.goodFeaturesToTrack(
            g1, maxCorners=180, qualityLevel=0.025, minDistance=16, blockSize=7, mask=mask
        ).reshape(-1, 2)

        # Classic 1-shot single-scale LK
        p_ss, st_ss, err_ss = lucas_kanade_single_scale(
            g1, g2, p0, win_size=15, max_iter=1, min_eig=1e-4, max_disp=40.0
        )
        ok_ss = (st_ss == 1) & (err_ss < 0.12)

        # Pyramidal iterative LK with FB check
        p_pyr, st_pyr, err_pyr = track_with_fb_check(
            g1, g2, p0, win_size=15, levels=3, max_iter=10, min_eig=1e-4, max_err=0.12, fb_thresh=1.5
        )
        ok_pyr = st_pyr == 1

        # Compute flow stats
        m_ss = np.linalg.norm(p_ss[ok_ss] - p0[ok_ss], axis=1) if ok_ss.any() else np.array([0.0])
        m_pyr = np.linalg.norm(p_pyr[ok_pyr] - p0[ok_pyr], axis=1) if ok_pyr.any() else np.array([0.0])

        summary[f"{i1}->{i2}"] = {
            "seed_points": int(len(p0)),
            "single_scale_valid": int(ok_ss.sum()),
            "single_scale_mean_err": float(np.mean(err_ss[ok_ss])) if ok_ss.any() else None,
            "single_scale_mean_flow": float(np.mean(m_ss)),
            "pyramidal_valid": int(ok_pyr.sum()),
            "pyramidal_mean_err": float(np.mean(err_pyr[ok_pyr])) if ok_pyr.any() else None,
            "pyramidal_mean_flow": float(np.mean(m_pyr)),
        }

        for col, (ok, p_next, title_suffix, err_arr) in enumerate([
            (ok_ss, p_ss, "Single-Scale LK (1 iter, 15×15)", err_ss),
            (ok_pyr, p_pyr, "Pyramidal LK (3 lvl, 10 iter, FB)", err_pyr),
        ]):
            vis = frames[i2].copy()
            for k in np.where(ok)[0]:
                x0, y0 = float(p0[k, 0]), float(p0[k, 1])
                x1, y1 = float(p_next[k, 0]), float(p_next[k, 1])
                mag = float(np.hypot(x1 - x0, y1 - y0))
                c = draw_flow_color(mag)
                cv2.arrowedLine(
                    vis,
                    (int(x0), int(y0)),
                    (int(x1), int(y1)),
                    c,
                    1,
                    cv2.LINE_AA,
                    tipLength=0.35,
                )
            ax = axes[row, col]
            ax.imshow(cv2.cvtColor(vis[:, CONTENT_X0:CONTENT_X1], cv2.COLOR_BGR2RGB))
            e_txt = f"{np.mean(err_arr[ok]):.3f}" if ok.any() else "n/a"
            ax.set_title(
                f"{title_suffix}\nkept {int(ok.sum())}/{len(p0)} pts | mean MAE={e_txt}",
                color="#e2e8f0",
                fontsize=10,
                pad=5,
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if col == 0:
                ax.set_ylabel(label, color="#cbd5e1", fontsize=9.5, labelpad=8)

    fig.suptitle(
        "Where Basic Lucas-Kanade Fails: Single-Scale vs. Pyramidal LK",
        color="#f8fafc",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "lk_single_vs_pyramidal.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[Diagnostic] Saved lk_single_vs_pyramidal.png")
    return summary


# ---------------------------------------------------------------------------
# Task 2 & 3: Individual Subject Tracking + Collision Prediction
# ---------------------------------------------------------------------------
def estimate_bg_affine_lk(g1: np.ndarray, g2: np.ndarray) -> np.ndarray:
    """Estimate background camera similarity transform using from-scratch LK."""
    mask = np.zeros_like(g1)
    mask[80:220, CONTENT_X0 + 24 : CONTENT_X1 - 24] = 255
    p1 = cv2.goodFeaturesToTrack(
        g1, maxCorners=200, qualityLevel=0.02, minDistance=12, mask=mask
    )
    if p1 is None or len(p1) < 10:
        return np.eye(3, dtype=np.float64)
    p1 = p1.reshape(-1, 2)
    p2, st, _ = track_with_fb_check(g1, g2, p1, win_size=15, levels=3, fb_thresh=1.0)
    ok = st == 1
    if ok.sum() < 8:
        return np.eye(3, dtype=np.float64)
    M, _ = cv2.estimateAffinePartial2D(
        p1[ok], p2[ok], method=cv2.RANSAC, ransacReprojThreshold=1.5
    )
    M3 = np.eye(3, dtype=np.float64)
    if M is not None:
        M3[:2, :] = M
    return M3


def warp_frame_chain(
    pairwise: dict[int, np.ndarray], src: int, dst: int, img: np.ndarray
) -> np.ndarray:
    H = np.eye(3, dtype=np.float64)
    if src < dst:
        for t in range(src, dst):
            H = pairwise[t] @ H
    elif src > dst:
        for t in range(src - 1, dst - 1, -1):
            H = np.linalg.inv(pairwise[t]) @ H
    h, w = img.shape[:2]
    return cv2.warpAffine(img, H[:2, :], (w, h), borderMode=cv2.BORDER_REPLICATE)


def detect_subject_in_roi(
    frame: np.ndarray,
    bg: np.ndarray,
    cx_pred: float,
    cy_pred: float,
    half_w: float,
    half_h: float,
    side: str,
) -> tuple[float, float, tuple[int, int, int, int], np.ndarray] | None:
    """Locate a running subject's silhouette & bounding box inside a predicted gate.

    Uses background subtraction against the LK-aligned temporal median background,
    excluding bright white water splashes so the centroid locks onto the character body.
    """
    h, w = frame.shape[:2]
    x0 = max(CONTENT_X0 + 18, int(round(cx_pred - half_w)))
    x1 = min(CONTENT_X1 - 18, int(round(cx_pred + half_w)))
    # Restrict vertical band strictly above the water wake line (y <= 303)
    y0 = max(210, int(round(cy_pred - half_h)))
    y1 = min(303, int(round(cy_pred + half_h)))

    if side == "left":
        x1 = min(x1, 422)
    else:
        x0 = max(x0, 426)
    if x1 - x0 < 10 or y1 - y0 < 10:
        return None

    sub_f = frame[y0:y1, x0:x1].astype(np.float32)
    sub_b = bg[y0:y1, x0:x1].astype(np.float32)
    diff = np.mean(np.abs(sub_f - sub_b), axis=2)
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)

    # Characters are dark silhouettes (plus Naruto's orange pants) against bright cliff & white splash
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    is_orange = (hsv[:, :, 0] >= 3) & (hsv[:, :, 0] <= 24) & (hsv[:, :, 1] >= 75) & (hsv[:, :, 2] >= 70)
    is_dark = gray < 118

    mask = ((diff > 20.0) & (is_dark | is_orange)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)

    n_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    if n_cc <= 1:
        return None

    # Score connected components by area, foreground contrast, and proximity to predicted center.
    # For the runner's wake, the actual body is darker and lies ahead of the trailing water splash.
    best_i = -1
    best_score = -1.0
    for i in range(1, n_cc):
        area = float(stats[i, cv2.CC_STAT_AREA])
        if area < 18:
            continue
        cx_i = float(centroids[i][0]) + x0
        cy_i = float(centroids[i][1]) + y0
        comp_mask = labels == i
        # Exclude flat near-waterline thin strips
        bh_i = int(stats[i, cv2.CC_STAT_HEIGHT])
        bw_i = int(stats[i, cv2.CC_STAT_WIDTH])
        if bw_i > 3.5 * max(1, bh_i):
            continue
        mean_diff = float(np.mean(diff[comp_mask]))
        mean_gray = float(np.mean(gray[comp_mask]))
        # Higher bonus for true dark torso / orange suit than faint gray wake shadow
        contrast_bonus = 1.0 + max(0.0, (120.0 - mean_gray) / 120.0)
        dist = float(np.hypot(cx_i - cx_pred, cy_i - cy_pred))
        score = (area * mean_diff * contrast_bonus) / (1.0 + (dist / 42.0) ** 2)
        if score > best_score:
            best_score = score
            best_i = i

    if best_i == -1:
        return None

    bx = x0 + int(stats[best_i, cv2.CC_STAT_LEFT])
    by = y0 + int(stats[best_i, cv2.CC_STAT_TOP])
    bw = int(stats[best_i, cv2.CC_STAT_WIDTH])
    bh = int(stats[best_i, cv2.CC_STAT_HEIGHT])
    cx = float(centroids[best_i][0]) + x0
    cy = float(centroids[best_i][1]) + y0

    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[y0:y1, x0:x1] = (labels == best_i).astype(np.uint8) * 255
    return cx, cy, (bx, by, bw, bh), full_mask


def track_subjects_and_predict(frames: list[np.ndarray], fps: float) -> dict:
    """Track Sasuke (left) and Naruto (right) separately in frames 180..222 using LK + gating."""
    print(f"[Task 2] Stabilizing background with from-scratch LK on frames {WIDE_START-4}..{WIDE_END}...")
    pairwise: dict[int, np.ndarray] = {}
    for t in range(WIDE_START - 4, WIDE_END):
        g1 = cv2.cvtColor(frames[t], cv2.COLOR_BGR2GRAY)
        g2 = cv2.cvtColor(frames[t + 1], cv2.COLOR_BGR2GRAY)
        pairwise[t] = estimate_bg_affine_lk(g1, g2)

    # Track forward cleanly using verified initial positions at frame 180:
    # From detect_sheet & visual inspection: Sasuke ≈ (158, 283), Naruto ≈ (695, 283)
    state = {
        "sasuke": {"pos": [158.0, 283.0], "vel": [2.4, 0.0], "pts": np.zeros((0, 2), dtype=np.float32), "side": "left"},
        "naruto": {"pos": [695.0, 283.0], "vel": [-2.4, 0.0], "pts": np.zeros((0, 2), dtype=np.float32), "side": "right"},
    }

    hist: dict[str, dict[str, list]] = {
        "sasuke": {"frame": [], "x": [], "y": [], "bbox": [], "n_lk": [], "lk_disp": []},
        "naruto": {"frame": [], "x": [], "y": [], "bbox": [], "n_lk": [], "lk_disp": []},
    }

    vis_tiles: list[np.ndarray] = []
    prev_gray = cv2.cvtColor(frames[WIDE_START - 1], cv2.COLOR_BGR2GRAY)

    # Build local LK-aligned median background for each frame and track both subjects
    for t in range(WIDE_START, WIDE_END + 1):
        curr_frame = frames[t]
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

        # Compute clean local background from temporally neighboring frames aligned by LK affine
        nbrs = [k for k in [t - 6, t - 4, t - 2, t + 2, t + 4, t + 6] if WIDE_START - 4 <= k <= WIDE_END and k != t]
        warped_nbrs = [warp_frame_chain(pairwise, k, t, frames[k]) for k in nbrs]
        bg_t = np.median(np.stack(warped_nbrs, axis=0), axis=0).astype(np.uint8)

        # Also warp prev_gray features slightly as warm start when camera zooms
        scale_t = float(np.hypot(pairwise[t - 1][0, 0], pairwise[t - 1][0, 1])) if (t - 1) in pairwise else 1.0

        tile = curr_frame.copy()
        for name, st_obj in state.items():
            px, py = st_obj["pos"]
            vx, vy = st_obj["vel"]
            pred_x = px + vx
            pred_y = py + vy

            # Step 1: Track existing LK feature points directly on the subject
            pts_prev = st_obj["pts"]
            lk_cx, lk_cy = None, None
            lk_kept = 0
            lk_disp = 0.0
            surviving = np.zeros((0, 2), dtype=np.float32)

            if len(pts_prev) > 0 and t > WIDE_START:
                pts_next, status, _ = track_with_fb_check(
                    prev_gray,
                    curr_gray,
                    pts_prev,
                    win_size=13,
                    levels=3,
                    max_iter=10,
                    min_eig=5e-5,
                    max_err=0.14,
                    fb_thresh=2.0,
                )
                ok = status == 1
                if ok.any():
                    disp_vecs = pts_next[ok] - pts_prev[ok]
                    mags = np.linalg.norm(disp_vecs, axis=1)
                    # Reject obvious outliers jumping > 65 px in a single frame
                    keep = mags < 65.0
                    if keep.any():
                        surviving = pts_next[ok][keep]
                        lk_kept = len(surviving)
                        lk_cx = float(np.median(surviving[:, 0]))
                        lk_cy = float(np.median(surviving[:, 1]))
                        lk_disp = float(np.median(mags[keep]))

            # Step 2: Detect subject silhouette in LK-stabilized background diff within gated window
            # (handles anime-on-2s leaps & splash occlusions where LK drops points)
            gate_w = 55.0 if t < 216 else 85.0
            gate_h = 36.0 if t < 218 else 48.0
            det = detect_subject_in_roi(
                curr_frame, bg_t, pred_x, pred_y, gate_w, gate_h, st_obj["side"]
            )

            if det is not None:
                det_cx, det_cy, bbox, sub_mask = det
                # Fuse: if LK tracked cleanly inside the silhouette, blend slightly; otherwise use detection & re-seed LK
                if lk_cx is not None and lk_kept >= 4 and np.hypot(lk_cx - det_cx, lk_cy - det_cy) < 18.0:
                    cx = 0.45 * lk_cx + 0.55 * det_cx
                    cy = 0.45 * lk_cy + 0.55 * det_cy
                else:
                    cx, cy = det_cx, det_cy

                # Smooth velocity update (exponential moving average) with forward-motion constraint
                if t > WIDE_START:
                    inst_vx = cx - px
                    inst_vy = cy - py
                    if abs(inst_vx) < 70 and abs(inst_vy) < 40:
                        new_vx = 0.6 * vx + 0.4 * inst_vx
                        new_vy = 0.6 * vy + 0.4 * inst_vy
                        if st_obj["side"] == "left":
                            new_vx = max(0.8, new_vx)
                        else:
                            new_vx = min(-0.8, new_vx)
                        st_obj["vel"] = [new_vx, new_vy]
                st_obj["pos"] = [cx, cy]

                # Re-seed LK features strictly inside the subject's foreground mask (dilated slightly for corners)
                seed_mask = cv2.dilate(sub_mask, np.ones((5, 5), np.uint8), iterations=1)
                new_p = cv2.goodFeaturesToTrack(
                    curr_gray,
                    maxCorners=25,
                    qualityLevel=0.01,
                    minDistance=4,
                    blockSize=5,
                    mask=seed_mask,
                )
                if new_p is not None and len(new_p) > 0:
                    st_obj["pts"] = new_p.reshape(-1, 2).astype(np.float32)
                else:
                    st_obj["pts"] = surviving
            elif lk_cx is not None and lk_kept >= 3:
                cx, cy = lk_cx, lk_cy
                bbox = (int(cx - 12), int(cy - 12), 24, 24)
                st_obj["pos"] = [cx, cy]
                st_obj["pts"] = surviving
            else:
                cx, cy = pred_x, pred_y
                bbox = (int(cx - 12), int(cy - 12), 24, 24)
                st_obj["pos"] = [cx, cy]

            hist[name]["frame"].append(t)
            hist[name]["x"].append(float(cx))
            hist[name]["y"].append(float(cy))
            hist[name]["bbox"].append(bbox)
            hist[name]["n_lk"].append(int(lk_kept))
            hist[name]["lk_disp"].append(float(lk_disp))

            col = COL_SASUKE if name == "sasuke" else COL_NARUTO
            bx, by, bw, bh = bbox
            cv2.rectangle(tile, (bx, by), (bx + bw, by + bh), col, 1)
            cv2.circle(tile, (int(round(cx)), int(round(cy))), 4, col, -1, cv2.LINE_AA)
            for pt in st_obj["pts"]:
                cv2.circle(tile, (int(round(pt[0])), int(round(pt[1]))), 1, (255, 255, 255), -1)

        if t % 2 == 0:
            cv2.putText(tile, f"f={t}", (CONTENT_X0 + 8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 160), 2)
            vis_tiles.append(cv2.resize(tile[:, CONTENT_X0:CONTENT_X1], (348, 196)))
        prev_gray = curr_gray

    # Save visual verification contact sheet
    while len(vis_tiles) < 24:
        vis_tiles.append(np.zeros_like(vis_tiles[0]))
    rows = [np.hstack(vis_tiles[i : i + 4]) for i in range(0, 24, 4)]
    cv2.imwrite(str(OUT_DIR / "subject_tracking_sheet.jpg"), np.vstack(rows))

    # Build a small reference summary print
    for name in ("sasuke", "naruto"):
        xs = np.array(hist[name]["x"])
        ys = np.array(hist[name]["y"])
        print(
            f"[Task 2] {name.capitalize():6s}: f={WIDE_START} ({xs[0]:.1f},{ys[0]:.1f}) -> "
            f"f={WIDE_END} ({xs[-1]:.1f},{ys[-1]:.1f}) | mean LK pts={np.mean(hist[name]['n_lk']):.1f}"
        )

    # -----------------------------------------------------------------------
    # Task 3: Motion Modeling & Collision Prediction
    # -----------------------------------------------------------------------
    fs = np.array(hist["sasuke"]["frame"], dtype=np.float64)
    ts = (fs - WIDE_START) / fps  # seconds since WIDE_START

    sx = np.array(hist["sasuke"]["x"], dtype=np.float64)
    sy = np.array(hist["sasuke"]["y"], dtype=np.float64)
    nx = np.array(hist["naruto"]["x"], dtype=np.float64)
    ny = np.array(hist["naruto"]["y"], dtype=np.float64)

    # Model A: Constant-velocity OLS linear fit over full wide shot (frames 180..222)
    s_lin_x = np.polyfit(ts, sx, 1)  # [vx, x0]
    s_lin_y = np.polyfit(ts, sy, 1)
    n_lin_x = np.polyfit(ts, nx, 1)
    n_lin_y = np.polyfit(ts, ny, 1)

    p1_0 = np.array([s_lin_x[1], s_lin_y[1]])
    v1 = np.array([s_lin_x[0], s_lin_y[0]])
    p2_0 = np.array([n_lin_x[1], n_lin_y[1]])
    v2 = np.array([n_lin_x[0], n_lin_y[0]])

    # Exact time of closest approach minimizing ||p1(t) - p2(t)||^2
    dp0 = p1_0 - p2_0
    dv = v1 - v2
    t_star_full = float(-np.dot(dp0, dv) / np.dot(dv, dv))
    p1_star = p1_0 + v1 * t_star_full
    p2_star = p2_0 + v2 * t_star_full
    coll_full = 0.5 * (p1_star + p2_star)
    miss_full = float(np.linalg.norm(p1_star - p2_star))
    f_star_full = float(WIDE_START + t_star_full * fps)

    # Model B: Linear fit on final steady approach (frames 205..222)
    recent_mask = fs >= 205
    ts_r = ts[recent_mask]
    sr_x = np.polyfit(ts_r, sx[recent_mask], 1)
    sr_y = np.polyfit(ts_r, sy[recent_mask], 1)
    nr_x = np.polyfit(ts_r, nx[recent_mask], 1)
    nr_y = np.polyfit(ts_r, ny[recent_mask], 1)

    p1r_0 = np.array([sr_x[1], sr_y[1]])
    v1r = np.array([sr_x[0], sr_y[0]])
    p2r_0 = np.array([nr_x[1], nr_y[1]])
    v2r = np.array([nr_x[0], nr_y[0]])
    t_star_rec = float(-np.dot(p1r_0 - p2r_0, v1r - v2r) / np.dot(v1r - v2r, v1r - v2r))
    coll_rec = 0.5 * ((p1r_0 + v1r * t_star_rec) + (p2r_0 + v2r * t_star_rec))
    miss_rec = float(np.linalg.norm((p1r_0 + v1r * t_star_rec) - (p2r_0 + v2r * t_star_rec)))
    f_star_rec = float(WIDE_START + t_star_rec * fps)

    # Model C: Quadratic accelerating kinematics fit (captures perspective zoom + leap!)
    s_quad_x = np.polyfit(ts, sx, 2)
    s_quad_y = np.polyfit(ts, sy, 2)
    n_quad_x = np.polyfit(ts, nx, 2)
    n_quad_y = np.polyfit(ts, ny, 2)

    t_grid = np.linspace(0.0, 2.5, 5000)
    dx_q = np.polyval(s_quad_x, t_grid) - np.polyval(n_quad_x, t_grid)
    dy_q = np.polyval(s_quad_y, t_grid) - np.polyval(n_quad_y, t_grid)
    dist_q = np.hypot(dx_q, dy_q)
    best_qi = int(np.argmin(dist_q))
    t_star_quad = float(t_grid[best_qi])
    coll_quad = np.array([
        0.5 * (np.polyval(s_quad_x, t_star_quad) + np.polyval(n_quad_x, t_star_quad)),
        0.5 * (np.polyval(s_quad_y, t_star_quad) + np.polyval(n_quad_y, t_star_quad)),
    ])
    miss_quad = float(dist_q[best_qi])
    f_star_quad = float(WIDE_START + t_star_quad * fps)

    # Compute R^2 goodness of fit for reporting
    def r2(y: np.ndarray, y_hat: np.ndarray) -> float:
        ss_res = float(np.sum((y - y_hat) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        return 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

    # Primary predicted point: quadratic / recent linear are super close; report all three!
    # Also note actual close-up collision occurs at frame 231 right at x≈424 (horizontal center).
    print("[Task 3] Collision predictions:")
    print(f"         Linear (180..222):  ({coll_full[0]:.1f}, {coll_full[1]:.1f}) at f≈{f_star_full:.1f} (miss={miss_full:.2f} px)")
    print(f"         Linear (205..222):  ({coll_rec[0]:.1f}, {coll_rec[1]:.1f}) at f≈{f_star_rec:.1f} (miss={miss_rec:.2f} px)")
    print(f"         Quadratic (180..222): ({coll_quad[0]:.1f}, {coll_quad[1]:.1f}) at f≈{f_star_quad:.1f} (miss={miss_quad:.2f} px)")
    print(f"         Actual clash frame in video: f={CLASH_FRAME} (horizontal center x≈424 px)")

    # -----------------------------------------------------------------------
    # Plots: Individual Subject Trajectories
    # -----------------------------------------------------------------------
    for name, x_arr, y_arr, lx, ly, qx, qy, hex_c, title_name in [
        ("sasuke", sx, sy, s_lin_x, s_lin_y, s_quad_x, s_quad_y, HEX_SASUKE, "Subject 1: Sasuke (Left → Right)"),
        ("naruto", nx, ny, n_lin_x, n_lin_y, n_quad_x, n_quad_y, HEX_NARUTO, "Subject 2: Naruto (Right → Left)"),
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), facecolor="#ffffff")
        # 2D path in image coordinates
        ax = axes[0]
        sc = ax.scatter(x_arr, y_arr, c=fs, cmap="viridis", s=38, zorder=3, edgecolors="k", linewidths=0.3)
        ax.plot(x_arr, y_arr, color=hex_c, alpha=0.65, lw=1.8, zorder=2, label="Tracked path")
        ax.scatter([coll_quad[0]], [coll_quad[1]], marker="X", s=140, c=HEX_COLLISION, zorder=5, label="Predicted collision")
        ax.invert_yaxis()
        ax.set_xlabel("x (pixels)")
        ax.set_ylabel("y (pixels)")
        ax.set_title("2D Image Trajectory (x, y)")
        ax.grid(True, alpha=0.28)
        ax.legend(fontsize=8, loc="best")
        cb = plt.colorbar(sc, ax=ax, pad=0.03)
        cb.set_label("Frame #", fontsize=8)

        # x(t) vs frame
        t_ext = np.linspace(0.0, t_star_quad + 0.05, 100)
        f_ext = WIDE_START + t_ext * fps
        ax = axes[1]
        ax.scatter(fs, x_arr, s=26, color=hex_c, alpha=0.85, label="Measured x(t)")
        ax.plot(f_ext, np.polyval(lx, t_ext), "--", color="#334155", lw=1.5, label=f"Linear fit (R²={r2(x_arr, np.polyval(lx, ts)):.3f})")
        ax.plot(f_ext, np.polyval(qx, t_ext), "-", color=hex_c, lw=1.8, label=f"Quadratic fit (R²={r2(x_arr, np.polyval(qx, ts)):.3f})")
        ax.scatter([f_star_quad], [coll_quad[0]], marker="X", s=120, c=HEX_COLLISION, zorder=5, label=f"Collision f≈{f_star_quad:.1f}")
        ax.set_xlabel("Frame #")
        ax.set_ylabel("x (pixels)")
        ax.set_title("Horizontal Position x(t)")
        ax.grid(True, alpha=0.28)
        ax.legend(fontsize=8, loc="best")

        # y(t) vs frame
        ax = axes[2]
        ax.scatter(fs, y_arr, s=26, color=hex_c, alpha=0.85, label="Measured y(t)")
        ax.plot(f_ext, np.polyval(ly, t_ext), "--", color="#334155", lw=1.5, label=f"Linear fit (R²={r2(y_arr, np.polyval(ly, ts)):.3f})")
        ax.plot(f_ext, np.polyval(qy, t_ext), "-", color=hex_c, lw=1.8, label=f"Quadratic fit (R²={r2(y_arr, np.polyval(qy, ts)):.3f})")
        ax.scatter([f_star_quad], [coll_quad[1]], marker="X", s=120, c=HEX_COLLISION, zorder=5, label=f"y*≈{coll_quad[1]:.1f} px")
        ax.invert_yaxis()
        ax.set_xlabel("Frame #")
        ax.set_ylabel("y (pixels)")
        ax.set_title("Vertical Position y(t)")
        ax.grid(True, alpha=0.28)
        ax.legend(fontsize=8, loc="best")

        fig.suptitle(f"Individual Trajectory — {title_name}", fontsize=13.5, fontweight="bold")
        plt.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(OUT_DIR / f"trajectory_{name}.png", dpi=150)
        plt.close(fig)

    # Compute light 5-point moving average solely for visual trajectory smoothness
    def _smooth(arr: np.ndarray, k: int = 5) -> np.ndarray:
        pad = k // 2
        p = np.pad(arr, (pad, pad), mode="edge")
        return np.convolve(p, np.ones(k) / k, mode="valid")

    sx_s, sy_s = _smooth(sx, 5), _smooth(sy, 5)
    nx_s, ny_s = _smooth(nx, 5), _smooth(ny, 5)

    # -----------------------------------------------------------------------
    # Combined Trajectory & Collision Plot
    # -----------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), facecolor="#ffffff")

    # Panel 1: 2D Spatial plot overlaid on frame 222
    ax = axes[0, 0]
    ref_rgb = cv2.cvtColor(frames[WIDE_END], cv2.COLOR_BGR2RGB)
    ax.imshow(ref_rgb, alpha=0.80)
    # Plot raw tracked points faintly and smoothed path cleanly
    ax.scatter(sx, sy, color=HEX_SASUKE, s=14, alpha=0.45, zorder=3)
    ax.scatter(nx, ny, color=HEX_NARUTO, s=14, alpha=0.45, zorder=3)
    ax.plot(sx_s, sy_s, "-", color=HEX_SASUKE, lw=2.3, label="Sasuke path (f=180–222)", zorder=4)
    ax.plot(nx_s, ny_s, "-", color=HEX_NARUTO, lw=2.3, label="Naruto path (f=180–222)", zorder=4)
    t_ext_l = np.linspace(0.0, t_star_full, 60)
    ax.plot(np.polyval(s_lin_x, t_ext_l), np.polyval(s_lin_y, t_ext_l), "--", color="#1d4ed8", lw=1.3, alpha=0.8)
    ax.plot(np.polyval(n_lin_x, t_ext_l), np.polyval(n_lin_y, t_ext_l), "--", color="#c2410c", lw=1.3, alpha=0.8)
    ax.scatter([coll_full[0]], [coll_full[1]], marker="D", s=85, c="#facc15", edgecolors="k", zorder=6, label=f"Linear full ({coll_full[0]:.0f}, {coll_full[1]:.0f}), f≈{f_star_full:.1f}")
    ax.scatter([coll_rec[0]], [coll_rec[1]], marker="s", s=75, c="#22d3ee", edgecolors="k", zorder=6, label=f"Linear 205–222 ({coll_rec[0]:.0f}, {coll_rec[1]:.0f}), f≈{f_star_rec:.1f}")
    ax.scatter([coll_quad[0]], [coll_quad[1]], marker="*", s=240, c=HEX_COLLISION, edgecolors="w", linewidths=0.8, zorder=7, label=f"Quad ({coll_quad[0]:.0f}, {coll_quad[1]:.0f}), f≈{f_star_quad:.1f}")
    ax.set_xlim(CONTENT_X0, CONTENT_X1)
    ax.set_ylim(345, 165)
    ax.set_title("2D Paths & Predicted Collision Point (over Frame 222)", fontweight="bold")
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")
    ax.legend(fontsize=7.3, loc="upper center", ncol=2, framealpha=0.90)

    # Panel 2: x(t) convergence plot
    ax = axes[0, 1]
    t_max_p = max(t_star_full, t_star_quad) + 0.08
    tg = np.linspace(0.0, t_max_p, 200)
    fg = WIDE_START + tg * fps
    ax.scatter(fs, sx, color=HEX_SASUKE, s=22, alpha=0.85, label="Sasuke x(t)")
    ax.scatter(fs, nx, color=HEX_NARUTO, s=22, alpha=0.85, label="Naruto x(t)")
    ax.plot(fg, np.polyval(s_lin_x, tg), "--", color=HEX_SASUKE, alpha=0.65, lw=1.4, label="Linear OLS fits")
    ax.plot(fg, np.polyval(n_lin_x, tg), "--", color=HEX_NARUTO, alpha=0.65, lw=1.4)
    ax.plot(fg, np.polyval(s_quad_x, tg), "-", color=HEX_SASUKE, lw=1.9, label="Quadratic fits")
    ax.plot(fg, np.polyval(n_quad_x, tg), "-", color=HEX_NARUTO, lw=1.9)
    ax.axvline(CLASH_FRAME, color="#16a34a", ls=":", lw=1.8, label=f"Actual clash frame (f={CLASH_FRAME})")
    ax.scatter([f_star_full], [coll_full[0]], marker="D", s=85, c="#facc15", edgecolors="k", zorder=6)
    ax.scatter([f_star_quad], [coll_quad[0]], marker="*", s=220, c=HEX_COLLISION, edgecolors="k", zorder=7)
    ax.set_title("Horizontal Convergence x(t)", fontweight="bold")
    ax.set_xlabel("Frame #")
    ax.set_ylabel("x (pixels)")
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=7.6, loc="best")

    # Panel 3: y(t) evolution
    ax = axes[1, 0]
    ax.scatter(fs, sy, color=HEX_SASUKE, s=22, alpha=0.85, label="Sasuke y(t)")
    ax.scatter(fs, ny, color=HEX_NARUTO, s=22, alpha=0.85, label="Naruto y(t)")
    ax.plot(fg, np.polyval(s_quad_y, tg), "-", color=HEX_SASUKE, lw=1.8)
    ax.plot(fg, np.polyval(n_quad_y, tg), "-", color=HEX_NARUTO, lw=1.8)
    ax.axvline(CLASH_FRAME, color="#16a34a", ls=":", lw=1.8, label=f"Actual clash frame (f={CLASH_FRAME})")
    ax.scatter([f_star_quad], [coll_quad[1]], marker="*", s=220, c=HEX_COLLISION, edgecolors="k", zorder=7, label=f"Pred y*≈{coll_quad[1]:.1f} px")
    ax.invert_yaxis()
    ax.set_title("Vertical Position y(t)", fontweight="bold")
    ax.set_xlabel("Frame #")
    ax.set_ylabel("y (pixels)")
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=8, loc="best")

    # Panel 4: Separation distance ||p1(t) - p2(t)||
    ax = axes[1, 1]
    sep_obs = np.hypot(nx - sx, ny - sy)
    sep_lin = np.hypot(np.polyval(n_lin_x, tg) - np.polyval(s_lin_x, tg), np.polyval(n_lin_y, tg) - np.polyval(s_lin_y, tg))
    sep_rec = np.hypot(np.polyval(nr_x, tg) - np.polyval(sr_x, tg), np.polyval(nr_y, tg) - np.polyval(sr_y, tg))
    sep_quad = np.hypot(np.polyval(n_quad_x, tg) - np.polyval(s_quad_x, tg), np.polyval(n_quad_y, tg) - np.polyval(s_quad_y, tg))
    ax.scatter(fs, sep_obs, color="#0f172a", s=22, alpha=0.85, label="Measured separation")
    ax.plot(fg, sep_lin, "--", color="#64748b", lw=1.5, label=f"Linear (180–222): f≈{f_star_full:.1f}")
    ax.plot(fg, sep_rec, "-.", color="#0891b2", lw=1.6, label=f"Linear (205–222): f≈{f_star_rec:.1f}")
    ax.plot(fg, sep_quad, "-", color=HEX_COLLISION, lw=2.0, label=f"Quadratic (180–222): f≈{f_star_quad:.1f}")
    ax.axvline(CLASH_FRAME, color="#16a34a", ls=":", lw=1.8, label=f"Actual clash (f={CLASH_FRAME})")
    ax.set_ylim(-10, 600)
    ax.set_title("Inter-Subject Separation Distance", fontweight="bold")
    ax.set_xlabel("Frame #")
    ax.set_ylabel("Distance (pixels)")
    ax.grid(True, alpha=0.28)
    ax.legend(fontsize=7.8, loc="best")

    fig.suptitle(
        "Individual Trajectories, Motion Models, and Collision Prediction",
        fontsize=14.5,
        fontweight="bold",
        y=0.985,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "trajectories_and_collision.png", dpi=150)
    plt.close(fig)

    # -----------------------------------------------------------------------
    # Annotated Video Frame with Collision Prediction (+ Actual Clash Check)
    # -----------------------------------------------------------------------
    ann = frames[WIDE_END].copy()
    # Draw smooth tracked path polylines (faint raw dots + clean smoothed line)
    for i in range(len(sx)):
        cv2.circle(ann, (int(round(sx[i])), int(round(sy[i]))), 2, COL_SASUKE, -1, cv2.LINE_AA)
        cv2.circle(ann, (int(round(nx[i])), int(round(ny[i]))), 2, COL_NARUTO, -1, cv2.LINE_AA)
    for i in range(1, len(sx_s)):
        cv2.line(ann, (int(round(sx_s[i - 1])), int(round(sy_s[i - 1]))), (int(round(sx_s[i])), int(round(sy_s[i]))), COL_SASUKE, 2, cv2.LINE_AA)
        cv2.line(ann, (int(round(nx_s[i - 1])), int(round(ny_s[i - 1]))), (int(round(nx_s[i])), int(round(ny_s[i]))), COL_NARUTO, 2, cv2.LINE_AA)

    # Draw straight extrapolated motion arrows from final tracked position to predicted collision
    p_coll_i = (int(round(coll_quad[0])), int(round(coll_quad[1])))
    cv2.arrowedLine(ann, (int(round(sx[-1])), int(round(sy[-1]))), p_coll_i, (255, 220, 70), 3, cv2.LINE_AA, tipLength=0.22)
    cv2.arrowedLine(ann, (int(round(nx[-1])), int(round(ny[-1]))), p_coll_i, (70, 210, 255), 3, cv2.LINE_AA, tipLength=0.22)

    # Also mark the linear (205..222) collision estimate for comparison
    p_rec_i = (int(round(coll_rec[0])), int(round(coll_rec[1])))
    cv2.drawMarker(ann, p_rec_i, (255, 240, 60), cv2.MARKER_DIAMOND, 14, 2, cv2.LINE_AA)

    # Mark primary predicted collision point with crisp target crosshair
    cv2.circle(ann, p_coll_i, 16, COL_COLLISION, 2, cv2.LINE_AA)
    cv2.circle(ann, p_coll_i, 4, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.drawMarker(ann, p_coll_i, COL_COLLISION, cv2.MARKER_CROSS, 28, 2, cv2.LINE_AA)

    # Clean translucent pill banner for prediction text (no double-stroke artifact)
    banner_txt = f"Predicted Collision: ({coll_quad[0]:.0f}, {coll_quad[1]:.0f}), f~{f_star_quad:.1f}  |  Linear 205-222: ({coll_rec[0]:.0f}, {coll_rec[1]:.0f}), f~{f_star_rec:.1f}"
    hud = ann.copy()
    cv2.rectangle(hud, (CONTENT_X0 + 12, 46), (CONTENT_X0 + 622, 76), (15, 23, 42), -1)
    ann = cv2.addWeighted(hud, 0.78, ann, 0.22, 0.0)
    cv2.putText(
        ann,
        banner_txt,
        (CONTENT_X0 + 20, 66),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (248, 250, 252),
        1,
        cv2.LINE_AA,
    )

    cv2.putText(ann, "Sasuke", (int(sx[-1]) - 58, int(sy[-1]) - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 120), 2, cv2.LINE_AA)
    cv2.putText(ann, "Naruto", (int(nx[-1]) + 8, int(ny[-1]) - 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 200, 255), 2, cv2.LINE_AA)

    # Save standalone annotated frame
    cv2.imwrite(str(OUT_DIR / "collision_prediction_frame.png"), ann)

    # Also save a side-by-side comparison with the actual clash frame (f=231)
    clash = frames[CLASH_FRAME].copy()
    cv2.line(clash, (int(round(coll_quad[0])), 0), (int(round(coll_quad[0])), clash.shape[0]), (0, 255, 120), 2, cv2.LINE_AA)
    cv2.line(clash, (int(round(coll_rec[0])), 0), (int(round(coll_rec[0])), clash.shape[0]), (255, 240, 60), 2, cv2.LINE_AA)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.9), facecolor="#0f172a")
    axes[0].imshow(cv2.cvtColor(ann[:, CONTENT_X0:CONTENT_X1], cv2.COLOR_BGR2RGB))
    axes[0].set_title(
        f"Frame {WIDE_END}: Tracked Paths & Predicted Collision\n(Quad: x={coll_quad[0]:.1f}, f≈{f_star_quad:.1f} | Linear 205–222 diamond: x={coll_rec[0]:.1f}, f≈{f_star_rec:.1f})",
        color="#f1f5f9",
        fontsize=10.2,
        pad=6,
    )
    axes[0].axis("off")
    axes[1].imshow(cv2.cvtColor(clash[:, CONTENT_X0:CONTENT_X1], cv2.COLOR_BGR2RGB))
    axes[1].set_title(
        f"Frame {CLASH_FRAME}: Actual Collision in Next Shot\n(Green: Quad x={coll_quad[0]:.1f} | Cyan: Linear 205–222 x={coll_rec[0]:.1f})",
        color="#f1f5f9",
        fontsize=10.2,
        pad=6,
    )
    axes[1].axis("off")
    fig.suptitle("Collision Prediction vs. Actual Impact Frame", color="#f8fafc", fontsize=14, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(OUT_DIR / "collision_vs_actual.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    print("[Task 3] Saved trajectory_sasuke.png, trajectory_naruto.png, trajectories_and_collision.png, collision_prediction_frame.png, collision_vs_actual.png")

    return {
        "wide_range": [WIDE_START, WIDE_END],
        "actual_clash_frame": CLASH_FRAME,
        "sasuke_start": [float(sx[0]), float(sy[0])],
        "sasuke_end": [float(sx[-1]), float(sy[-1])],
        "naruto_start": [float(nx[0]), float(ny[0])],
        "naruto_end": [float(nx[-1]), float(ny[-1])],
        "r2_linear": {
            "sasuke_x": r2(sx, np.polyval(s_lin_x, ts)),
            "sasuke_y": r2(sy, np.polyval(s_lin_y, ts)),
            "naruto_x": r2(nx, np.polyval(n_lin_x, ts)),
            "naruto_y": r2(ny, np.polyval(n_lin_y, ts)),
        },
        "r2_quadratic": {
            "sasuke_x": r2(sx, np.polyval(s_quad_x, ts)),
            "sasuke_y": r2(sy, np.polyval(s_quad_y, ts)),
            "naruto_x": r2(nx, np.polyval(n_quad_x, ts)),
            "naruto_y": r2(ny, np.polyval(n_quad_y, ts)),
        },
        "collision_linear_full": {
            "point": [float(coll_full[0]), float(coll_full[1])],
            "t_sec": t_star_full,
            "frame": f_star_full,
            "miss_px": miss_full,
        },
        "collision_linear_recent": {
            "point": [float(coll_rec[0]), float(coll_rec[1])],
            "t_sec": t_star_rec,
            "frame": f_star_rec,
            "miss_px": miss_rec,
        },
        "collision_quadratic": {
            "point": [float(coll_quad[0]), float(coll_quad[1])],
            "t_sec": t_star_quad,
            "frame": f_star_quad,
            "miss_px": miss_quad,
        },
        "mean_lk_points_per_subject": {
            "sasuke": float(np.mean(hist["sasuke"]["n_lk"])),
            "naruto": float(np.mean(hist["naruto"]["n_lk"])),
        },
        "velocities_linear_full_px_per_sec": {
            "sasuke": [float(v1[0]), float(v1[1])],
            "naruto": [float(v2[0]), float(v2[1])],
        },
    }


# ---------------------------------------------------------------------------
# Additional Task C: Feature Mapping Between Two Similar Frames (SIFT + RANSAC)
# ---------------------------------------------------------------------------
def run_feature_mapping(frames: list[np.ndarray], idx1: int = 210, idx2: int = 220) -> dict:
    """Match SIFT features between two zoomed views of the same scene."""
    img1 = frames[idx1][:, CONTENT_X0:CONTENT_X1]
    img2 = frames[idx2][:, CONTENT_X0:CONTENT_X1]
    g1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # Mask out top-left Crunchyroll watermark and bottom-right copyright text
    h, w = g1.shape
    mask = np.full((h, w), 255, dtype=np.uint8)
    mask[0:48, 0:210] = 0
    mask[h - 32 : h, w - 120 : w] = 0

    sift = cv2.SIFT_create(nfeatures=800)
    kp1, des1 = sift.detectAndCompute(g1, mask)
    kp2, des2 = sift.detectAndCompute(g2, mask)

    bf = cv2.BFMatcher(cv2.NORM_L2)
    knn = bf.knnMatch(des1, des2, k=2)

    # Lowe's ratio test
    good_matches = []
    for m, n in knn:
        if m.distance < 0.72 * n.distance:
            good_matches.append(m)

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    H, inlier_mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 3.0)
    inliers = inlier_mask.ravel().astype(bool) if inlier_mask is not None else np.zeros(len(good_matches), dtype=bool)
    inlier_matches = [m for m, flag in zip(good_matches, inliers) if flag]

    # Sort inliers by descriptor distance and display top 75 cleanly so lines are legible
    inlier_matches_sorted = sorted(inlier_matches, key=lambda m: m.distance)
    shown = inlier_matches_sorted[:75]

    canvas = np.hstack([img1.copy(), img2.copy()])
    rng = np.random.default_rng(42)
    for m in shown:
        p1 = (int(round(kp1[m.queryIdx].pt[0])), int(round(kp1[m.queryIdx].pt[1])))
        p2 = (int(round(kp2[m.trainIdx].pt[0])) + w, int(round(kp2[m.trainIdx].pt[1])))
        color = tuple(int(c) for c in rng.integers(80, 255, size=3))
        cv2.circle(canvas, p1, 4, color, 1, cv2.LINE_AA)
        cv2.circle(canvas, p2, 4, color, 1, cv2.LINE_AA)
        cv2.line(canvas, p1, p2, color, 1, cv2.LINE_AA)

    scale_est = float(np.sqrt(abs(np.linalg.det(H[:2, :2])))) if H is not None else 1.0

    fig, ax = plt.subplots(figsize=(15, 4.9), facecolor="#0f172a")
    ax.imshow(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    ax.set_title(
        f"SIFT Feature Mapping: Frame {idx1} vs. Frame {idx2}  |  "
        f"Keypoints: {len(kp1)} / {len(kp2)}  |  Ratio-test: {len(good_matches)}  |  "
        f"RANSAC inliers: {int(inliers.sum())} ({100.0 * inliers.sum() / max(1, len(good_matches)):.1f}%)  |  "
        f"Zoom scale≈{scale_est:.3f}×",
        color="#f8fafc",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )
    ax.text(16, h - 18, f"Frame {idx1}", color="#fef08a", fontsize=11, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#0f172a", alpha=0.82))
    ax.text(w + 16, h - 18, f"Frame {idx2}", color="#fef08a", fontsize=11, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#0f172a", alpha=0.82))
    ax.axis("off")
    plt.tight_layout()
    out_path = OUT_DIR / "feature_mapping.png"
    fig.savefig(out_path, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    print(
        f"[Task C] SIFT {idx1}<->{idx2}: kp=({len(kp1)}, {len(kp2)}), "
        f"ratio_good={len(good_matches)}, ransac_inliers={int(inliers.sum())}, scale={scale_est:.3f}x"
    )
    return {
        "frame_1": idx1,
        "frame_2": idx2,
        "keypoints_1": len(kp1),
        "keypoints_2": len(kp2),
        "ratio_test_matches": len(good_matches),
        "ransac_inliers": int(inliers.sum()),
        "inlier_ratio_pct": float(100.0 * inliers.sum() / max(1, len(good_matches))),
        "shown_matches": len(shown),
        "estimated_scale": scale_est,
    }


def main() -> None:
    skip_video = "--skip-video" in sys.argv
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames, fps = load_video(VIDEO_PATH)
    print(f"Loaded {len(frames)} frames from {VIDEO_PATH.name} ({frames[0].shape[1]}x{frames[0].shape[0]} @ {fps:.3f} fps)")

    metrics_path = OUT_DIR / "metrics.json"
    prev_metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}

    if skip_video and "optical_flow" in prev_metrics:
        flow_stats = prev_metrics["optical_flow"]
        cmp_stats = prev_metrics["single_vs_pyramidal"]
    else:
        flow_stats = run_full_video_optical_flow(frames, fps)
        cmp_stats = run_lk_comparison(frames)

    track_stats = track_subjects_and_predict(frames, fps)
    match_stats = run_feature_mapping(frames, idx1=210, idx2=220)

    metrics = {
        "parameters": {
            "lk_win_size": LK_WIN_SIZE,
            "lk_pyr_levels": LK_PYR_LEVELS,
            "lk_max_iter": LK_MAX_ITER,
            "lk_eps": LK_EPS,
            "lk_min_eig": LK_MIN_EIG,
            "lk_max_err": LK_MAX_ERR,
            "lk_fb_thresh": LK_FB_THRESH,
            "gftt_max_corners": MAX_CORNERS,
            "gftt_quality_level": QUALITY_LEVEL,
            "gftt_min_distance": MIN_DISTANCE,
        },
        "optical_flow": flow_stats,
        "single_vs_pyramidal": cmp_stats,
        "tracking_and_collision": track_stats,
        "feature_mapping": match_stats,
    }
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nAll deliverables written to {OUT_DIR}")


if __name__ == "__main__":
    main()
