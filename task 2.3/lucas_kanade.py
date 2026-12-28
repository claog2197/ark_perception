"""From-scratch Lucas-Kanade sparse optical flow implementation.

No built-in OpenCV optical flow functions (e.g., cv2.calcOpticalFlowPyrLK,
cv2.calcOpticalFlowFarneback) are used anywhere in this module. All image
smoothing, spatial/temporal gradients, bilinear interpolation, Gaussian
pyramids, structure tensors, eigenvalue checks, and 2x2 least-squares solves
are implemented directly with NumPy.
"""

from __future__ import annotations

import numpy as np


def _gaussian_kernel_1d(sigma: float, radius: int | None = None) -> np.ndarray:
    """Create a normalized 1D Gaussian kernel."""
    if sigma <= 0:
        return np.array([1.0], dtype=np.float32)
    if radius is None:
        radius = max(1, int(np.ceil(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float32)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return (k / k.sum()).astype(np.float32)


def _convolve_1d_axis(img: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    """Separable 1D convolution with edge-replicated padding."""
    pad = len(kernel) // 2
    if axis == 0:
        padded = np.pad(img, ((pad, pad), (0, 0)), mode="edge")
        out = np.zeros_like(img, dtype=np.float32)
        for i, w in enumerate(kernel):
            out += w * padded[i : i + img.shape[0], :]
        return out
    else:
        padded = np.pad(img, ((0, 0), (pad, pad)), mode="edge")
        out = np.zeros_like(img, dtype=np.float32)
        for i, w in enumerate(kernel):
            out += w * padded[:, i : i + img.shape[1]]
        return out


def gaussian_blur(img: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    """Separable 2D Gaussian smoothing implemented in pure NumPy."""
    if sigma <= 0:
        return img.astype(np.float32, copy=True)
    k = _gaussian_kernel_1d(sigma)
    tmp = _convolve_1d_axis(img.astype(np.float32), k, axis=1)
    return _convolve_1d_axis(tmp, k, axis=0)


def compute_spatial_gradients(img: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute spatial image gradients (Ix, Iy) using central-difference Scharr stencil.

    Using the 3x3 Scharr operator normalized by 32 provides better rotational
    symmetry than plain central differences while remaining purely from scratch.
    """
    f = img.astype(np.float32)
    p = np.pad(f, ((1, 1), (1, 1)), mode="edge")

    # Scharr x-derivative kernel: [[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]] / 32
    ix = (
        -3.0 * p[:-2, :-2] + 3.0 * p[:-2, 2:]
        - 10.0 * p[1:-1, :-2] + 10.0 * p[1:-1, 2:]
        - 3.0 * p[2:, :-2] + 3.0 * p[2:, 2:]
    ) / 32.0

    # Scharr y-derivative kernel: [[-3, -10, -3], [0, 0, 0], [3, 10, 3]] / 32
    iy = (
        -3.0 * p[:-2, :-2] - 10.0 * p[:-2, 1:-1] - 3.0 * p[:-2, 2:]
        + 3.0 * p[2:, :-2] + 10.0 * p[2:, 1:-1] + 3.0 * p[2:, 2:]
    ) / 32.0

    return ix, iy


def bilinear_sample(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample a 2D float image at sub-pixel coordinates (xs, ys) via bilinear interpolation.

    Returns (values, valid_mask) where valid_mask is True for coordinates strictly inside
    the image bounds [0, W-1] x [0, H-1].
    """
    h, w = img.shape
    valid = (xs >= 0.0) & (xs <= w - 1.001) & (ys >= 0.0) & (ys <= h - 1.001)

    xs_c = np.clip(xs, 0.0, w - 1.001)
    ys_c = np.clip(ys, 0.0, h - 1.001)

    x0 = np.floor(xs_c).astype(np.int32)
    y0 = np.floor(ys_c).astype(np.int32)
    x1 = x0 + 1
    y1 = y0 + 1

    dx = xs_c - x0
    dy = ys_c - y0

    w00 = (1.0 - dx) * (1.0 - dy)
    w10 = dx * (1.0 - dy)
    w01 = (1.0 - dx) * dy
    w11 = dx * dy

    vals = (
        w00 * img[y0, x0]
        + w10 * img[y0, x1]
        + w01 * img[y1, x0]
        + w11 * img[y1, x1]
    )
    return vals.astype(np.float32), valid


def build_gaussian_pyramid(gray: np.ndarray, levels: int = 3, sigma: float = 1.0) -> list[np.ndarray]:
    """Build a Gaussian image pyramid [level_0 (full res), level_1 (half), ...]."""
    pyr: list[np.ndarray] = [gray.astype(np.float32)]
    for _ in range(1, levels):
        prev = pyr[-1]
        if min(prev.shape) < 16:
            break
        blurred = gaussian_blur(prev, sigma=sigma)
        # Subsample by 2 in both dimensions
        down = blurred[::2, ::2]
        pyr.append(down)
    return pyr


def lucas_kanade_single_scale(
    prev_gray: np.ndarray,
    next_gray: np.ndarray,
    points: np.ndarray,
    win_size: int = 15,
    max_iter: int = 1,
    eps: float = 0.01,
    min_eig: float = 1e-4,
    blur_sigma: float = 0.8,
    max_disp: float | None = None,
    init_flow: np.ndarray | None = None,
    use_gaussian_window: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Track sparse points from prev_gray to next_gray using from-scratch Lucas-Kanade.

    Solves the weighted or box-windowed normal equations at each point:
        [ sum(w * Ix^2)    sum(w * Ix*Iy) ] [ du ] = - [ sum(w * Ix*It) ]
        [ sum(w * Ix*Iy)   sum(w * Iy^2)  ] [ dv ]     [ sum(w * Iy*It) ]

    When max_iter == 1 and init_flow is None, this reduces to the exact classic
    single-shot Lucas-Kanade formulation. When max_iter > 1, it performs
    inverse-compositional / iterative warping on next_gray via bilinear sampling.

    Args:
        prev_gray: HxW grayscale frame at time t.
        next_gray: HxW grayscale frame at time t+1.
        points: Nx2 array of (x, y) pixel coordinates in prev_gray.
        win_size: Odd window side length W (window covers W x W pixels).
        max_iter: Maximum Gauss-Newton / LK iterations per point.
        eps: Convergence tolerance on step norm sqrt(du^2 + dv^2).
        min_eig: Minimum eigenvalue threshold for normalized structure tensor
            (scaled by 1/(255^2 * sum(w)) or mean pixel variance) to reject
            low-texture / aperture-problem windows.
        blur_sigma: Pre-smoothing sigma (0 disables smoothing).
        max_disp: Optional maximum allowed displacement magnitude in pixels.
        init_flow: Optional Nx2 initial flow guess (u0, v0).
        use_gaussian_window: If True, weight pixels inside the window with a
            2D Gaussian; otherwise use uniform weights.

    Returns:
        next_pts: Nx2 float32 array of tracked (x, y) locations.
        status: N uint8 array (1 = successfully tracked, 0 = lost/rejected).
        err: N float32 array of mean absolute photometric residual after tracking.
    """
    if win_size % 2 == 0:
        raise ValueError("win_size must be odd.")

    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    n_pts = pts.shape[0]
    next_pts = pts.copy()
    status = np.zeros(n_pts, dtype=np.uint8)
    err = np.full(n_pts, np.inf, dtype=np.float32)

    if n_pts == 0:
        return next_pts, status, err

    # Normalize intensities to [0, 1] so min_eig threshold is intuitive and scale-consistent
    i1 = prev_gray.astype(np.float32) / 255.0 if prev_gray.max() > 1.5 else prev_gray.astype(np.float32)
    i2 = next_gray.astype(np.float32) / 255.0 if next_gray.max() > 1.5 else next_gray.astype(np.float32)

    if blur_sigma > 0:
        i1 = gaussian_blur(i1, sigma=blur_sigma)
        i2 = gaussian_blur(i2, sigma=blur_sigma)

    ix_img, iy_img = compute_spatial_gradients(i1)

    half = win_size // 2
    offs = np.arange(-half, half + 1, dtype=np.float32)
    ox, oy = np.meshgrid(offs, offs)  # shape (W, W)
    ox_f = ox.ravel()
    oy_f = oy.ravel()

    if use_gaussian_window:
        w_1d = _gaussian_kernel_1d(sigma=win_size / 5.0, radius=half)
        weights = np.outer(w_1d, w_1d).ravel().astype(np.float32)
    else:
        weights = np.ones(win_size * win_size, dtype=np.float32)
    w_sum = float(weights.sum())

    if init_flow is not None:
        flows = np.asarray(init_flow, dtype=np.float32).reshape(n_pts, 2).copy()
    else:
        flows = np.zeros((n_pts, 2), dtype=np.float32)

    h, w = i1.shape

    for k in range(n_pts):
        x0, y0 = float(pts[k, 0]), float(pts[k, 1])
        # Reject points whose window extends beyond image boundaries
        if x0 - half < 0 or x0 + half >= w - 1 or y0 - half < 0 or y0 + half >= h - 1:
            continue

        xs1 = x0 + ox_f
        ys1 = y0 + oy_f

        patch1, v1 = bilinear_sample(i1, xs1, ys1)
        if not np.all(v1):
            continue
        ix, _ = bilinear_sample(ix_img, xs1, ys1)
        iy, _ = bilinear_sample(iy_img, xs1, ys1)

        # Structure tensor G = A^T W A (2x2 symmetric positive semi-definite matrix)
        gxx = float(np.sum(weights * ix * ix))
        gxy = float(np.sum(weights * ix * iy))
        gyy = float(np.sum(weights * iy * iy))

        det = gxx * gyy - gxy * gxy
        trace = gxx + gyy
        if trace <= 1e-12:
            continue

        # Exact closed-form eigenvalues of 2x2 symmetric matrix G
        disc = max(0.0, (gxx - gyy) ** 2 + 4.0 * gxy * gxy)
        lam_min = 0.5 * (trace - np.sqrt(disc))
        if (lam_min / w_sum) < min_eig or det <= 1e-12:
            continue

        u, v = float(flows[k, 0]), float(flows[k, 1])
        ok = True
        final_err = np.inf

        for _ in range(max_iter):
            xs2 = xs1 + u
            ys2 = ys1 + v
            patch2, v2 = bilinear_sample(i2, xs2, ys2)
            if not np.all(v2):
                ok = False
                break

            # Temporal derivative I_t = I2(x + u, y + v) - I1(x, y)
            it = patch2 - patch1
            final_err = float(np.sum(weights * np.abs(it)) / w_sum)

            # Right-hand side b = -A^T W I_t
            bx = -float(np.sum(weights * ix * it))
            by = -float(np.sum(weights * iy * it))

            # Solve G * [du, dv]^T = b using explicit 2x2 inverse
            du = (gyy * bx - gxy * by) / det
            dv = (-gxy * bx + gxx * by) / det

            if not (np.isfinite(du) and np.isfinite(dv)):
                ok = False
                break

            u += du
            v += dv

            if max_disp is not None and (u * u + v * v) > max_disp * max_disp:
                ok = False
                break

            if du * du + dv * dv < eps * eps:
                break

        if not ok:
            continue

        nx = x0 + u
        ny = y0 + v
        if not (0.0 <= nx < w - 1 and 0.0 <= ny < h - 1):
            continue

        # Recompute final residual at converged location if we moved after last eval
        xs2 = xs1 + u
        ys2 = ys1 + v
        patch2, v2 = bilinear_sample(i2, xs2, ys2)
        if not np.all(v2):
            continue
        final_err = float(np.sum(weights * np.abs(patch2 - patch1)) / w_sum)

        next_pts[k, 0] = nx
        next_pts[k, 1] = ny
        status[k] = 1
        err[k] = final_err

    return next_pts, status, err


def lucas_kanade_pyramidal(
    prev_gray: np.ndarray,
    next_gray: np.ndarray,
    points: np.ndarray,
    win_size: int = 15,
    levels: int = 3,
    max_iter: int = 10,
    eps: float = 0.01,
    min_eig: float = 1e-4,
    blur_sigma: float = 0.8,
    max_err: float = 0.12,
    use_gaussian_window: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Coarse-to-fine pyramidal Lucas-Kanade tracker implemented from scratch."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    n_pts = pts.shape[0]
    if n_pts == 0:
        return pts.copy(), np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.float32)

    p1 = prev_gray.astype(np.float32) / 255.0 if prev_gray.max() > 1.5 else prev_gray.astype(np.float32)
    p2 = next_gray.astype(np.float32) / 255.0 if next_gray.max() > 1.5 else next_gray.astype(np.float32)

    pyr1 = build_gaussian_pyramid(p1, levels=levels, sigma=1.0)
    pyr2 = build_gaussian_pyramid(p2, levels=levels, sigma=1.0)
    actual_levels = min(len(pyr1), len(pyr2))

    # Propagate flow guess from coarsest level to finest level
    flow_guess = np.zeros((n_pts, 2), dtype=np.float32)
    active = np.ones(n_pts, dtype=bool)
    final_pts = pts.copy()
    final_err = np.full(n_pts, np.inf, dtype=np.float32)

    for lvl in range(actual_levels - 1, -1, -1):
        scale = 1.0 / (2 ** lvl)
        lvl_pts = pts * scale
        lvl_init = flow_guess

        new_pts, st, err = lucas_kanade_single_scale(
            pyr1[lvl],
            pyr2[lvl],
            lvl_pts,
            win_size=win_size,
            max_iter=max_iter,
            eps=eps,
            min_eig=min_eig if lvl == 0 else min_eig * 0.5,
            blur_sigma=blur_sigma,
            max_disp=None,
            init_flow=lvl_init,
            use_gaussian_window=use_gaussian_window,
        )

        # Update flow estimate for points that succeeded at this level
        lvl_flow = new_pts - lvl_pts
        if lvl > 0:
            # For coarse levels, keep previous guess if a point temporarily fails near border
            succ = st == 1
            flow_guess[succ] = 2.0 * lvl_flow[succ]
            flow_guess[~succ] = 2.0 * flow_guess[~succ]
        else:
            active = (st == 1) & (err <= max_err)
            final_pts[active] = new_pts[active]
            final_err = err

    return final_pts, active.astype(np.uint8), final_err


def track_with_fb_check(
    prev_gray: np.ndarray,
    next_gray: np.ndarray,
    points: np.ndarray,
    win_size: int = 15,
    levels: int = 3,
    max_iter: int = 10,
    eps: float = 0.01,
    min_eig: float = 1e-4,
    max_err: float = 0.12,
    fb_thresh: float = 1.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pyramidal Lucas-Kanade with forward-backward consistency filtering."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    if len(pts) == 0:
        return pts.copy(), np.zeros(0, dtype=np.uint8), np.zeros(0, dtype=np.float32)

    fwd_pts, st_fwd, err_fwd = lucas_kanade_pyramidal(
        prev_gray,
        next_gray,
        pts,
        win_size=win_size,
        levels=levels,
        max_iter=max_iter,
        eps=eps,
        min_eig=min_eig,
        max_err=max_err,
    )
    bwd_pts, st_bwd, _ = lucas_kanade_pyramidal(
        next_gray,
        prev_gray,
        fwd_pts,
        win_size=win_size,
        levels=levels,
        max_iter=max_iter,
        eps=eps,
        min_eig=min_eig,
        max_err=max_err,
    )

    fb_dist = np.linalg.norm(pts - bwd_pts, axis=1)
    good = (st_fwd == 1) & (st_bwd == 1) & (fb_dist <= fb_thresh)
    return fwd_pts, good.astype(np.uint8), err_fwd
