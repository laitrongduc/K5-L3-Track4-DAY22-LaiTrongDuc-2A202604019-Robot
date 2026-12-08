import hashlib
from pathlib import Path
import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from geometry import xyz_pair_error


def _seed_from_key(*parts) -> int:
    key = ":".join(str(p) for p in parts)
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16)


def load_rgbd_pair(base_dir: Path, row, depth_scale=5000.0, valid_min=0.3, valid_max=5.0):
    bgr = cv2.imread(str(base_dir / row["rgb"]))
    raw = cv2.imread(str(base_dir / row["depth"]), cv2.IMREAD_UNCHANGED)
    if bgr is None or raw is None:
        raise FileNotFoundError(f"Failed to read {row['rgb']} or {row['depth']}")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    ref_m = raw.astype(np.float32) / float(depth_scale)
    valid_ref = np.isfinite(ref_m) & (ref_m > valid_min) & (ref_m <= valid_max)
    return rgb, ref_m, valid_ref


def generate_nested_masks(valid_ref: np.ndarray, densities: list[float], frame_id: str, seed: int):
    rng = np.random.default_rng(_seed_from_key(frame_id, seed))
    valid_idx = np.flatnonzero(valid_ref)
    perm = rng.permutation(valid_idx)
    n_valid = len(valid_idx)
    masks = {}
    h, w = valid_ref.shape
    for d in sorted(densities):
        k = max(16, min(n_valid, int(round(d * n_valid))))
        m = np.zeros(h * w, dtype=bool)
        m[perm[:k]] = True
        masks[float(d)] = m.reshape(h, w)
    eval_mask = valid_ref & (~masks[float(max(densities))])
    return masks, eval_mask


def corrupt_outliers(
    ref_m: np.ndarray,
    prompt_mask: np.ndarray,
    rate=0.10,
    low_mult=0.4,
    high_mult=2.2,
    clip_min=0.35,
    clip_max=4.95,
    frame_id="",
    seed=0,
    density=0.0,
):
    rng = np.random.default_rng(_seed_from_key("outlier", frame_id, seed, density))
    z_out = ref_m.copy()
    idx = np.flatnonzero(prompt_mask)
    n_bad = max(1, int(round(rate * len(idx))))
    chosen = rng.choice(idx, size=min(n_bad, len(idx)), replace=False)
    flat = z_out.reshape(-1)
    half = len(chosen) // 2
    hi_idx = chosen[:half]
    lo_idx = chosen[half:]
    flat[hi_idx] = np.clip(flat[hi_idx] * high_mult, clip_min, clip_max)
    flat[lo_idx] = np.clip(flat[lo_idx] * low_mult, clip_min, clip_max)
    return z_out


def corrupt_gaussian(
    ref_m: np.ndarray,
    prompt_mask: np.ndarray,
    sigma_m=0.05,
    clip_min=0.3,
    clip_max=5.0,
    frame_id="",
    seed=0,
    density=0.0,
):
    rng = np.random.default_rng(_seed_from_key("gauss", frame_id, seed, density))
    z_out = ref_m.copy()
    n = int(prompt_mask.sum())
    noise = rng.normal(0.0, sigma_m, size=n).astype(np.float32)
    z_out[prompt_mask] = np.clip(z_out[prompt_mask] + noise, clip_min, clip_max)
    return z_out


def depth_only_linear(z_sparse_src: np.ndarray, prompt_mask: np.ndarray, eval_mask: np.ndarray):
    h, w = prompt_mask.shape
    v_p, u_p = np.nonzero(prompt_mask)
    vals = z_sparse_src[v_p, u_p].astype(np.float64)
    coords = np.column_stack([v_p, u_p]).astype(np.float64)
    interp = LinearNDInterpolator(coords, vals, fill_value=np.nan)
    gv, gu = np.meshgrid(np.arange(h, dtype=np.float64), np.arange(w, dtype=np.float64), indexing="ij")
    z_lin = interp(gv, gu).astype(np.float32)
    hull_cov = float(np.isfinite(z_lin)[eval_mask].mean()) if eval_mask.any() else 0.0

    missing = ~np.isfinite(z_lin)
    if missing.any():
        _, indices = distance_transform_edt(~prompt_mask, return_indices=True)
        z_nn = z_sparse_src[indices[0], indices[1]]
        z_lin[missing] = z_nn[missing]
    return z_lin, hull_cov


def ols_align(z_rgb: np.ndarray, z_s: np.ndarray, v_p: np.ndarray, u_p: np.ndarray):
    x = z_rgb[v_p, u_p].astype(np.float64)
    y = z_s.astype(np.float64)
    if len(x) < 2 or np.std(x) < 1e-6:
        s, t = 1.0, float(np.mean(y - x))
    else:
        a = np.column_stack([x, np.ones_like(x)])
        s, t = np.linalg.lstsq(a, y, rcond=None)[0]
        s = float(np.clip(s, 0.25, 4.0))
        t = float(t)
    z_align = np.clip(s * z_rgb + t, 0.1, 15.0).astype(np.float32)
    return z_align, (s, t)


def ransac_huber_align(z_rgb: np.ndarray, z_s: np.ndarray, v_p: np.ndarray, u_p: np.ndarray, seed=0):
    x = z_rgb[v_p, u_p].astype(np.float64)
    y = z_s.astype(np.float64)
    n = len(x)
    if n < 2 or np.std(x) < 1e-6:
        s, t = 1.0, float(np.median(y - x))
        return np.clip(s * z_rgb + t, 0.1, 15.0).astype(np.float32), (s, t)

    rng = np.random.default_rng(seed)
    best_s, best_t, best_loss = 1.0, float(np.median(y - x)), np.inf
    delta_init = 0.15
    for _ in range(64):
        i, j = rng.choice(n, size=2, replace=False)
        dx = x[j] - x[i]
        if abs(dx) < 1e-4:
            continue
        s_cand = (y[j] - y[i]) / dx
        if not (0.25 <= s_cand <= 4.0):
            continue
        t_cand = y[i] - s_cand * x[i]
        r = np.abs(s_cand * x + t_cand - y)
        huber = np.where(r <= delta_init, 0.5 * r * r, delta_init * (r - 0.5 * delta_init)).sum()
        if huber < best_loss:
            best_loss = huber
            best_s, best_t = float(s_cand), float(t_cand)

    s, t = best_s, best_t
    a = np.column_stack([x, np.ones_like(x)])
    for _ in range(10):
        res = s * x + t - y
        mad = np.median(np.abs(res - np.median(res)))
        delta = max(0.05, 1.345 * 1.4826 * mad)
        abs_r = np.abs(res)
        w = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-8))
        aw = a * w[:, None]
        lhs = aw.T @ a + 1e-6 * np.eye(2)
        rhs = aw.T @ y
        s_new, t_new = np.linalg.solve(lhs, rhs)
        s = float(np.clip(s_new, 0.25, 4.0))
        t = float(t_new)

    z_align = np.clip(s * z_rgb + t, 0.1, 15.0).astype(np.float32)
    return z_align, (s, t)


def mad_inliers(r_obs: np.ndarray, k_mad=3.0, min_floor=0.05):
    med = np.median(r_obs)
    mad = np.median(np.abs(r_obs - med))
    thresh = max(k_mad * 1.4826 * mad, min_floor)
    mask = np.abs(r_obs - med) <= thresh
    if mask.sum() < min(10, len(r_obs)):
        order = np.argsort(np.abs(r_obs - med))
        mask = np.zeros_like(r_obs, dtype=bool)
        mask[order[: max(1, len(r_obs) // 2)]] = True
    return mask


def guided_filter(guide: np.ndarray, src: np.ndarray, radius=8, eps=1e-3):
    ksize = (2 * radius + 1, 2 * radius + 1)
    g = guide.astype(np.float32)
    p = src.astype(np.float32)
    mean_g = cv2.boxFilter(g, -1, ksize)
    mean_p = cv2.boxFilter(p, -1, ksize)
    corr_gg = cv2.boxFilter(g * g, -1, ksize)
    corr_gp = cv2.boxFilter(g * p, -1, ksize)
    var_g = corr_gg - mean_g * mean_g
    cov_gp = corr_gp - mean_g * mean_p
    a = cov_gp / (var_g + eps)
    b = mean_p - a * mean_g
    mean_a = cv2.boxFilter(a, -1, ksize)
    mean_b = cv2.boxFilter(b, -1, ksize)
    return mean_a * g + mean_b


def solve_residual_grid(
    rgb: np.ndarray,
    z_align: np.ndarray,
    v_in: np.ndarray,
    u_in: np.ndarray,
    r_in: np.ndarray,
    ds=4,
    lambda_reg=2.0,
    sigma_rgb=0.10,
    sigma_z=0.10,
    edge_guided=True,
):
    h, w = z_align.shape
    hs, ws = h // ds, w // ds
    n_cells = hs * ws

    vs = np.clip(v_in // ds, 0, hs - 1)
    us = np.clip(u_in // ds, 0, ws - 1)
    idx = vs * ws + us
    c_cell = np.bincount(idx, minlength=n_cells).astype(np.float64)
    sum_r = np.bincount(idx, weights=r_in.astype(np.float64), minlength=n_cells)

    rgb_s = cv2.resize(rgb.astype(np.float32) / 255.0, (ws, hs), interpolation=cv2.INTER_AREA)
    z_s = cv2.resize(z_align.astype(np.float32), (ws, hs), interpolation=cv2.INTER_AREA)

    # Build 4-neighbor edge lists
    grid_ids = np.arange(n_cells).reshape(hs, ws)
    p_h = grid_ids[:, :-1].ravel()
    q_h = grid_ids[:, 1:].ravel()
    p_v = grid_ids[:-1, :].ravel()
    q_v = grid_ids[1:, :].ravel()
    p_all = np.concatenate([p_h, p_v])
    q_all = np.concatenate([q_h, q_v])

    if edge_guided:
        rgb_flat = rgb_s.reshape(n_cells, 3).astype(np.float64)
        z_flat = z_s.reshape(n_cells).astype(np.float64)
        drgb2 = np.sum((rgb_flat[p_all] - rgb_flat[q_all]) ** 2, axis=1)
        z_mean = np.maximum(0.5 * (z_flat[p_all] + z_flat[q_all]), 0.3)
        dz_rel2 = ((z_flat[p_all] - z_flat[q_all]) / z_mean) ** 2
        w_pq = np.exp(-drgb2 / (2.0 * sigma_rgb * sigma_rgb) - dz_rel2 / (2.0 * sigma_z * sigma_z)) + 1e-4
    else:
        w_pq = np.ones(len(p_all), dtype=np.float64)

    diag_lap = np.zeros(n_cells, dtype=np.float64)
    np.add.at(diag_lap, p_all, w_pq)
    np.add.at(diag_lap, q_all, w_pq)

    rows = np.concatenate([p_all, q_all])
    cols = np.concatenate([q_all, p_all])
    data = np.concatenate([-lambda_reg * w_pq, -lambda_reg * w_pq])
    a_off = coo_matrix((data, (rows, cols)), shape=(n_cells, n_cells))
    a_diag = diags(c_cell + lambda_reg * diag_lap + 1e-4, format="csc")
    a_mat = (a_off.tocsc() + a_diag)

    r_grid = spsolve(a_mat, sum_r).reshape(hs, ws).astype(np.float32)
    r_full = cv2.resize(r_grid, (w, h), interpolation=cv2.INTER_LINEAR)

    if edge_guided:
        z_min = float(z_align.min())
        z_span = max(float(z_align.max()) - z_min, 1e-3)
        guide = (z_align - z_min) / z_span
        r_full = guided_filter(guide, r_full, radius=8, eps=1e-3)

    return np.clip(z_align + r_full, 0.1, 15.0).astype(np.float32)


def run_fusion_variant(
    variant: str,
    rgb: np.ndarray,
    z_rgb: np.ndarray,
    z_sparse_src: np.ndarray,
    prompt_mask: np.ndarray,
    params: dict,
    seed=0,
):
    v_p, u_p = np.nonzero(prompt_mask)
    z_s = z_sparse_src[v_p, u_p]

    if variant == "c_ols_global":
        z_pred, _ = ols_align(z_rgb, z_s, v_p, u_p)
        return z_pred

    z_align, _ = ransac_huber_align(z_rgb, z_s, v_p, u_p, seed=seed)
    if variant == "c_robust_global":
        return z_align

    r_obs = z_s - z_align[v_p, u_p]
    inlier = mad_inliers(r_obs, k_mad=float(params["k_mad"]))
    v_in, u_in, r_in = v_p[inlier], u_p[inlier], r_obs[inlier]

    edge_guided = variant == "c_fusion_full"
    return solve_residual_grid(
        rgb,
        z_align,
        v_in,
        u_in,
        r_in,
        ds=int(params["downsample"]),
        lambda_reg=float(params["lambda_reg"]),
        sigma_rgb=float(params["sigma_rgb"]),
        sigma_z=float(params["sigma_z"]),
        edge_guided=edge_guided,
    )


def compute_metrics(pred_m: np.ndarray, ref_m: np.ndarray, eval_mask: np.ndarray, K: np.ndarray):
    eval_mask = np.asarray(eval_mask, dtype=bool)
    eval_pixels = int(eval_mask.sum())
    valid = eval_mask & np.isfinite(pred_m) & (pred_m > 0) & np.isfinite(ref_m) & (ref_m > 0)
    valid_pixels = int(valid.sum())
    coverage = valid_pixels / eval_pixels if eval_pixels > 0 else 0.0
    if valid_pixels == 0:
        return {
            "abs_rel": np.nan,
            "rmse_m": np.nan,
            "delta1": np.nan,
            "coverage": float(coverage),
            "xyz_median_m": np.nan,
            "xyz_p95_m": np.nan,
            "valid_pixels": 0,
            "eval_pixels": eval_pixels,
        }
    p = pred_m[valid].astype(np.float64)
    r = ref_m[valid].astype(np.float64)
    abs_rel = float(np.mean(np.abs(p - r) / r))
    rmse_m = float(np.sqrt(np.mean((p - r) ** 2)))
    ratio = np.maximum(p / r, r / p)
    delta1 = float(np.mean(ratio < 1.25))
    xyz = xyz_pair_error(pred_m, ref_m, K, eval_mask)
    return {
        "abs_rel": abs_rel,
        "rmse_m": rmse_m,
        "delta1": delta1,
        "coverage": float(coverage),
        "xyz_median_m": xyz["xyz_median_m"],
        "xyz_p95_m": xyz["xyz_p95_m"],
        "valid_pixels": valid_pixels,
        "eval_pixels": eval_pixels,
    }
