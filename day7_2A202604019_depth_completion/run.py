import argparse
import itertools
import json
import os
import time
from pathlib import Path
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import yaml

from completion import (
    compute_metrics,
    corrupt_gaussian,
    corrupt_outliers,
    depth_only_linear,
    generate_nested_masks,
    load_rgbd_pair,
    mad_inliers,
    ols_align,
    ransac_huber_align,
    run_fusion_variant,
    solve_residual_grid,
)
from geometry import make_T_robot_cam, transform_xyz, xyz_from_depth
from metric_depth import MetricDepth
from prepare_rgbd import build_manifest

BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.yaml"
MANIFEST_PATH = BASE_DIR / "manifest.csv"
RESULTS_DIR = BASE_DIR / "results"
CACHE_DIR = RESULTS_DIR / "cache_rgb"
PRED_DIR = RESULTS_DIR / "predictions"


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_config(cfg):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def get_K(cfg):
    c = cfg["camera"]
    return np.array(
        [[c["fx"], 0.0, c["cx"]], [0.0, c["fy"], c["cy"]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def cache_key(row):
    return f"{row['sequence']}_{row['id']}"


def stage_prepare():
    return build_manifest(BASE_DIR / "data", MANIFEST_PATH)


def stage_cache_rgb(cfg):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(MANIFEST_PATH, dtype={"id": str})
    est = MetricDepth(
        device=cfg["model"]["device"],
        size=int(cfg["model"]["input_size"]),
        local_files_only=True,
    )
    # Warm up CPU model
    first_rgb, _, _ = load_rgbd_pair(
        BASE_DIR,
        df.iloc[0],
        cfg["camera"]["depth_scale"],
        cfg["camera"]["valid_min_m"],
        cfg["camera"]["valid_max_m"],
    )
    for _ in range(3):
        _ = est.predict(first_rgb)

    rows = []
    for _, row in df.iterrows():
        out_path = CACHE_DIR / f"{cache_key(row)}.npy"
        rgb, _, _ = load_rgbd_pair(
            BASE_DIR,
            row,
            cfg["camera"]["depth_scale"],
            cfg["camera"]["valid_min_m"],
            cfg["camera"]["valid_max_m"],
        )
        t0 = time.perf_counter()
        z_rgb = est.predict(rgb)
        ms = (time.perf_counter() - t0) * 1000.0
        np.save(out_path, z_rgb.astype(np.float32))
        rows.append({"id": row["id"], "sequence": row["sequence"], "split": row["split"], "infer_ms": ms})
    lat_df = pd.DataFrame(rows)
    lat_df.to_csv(RESULTS_DIR / "rgb_cache_latency.csv", index=False)
    print(
        f"Cached {len(rows)} RGB metric depth predictions "
        f"(p50={lat_df['infer_ms'].median():.1f} ms, p95={np.percentile(lat_df['infer_ms'], 95):.1f} ms)"
    )


def stage_tune_dev(cfg):
    df = pd.read_csv(MANIFEST_PATH, dtype={"id": str})
    dev_df = df[df["split"] == "dev"].reset_index(drop=True)
    K = get_K(cfg)
    densities = [0.005, 0.01, 0.05]
    all_dens = cfg["experiment"]["densities"]
    grid = cfg["experiment"]["dev_tuning_grid"]
    ds = int(grid["downsample"])

    # Precompute aligned inputs and masks on dev split
    precomputed = []
    for _, row in dev_df.iterrows():
        rgb, ref_m, valid_ref = load_rgbd_pair(
            BASE_DIR, row, cfg["camera"]["depth_scale"], cfg["camera"]["valid_min_m"], cfg["camera"]["valid_max_m"]
        )
        z_rgb = np.load(CACHE_DIR / f"{cache_key(row)}.npy")
        masks, eval_mask = generate_nested_masks(valid_ref, all_dens, row["id"], seed=0)
        for d in densities:
            pm = masks[float(d)]
            v_p, u_p = np.nonzero(pm)
            for cond in ["clean", "outlier_10pct"]:
                if cond == "clean":
                    z_src = ref_m
                else:
                    ocfg = cfg["experiment"]["stress_tests"]["outlier_10pct"]
                    z_src = corrupt_outliers(
                        ref_m,
                        pm,
                        rate=ocfg["rate"],
                        low_mult=ocfg["low_mult"],
                        high_mult=ocfg["high_mult"],
                        clip_min=ocfg["clip_min_m"],
                        clip_max=ocfg["clip_max_m"],
                        frame_id=row["id"],
                        seed=0,
                        density=d,
                    )
                z_s = z_src[v_p, u_p]
                z_align, _ = ransac_huber_align(z_rgb, z_s, v_p, u_p, seed=0)
                r_obs = z_s - z_align[v_p, u_p]
                precomputed.append((rgb, ref_m, eval_mask, z_align, v_p, u_p, r_obs, cond, d))

    combos = list(itertools.product(grid["lambda_reg"], grid["sigma_rgb"], grid["sigma_z"], grid["k_mad"]))
    tune_rows = []
    best_score = np.inf
    best_params = None

    for lam, s_rgb, s_z, k_mad in combos:
        clean_rels, out_rels = [], []
        for rgb, ref_m, eval_mask, z_align, v_p, u_p, r_obs, cond, _ in precomputed:
            inlier = mad_inliers(r_obs, k_mad=float(k_mad))
            z_pred = solve_residual_grid(
                rgb, z_align, v_p[inlier], u_p[inlier], r_obs[inlier],
                ds=ds, lambda_reg=float(lam), sigma_rgb=float(s_rgb), sigma_z=float(s_z), edge_guided=True,
            )
            valid = eval_mask & np.isfinite(z_pred) & (z_pred > 0)
            rel = float(np.mean(np.abs(z_pred[valid] - ref_m[valid]) / ref_m[valid]))
            if cond == "clean":
                clean_rels.append(rel)
            else:
                out_rels.append(rel)
        m_clean = float(np.mean(clean_rels))
        m_out = float(np.mean(out_rels))
        score = 0.5 * (m_clean + m_out)
        tune_rows.append(
            {
                "lambda_reg": lam,
                "sigma_rgb": s_rgb,
                "sigma_z": s_z,
                "k_mad": k_mad,
                "downsample": ds,
                "dev_abs_rel_clean": m_clean,
                "dev_abs_rel_outlier": m_out,
                "dev_score": score,
            }
        )
        if score < best_score:
            best_score = score
            best_params = {
                "lambda_reg": float(lam),
                "sigma_rgb": float(s_rgb),
                "sigma_z": float(s_z),
                "k_mad": float(k_mad),
                "downsample": int(ds),
            }

    tune_df = pd.DataFrame(tune_rows).sort_values("dev_score").reset_index(drop=True)
    tune_df.to_csv(RESULTS_DIR / "dev_tuning.csv", index=False)
    cfg["experiment"]["locked_params"] = best_params
    save_config(cfg)
    print(f"Locked params on dev ({len(combos)} configs): {best_params}, dev_score={best_score:.4f}")
    return best_params


def stage_evaluate(cfg):
    df = pd.read_csv(MANIFEST_PATH, dtype={"id": str})
    K = get_K(cfg)
    T_robot_cam = np.array(cfg["frame_transform"]["T_robot_cam"], dtype=np.float64)
    params = cfg["experiment"]["locked_params"]
    if not params or params.get("lambda_reg") is None:
        raise RuntimeError("locked_params not set; run tune_dev first.")

    all_dens = [float(d) for d in cfg["experiment"]["densities"]]
    seeds = [int(s) for s in cfg["experiment"]["seeds"]]
    ocfg = cfg["experiment"]["stress_tests"]["outlier_10pct"]
    ncfg = cfg["experiment"]["stress_tests"]["noise_5cm"]

    suite = [
        ("test", "clean", all_dens, ["rgb_only", "depth_only_linear", "c_fusion_full", "c_ols_global", "c_robust_global", "c_unguided_local"]),
        ("test", "outlier_10pct", all_dens, ["depth_only_linear", "c_fusion_full", "c_ols_global", "c_robust_global", "c_unguided_local"]),
        ("test", "noise_5cm", [0.01, 0.05, 0.10], ["depth_only_linear", "c_fusion_full", "c_robust_global"]),
        ("test_desk", "clean", all_dens, ["rgb_only", "depth_only_linear", "c_fusion_full", "c_robust_global"]),
        ("test_desk", "outlier_10pct", [0.01, 0.05, 0.10], ["depth_only_linear", "c_fusion_full", "c_ols_global"]),
    ]

    records = []
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    saved_sample_seqs = set()

    for split_name, cond, dens_list, methods in suite:
        sub_df = df[df["split"] == split_name].reset_index(drop=True)
        for f_idx, row in sub_df.iterrows():
            rgb, ref_m, valid_ref = load_rgbd_pair(
                BASE_DIR, row, cfg["camera"]["depth_scale"], cfg["camera"]["valid_min_m"], cfg["camera"]["valid_max_m"]
            )
            z_rgb = np.load(CACHE_DIR / f"{cache_key(row)}.npy")
            for seed in seeds:
                masks, eval_mask = generate_nested_masks(valid_ref, all_dens, row["id"], seed=seed)
                # Compute RGB-only once per (frame, seed) if needed
                rgb_metrics_cached = None
                if "rgb_only" in methods:
                    rgb_metrics_cached = compute_metrics(z_rgb, ref_m, eval_mask, K)

                for d in dens_list:
                    pm = masks[float(d)]
                    if cond == "clean":
                        z_src = ref_m
                    elif cond == "outlier_10pct":
                        z_src = corrupt_outliers(
                            ref_m, pm, rate=ocfg["rate"], low_mult=ocfg["low_mult"],
                            high_mult=ocfg["high_mult"], clip_min=ocfg["clip_min_m"],
                            clip_max=ocfg["clip_max_m"], frame_id=row["id"], seed=seed, density=d,
                        )
                    elif cond == "noise_5cm":
                        z_src = corrupt_gaussian(
                            ref_m, pm, sigma_m=ncfg["sigma_m"], clip_min=ncfg["clip_min_m"],
                            clip_max=ncfg["clip_max_m"], frame_id=row["id"], seed=seed, density=d,
                        )
                    else:
                        raise ValueError(cond)

                    for m in methods:
                        t0 = time.perf_counter()
                        hull_cov = 1.0
                        if m == "rgb_only":
                            met = dict(rgb_metrics_cached)
                            post_ms = 0.0
                        elif m == "depth_only_linear":
                            z_pred, hull_cov = depth_only_linear(z_src, pm, eval_mask)
                            post_ms = (time.perf_counter() - t0) * 1000.0
                            met = compute_metrics(z_pred, ref_m, eval_mask, K)
                        else:
                            z_pred = run_fusion_variant(m, rgb, z_rgb, z_src, pm, params, seed=seed)
                            post_ms = (time.perf_counter() - t0) * 1000.0
                            met = compute_metrics(z_pred, ref_m, eval_mask, K)

                        records.append(
                            {
                                "frame_id": row["id"],
                                "sequence": row["sequence"],
                                "split": split_name,
                                "condition": cond,
                                "density": float(d),
                                "seed": seed,
                                "method": m,
                                "abs_rel": met["abs_rel"],
                                "rmse_m": met["rmse_m"],
                                "delta1": met["delta1"],
                                "coverage": met["coverage"],
                                "hull_coverage": float(hull_cov),
                                "xyz_median_m": met["xyz_median_m"],
                                "xyz_p95_m": met["xyz_p95_m"],
                                "valid_pixels": met["valid_pixels"],
                                "eval_pixels": met["eval_pixels"],
                                "prompt_pixels": int(pm.sum()),
                                "post_ms": float(post_ms),
                                "status": "ok" if np.isfinite(met["abs_rel"]) else "invalid",
                            }
                        )

                        # Save raw .npy predictions for one sample frame per sequence at clean 1% seed 0
                        if (
                            cond == "clean"
                            and abs(d - 0.01) < 1e-6
                            and seed == 0
                            and f_idx == 4
                            and row["sequence"] not in saved_sample_seqs
                            and m in ("rgb_only", "depth_only_linear", "c_fusion_full")
                        ):
                            tag = f"{row['sequence']}_{row['id']}"
                            if m == "rgb_only":
                                np.save(PRED_DIR / f"{tag}_ref.npy", ref_m.astype(np.float32))
                                np.save(PRED_DIR / f"{tag}_eval_mask.npy", eval_mask)
                                np.save(PRED_DIR / f"{tag}_prompt_1pct.npy", pm)
                                np.save(PRED_DIR / f"{tag}_rgb_only.npy", z_rgb.astype(np.float32))
                            elif m == "depth_only_linear":
                                np.save(PRED_DIR / f"{tag}_depth_only_linear.npy", z_pred.astype(np.float32))
                            elif m == "c_fusion_full":
                                np.save(PRED_DIR / f"{tag}_c_fusion_full.npy", z_pred.astype(np.float32))
                                pts_cam, _ = xyz_from_depth(z_pred, K, eval_mask)
                                pts_rob = transform_xyz(pts_cam, T_robot_cam)
                                np.save(PRED_DIR / f"{tag}_c_fusion_xyz_robot.npy", pts_rob.astype(np.float32))
                    if cond == "clean" and abs(d - 0.01) < 1e-6 and seed == 0 and f_idx == 4:
                        saved_sample_seqs.add(row["sequence"])

        print(f"Finished suite ({split_name}, {cond})")

    met_df = pd.DataFrame(records)
    met_df.to_csv(RESULTS_DIR / "metrics.csv", index=False)

    # Aggregate across frames first per (split, condition, density, method, seed), then mean ± std across seeds
    seed_df = (
        met_df.groupby(["sequence", "split", "condition", "density", "method", "seed"], as_index=False)
        .agg(
            n_frames=("frame_id", "nunique"),
            eval_pixels_total=("eval_pixels", "sum"),
            valid_pixels_total=("valid_pixels", "sum"),
            abs_rel=("abs_rel", "mean"),
            rmse_m=("rmse_m", "mean"),
            delta1=("delta1", "mean"),
            coverage=("coverage", "mean"),
            hull_coverage=("hull_coverage", "mean"),
            xyz_median_m=("xyz_median_m", "mean"),
            xyz_p95_m=("xyz_p95_m", "mean"),
        )
    )
    sum_df = (
        seed_df.groupby(["sequence", "split", "condition", "density", "method"], as_index=False)
        .agg(
            n_frames=("n_frames", "first"),
            n_seeds=("seed", "nunique"),
            eval_pixels_mean=("eval_pixels_total", "mean"),
            abs_rel_mean=("abs_rel", "mean"),
            abs_rel_std=("abs_rel", "std"),
            rmse_mean=("rmse_m", "mean"),
            rmse_std=("rmse_m", "std"),
            delta1_mean=("delta1", "mean"),
            delta1_std=("delta1", "std"),
            coverage_mean=("coverage", "mean"),
            hull_coverage_mean=("hull_coverage", "mean"),
            xyz_median_mean=("xyz_median_m", "mean"),
            xyz_p95_mean=("xyz_p95_m", "mean"),
            xyz_p95_std=("xyz_p95_m", "std"),
        )
    )
    sum_df.to_csv(RESULTS_DIR / "summary.csv", index=False)

    abl_methods = ["c_ols_global", "c_robust_global", "c_unguided_local", "c_fusion_full"]
    abl_df = sum_df[
        (sum_df["split"] == "test")
        & (sum_df["method"].isin(abl_methods))
        & (sum_df["density"].isin([0.002, 0.01, 0.10]))
        & (sum_df["condition"].isin(["clean", "outlier_10pct"]))
    ].copy()
    abl_df.to_csv(RESULTS_DIR / "ablation.csv", index=False)
    print(f"Saved metrics.csv ({len(met_df)} rows), summary.csv ({len(sum_df)} rows), ablation.csv ({len(abl_df)} rows)")


def stage_latency(cfg):
    df = pd.read_csv(MANIFEST_PATH, dtype={"id": str})
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    params = cfg["experiment"]["locked_params"]
    all_dens = [float(d) for d in cfg["experiment"]["densities"]]

    est = MetricDepth(
        device=cfg["model"]["device"],
        size=int(cfg["model"]["input_size"]),
        local_files_only=True,
    )
    proc = psutil.Process(os.getpid())
    peak_rss = proc.memory_info().rss / (1024 * 1024)

    # Warm-up 5 passes
    rgb0, ref0, valid0 = load_rgbd_pair(
        BASE_DIR, test_df.iloc[0], cfg["camera"]["depth_scale"], cfg["camera"]["valid_min_m"], cfg["camera"]["valid_max_m"]
    )
    masks0, eval0 = generate_nested_masks(valid0, all_dens, test_df.iloc[0]["id"], seed=0)
    for _ in range(5):
        z0 = est.predict(rgb0)
        _ = run_fusion_variant("c_fusion_full", rgb0, z0, ref0, masks0[0.01], params, seed=0)

    configs = [
        ("rgb_only", None),
        ("depth_only_linear", 0.01),
        ("depth_only_linear", 0.10),
        ("c_fusion_post", 0.01),
        ("c_fusion_e2e", 0.01),
        ("c_fusion_e2e", 0.10),
    ]
    rows = []
    for name, dens in configs:
        times = []
        for _, row in test_df.iterrows():
            rgb, ref_m, valid_ref = load_rgbd_pair(
                BASE_DIR, row, cfg["camera"]["depth_scale"], cfg["camera"]["valid_min_m"], cfg["camera"]["valid_max_m"]
            )
            masks, eval_mask = generate_nested_masks(valid_ref, all_dens, row["id"], seed=0)
            if name == "c_fusion_post":
                z_rgb = np.load(CACHE_DIR / f"{cache_key(row)}.npy")
            t0 = time.perf_counter()
            if name == "rgb_only":
                _ = est.predict(rgb)
            elif name == "depth_only_linear":
                _ = depth_only_linear(ref_m, masks[dens], eval_mask)
            elif name == "c_fusion_post":
                _ = run_fusion_variant("c_fusion_full", rgb, z_rgb, ref_m, masks[dens], params, seed=0)
            elif name == "c_fusion_e2e":
                z_rgb = est.predict(rgb)
                _ = run_fusion_variant("c_fusion_full", rgb, z_rgb, ref_m, masks[dens], params, seed=0)
            times.append((time.perf_counter() - t0) * 1000.0)
            peak_rss = max(peak_rss, proc.memory_info().rss / (1024 * 1024))
        rows.append(
            {
                "pipeline": name,
                "density": dens if dens is not None else 0.0,
                "n_frames": len(times),
                "p50_ms": float(np.percentile(times, 50)),
                "p95_ms": float(np.percentile(times, 95)),
                "mean_ms": float(np.mean(times)),
                "peak_rss_mb": float(peak_rss),
                "device": cfg["model"]["device"],
                "input_size": int(cfg["model"]["input_size"]),
            }
        )
    lat_df = pd.DataFrame(rows)
    lat_df.to_csv(RESULTS_DIR / "latency.csv", index=False)
    print(lat_df.to_string(index=False))


def stage_boundary_3d(cfg):
    df = pd.read_csv(MANIFEST_PATH, dtype={"id": str})
    row = df[df["split"] == "test"].reset_index(drop=True).iloc[4]
    tag = f"{row['sequence']}_{row['id']}"
    K = get_K(cfg)
    T_robot_cam = np.array(cfg["frame_transform"]["T_robot_cam"], dtype=np.float64)

    ref_m = np.load(PRED_DIR / f"{tag}_ref.npy")
    eval_mask = np.load(PRED_DIR / f"{tag}_eval_mask.npy")
    z_a = np.load(PRED_DIR / f"{tag}_rgb_only.npy")
    z_b = np.load(PRED_DIR / f"{tag}_depth_only_linear.npy")
    z_c = np.load(PRED_DIR / f"{tag}_c_fusion_full.npy")

    valid_ref = np.isfinite(ref_m) & (ref_m > cfg["camera"]["valid_min_m"]) & (ref_m <= cfg["camera"]["valid_max_m"])
    # Detect depth discontinuity edges where all 4 neighbors are valid
    ref_clean = np.where(valid_ref, ref_m, np.nan)
    gx = np.abs(ref_clean[:, 2:] - ref_clean[:, :-2])
    gy = np.abs(ref_clean[2:, :] - ref_clean[:-2, :])
    edge = np.zeros_like(valid_ref)
    edge[:, 1:-1] |= np.isfinite(gx) & (gx > 0.25)
    edge[1:-1, :] |= np.isfinite(gy) & (gy > 0.25)
    edge_band = cv2.dilate(edge.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
    edge_eval = edge_band & eval_mask

    edge_metrics = {}
    for name, pred in [("rgb_only", z_a), ("depth_only_linear", z_b), ("c_fusion_full", z_c)]:
        edge_metrics[name] = compute_metrics(pred, ref_m, edge_eval, K)

    # Pick strongest horizontal step with valid foreground/background windows
    h, w = ref_m.shape
    best_step = 0.0
    best_loc = (h // 2, w // 2)
    for v in range(60, h - 60, 4):
        for u in range(80, w - 80, 4):
            left = ref_m[v - 12 : v + 13, u - 35 : u - 10]
            right = ref_m[v - 12 : v + 13, u + 10 : u + 35]
            ml = valid_ref[v - 12 : v + 13, u - 35 : u - 10]
            mr = valid_ref[v - 12 : v + 13, u + 10 : u + 35]
            if ml.mean() > 0.8 and mr.mean() > 0.8:
                dl = float(np.median(left[ml]))
                dr = float(np.median(right[mr]))
                step = abs(dr - dl)
                if step > best_step:
                    best_step = step
                    best_loc = (v, u)

    v0, u0 = best_loc
    mask_l = np.zeros_like(valid_ref)
    mask_r = np.zeros_like(valid_ref)
    mask_l[v0 - 12 : v0 + 13, u0 - 35 : u0 - 10] = valid_ref[v0 - 12 : v0 + 13, u0 - 35 : u0 - 10]
    mask_r[v0 - 12 : v0 + 13, u0 + 10 : u0 + 35] = valid_ref[v0 - 12 : v0 + 13, u0 + 10 : u0 + 35]

    region_dists = {}
    for name, pred in [("reference", ref_m), ("rgb_only", z_a), ("depth_only_linear", z_b), ("c_fusion_full", z_c)]:
        p_l_cam, _ = xyz_from_depth(pred, K, mask_l)
        p_r_cam, _ = xyz_from_depth(pred, K, mask_r)
        c_l_cam = p_l_cam.mean(axis=0)
        c_r_cam = p_r_cam.mean(axis=0)
        dist_cam = float(np.linalg.norm(c_l_cam - c_r_cam))

        c_l_rob = transform_xyz(p_l_cam, T_robot_cam).mean(axis=0)
        c_r_rob = transform_xyz(p_r_cam, T_robot_cam).mean(axis=0)
        dist_rob = float(np.linalg.norm(c_l_rob - c_r_rob))
        region_dists[name] = {
            "left_depth_m": float(c_l_cam[2]),
            "right_depth_m": float(c_r_cam[2]),
            "dist_camera_m": dist_cam,
            "dist_robot_m": dist_rob,
            "transform_invariance_err_m": float(abs(dist_cam - dist_rob)),
        }

    u_slice = np.arange(max(0, u0 - 80), min(w, u0 + 80))
    profile = {
        "v0": int(v0),
        "u0": int(u0),
        "u": u_slice.tolist(),
        "ref": [float(x) if valid_ref[v0, u] else None for u, x in zip(u_slice, ref_m[v0, u_slice])],
        "rgb_only": [float(x) for x in z_a[v0, u_slice]],
        "depth_only_linear": [float(x) for x in z_b[v0, u_slice]],
        "c_fusion_full": [float(x) for x in z_c[v0, u_slice]],
    }

    out = {
        "frame_tag": tag,
        "edge_eval_pixels": int(edge_eval.sum()),
        "edge_metrics": edge_metrics,
        "region_pair_v0_u0": [int(v0), int(u0)],
        "region_distances": region_dists,
        "profile_1d": profile,
    }
    with open(RESULTS_DIR / "boundary_and_3d.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"Boundary 3D saved for {tag} (edge pixels={edge_eval.sum()}, step={best_step:.2f}m)")


def stage_plot(cfg):
    sum_df = pd.read_csv(RESULTS_DIR / "summary.csv")
    met_df = pd.read_csv(RESULTS_DIR / "metrics.csv", dtype={"frame_id": str})
    man_df = pd.read_csv(MANIFEST_PATH, dtype={"id": str})
    with open(RESULTS_DIR / "boundary_and_3d.json", "r", encoding="utf-8") as f:
        b3d = json.load(f)

    K = get_K(cfg)
    T_robot_cam = np.array(cfg["frame_transform"]["T_robot_cam"], dtype=np.float64)

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

    # 1. comparison.png
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
    panels = [
        ("test", "clean", "freiburg1_xyz · Clean (16 test frames × 3 seeds)"),
        ("test", "outlier_10pct", "freiburg1_xyz · 10% Prompt Outliers"),
        ("test_desk", "clean", "freiburg1_desk · Unseen Sequence (Clean)"),
    ]
    styles = {
        "rgb_only": ("A: RGB-only (Metric Small)", "#4c72b0", "--", "s"),
        "depth_only_linear": ("B: Linear + NN", "#dd8452", "-.", "^"),
        "c_ols_global": ("C0: OLS Global", "#937860", ":", "v"),
        "c_robust_global": ("C1: Robust Global", "#8172b3", ":", "d"),
        "c_fusion_full": ("C: Fusion Full (Ours)", "#2ca02c", "-", "o"),
    }
    for ax, (sp, cond, title) in zip(axes, panels):
        sub = sum_df[(sum_df["split"] == sp) & (sum_df["condition"] == cond)]
        rgb_row = sub[sub["method"] == "rgb_only"]
        if rgb_row.empty:
            rgb_row = sum_df[(sum_df["split"] == sp) & (sum_df["condition"] == "clean") & (sum_df["method"] == "rgb_only")]
        for m, (lbl, col, ls, mk) in styles.items():
            if m == "rgb_only":
                continue
            mdf = sub[sub["method"] == m].sort_values("density")
            if mdf.empty:
                continue
            x = mdf["density"].to_numpy() * 100.0
            y = mdf["abs_rel_mean"].to_numpy()
            yerr = mdf["abs_rel_std"].fillna(0.0).to_numpy()
            ax.errorbar(x, y, yerr=yerr, label=lbl, color=col, linestyle=ls, marker=mk, linewidth=2, capsize=3)
        ax.axhline(cfg["targets"]["abs_rel_max"], color="#c44e52", linestyle="--", linewidth=1.2, label="Target AbsRel ≤ 0.10")
        if not rgb_row.empty:
            rgb_val = float(rgb_row["abs_rel_mean"].iloc[0])
            ax.text(
                0.98, 0.96, f"↑ A: RGB-only = {rgb_val:.3f} (off-scale)",
                transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
                color="#4c72b0", bbox=dict(boxstyle="round,pad=0.25", fc="#f0f4fa", ec="#4c72b0", lw=0.8),
            )
        ax.set_xscale("log")
        ax.set_xticks([0.2, 0.5, 1.0, 5.0, 10.0])
        ax.set_xticklabels(["0.2%", "0.5%", "1%", "5%", "10%"])
        ax.set_xlabel("Prompt density (% of valid pixels)")
        ax.set_title(title, fontsize=10.5)
        ax.set_ylim(0.0, 0.135)
    axes[0].set_ylabel("AbsRel ↓ (lower is better)")
    # Collect unique legend handles across all panels
    seen = {}
    for ax in axes:
        h, l = ax.get_legend_handles_labels()
        for hi, li in zip(h, l):
            if li not in seen:
                seen[li] = hi
    fig.legend(seen.values(), seen.keys(), loc="lower center", ncol=3, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Depth Completion: AbsRel vs. Sparse Prompt Density", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0.12, 1, 0.94])
    fig.savefig(RESULTS_DIR / "comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    # 2. qualitative_depth.png
    tag = b3d["frame_tag"]
    seq_name, fid = tag.rsplit("_", 1)
    row = man_df[(man_df["sequence"] == seq_name) & (man_df["id"] == fid)].iloc[0]
    rgb, ref_m, valid_ref = load_rgbd_pair(
        BASE_DIR, row, cfg["camera"]["depth_scale"], cfg["camera"]["valid_min_m"], cfg["camera"]["valid_max_m"]
    )
    pm = np.load(PRED_DIR / f"{tag}_prompt_1pct.npy")
    z_a = np.load(PRED_DIR / f"{tag}_rgb_only.npy")
    z_b = np.load(PRED_DIR / f"{tag}_depth_only_linear.npy")
    z_c = np.load(PRED_DIR / f"{tag}_c_fusion_full.npy")

    vmin = float(np.percentile(ref_m[valid_ref], 2))
    vmax = float(np.percentile(ref_m[valid_ref], 98))
    ref_vis = np.where(valid_ref, ref_m, np.nan)
    cmap_d = plt.get_cmap("viridis").copy()
    cmap_d.set_bad(color="#202020")

    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    # RGB + sparse prompts
    rgb_pts = rgb.copy()
    vp, up = np.nonzero(pm)
    for y_p, x_p in zip(vp[::2], up[::2]):
        cv2.circle(rgb_pts, (int(x_p), int(y_p)), 1, (255, 60, 60), -1)
    axes[0, 0].imshow(rgb_pts)
    axes[0, 0].set_title(f"RGB + 1% prompts ({pm.sum()} pts)")

    im_d = axes[0, 1].imshow(ref_vis, cmap=cmap_d, vmin=vmin, vmax=vmax)
    axes[0, 1].set_title("Kinect Reference Depth (m)")
    axes[0, 2].imshow(z_a, cmap=cmap_d, vmin=vmin, vmax=vmax)
    axes[0, 2].set_title("A: RGB-only (Metric Small)")
    axes[0, 3].imshow(z_c, cmap=cmap_d, vmin=vmin, vmax=vmax)
    axes[0, 3].set_title("C: Fusion Full (Ours, 1%)")
    axes[1, 0].imshow(z_b, cmap=cmap_d, vmin=vmin, vmax=vmax)
    axes[1, 0].set_title("B: Linear + NN (1%)")

    eval_mask = np.load(PRED_DIR / f"{tag}_eval_mask.npy")
    cmap_e = plt.get_cmap("magma").copy()
    cmap_e.set_bad(color="#202020")
    for ax, pred, name in [
        (axes[1, 1], z_a, "Error |A - Ref| (m)"),
        (axes[1, 2], z_b, "Error |B - Ref| (m)"),
        (axes[1, 3], z_c, "Error |C - Ref| (m)"),
    ]:
        err = np.where(valid_ref, np.abs(pred - ref_m), np.nan)
        im_e = ax.imshow(err, cmap=cmap_e, vmin=0.0, vmax=0.45)
        med_e = float(np.median(np.abs(pred[eval_mask] - ref_m[eval_mask])))
        ax.set_title(f"{name}\nmed={med_e:.3f}m")

    for ax in axes.ravel():
        ax.axis("off")

    cbar1 = fig.colorbar(im_d, ax=axes[0, 1:], fraction=0.02, pad=0.02)
    cbar1.set_label("Depth (m)")
    cbar2 = fig.colorbar(im_e, ax=axes[1, 1:], fraction=0.02, pad=0.02)
    cbar2.set_label("Abs Error (m)")
    fig.suptitle(f"Qualitative Depth & Error Maps ({seq_name}, frame {fid}, 1% density)", fontsize=12.5, fontweight="bold")
    fig.savefig(RESULTS_DIR / "qualitative_depth.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 3. pointcloud_3d.png (robot_ego frame via T_robot_cam + 1D boundary profile)
    fig = plt.figure(figsize=(16, 7.6))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.35, 1.0], hspace=0.35, wspace=0.18)
    clouds = [
        ("Reference (Kinect proxy)", ref_m, valid_ref),
        ("A: RGB-only", z_a, valid_ref),
        ("B: Linear + NN (1%)", z_b, valid_ref),
        ("C: Fusion Full (1%)", z_c, valid_ref),
    ]
    roi = (0.4, 2.8, -1.1, 1.1, 0.5, 2.0)  # X_fwd, Y_left, Z_up
    sc_ref = None
    for idx, (title, depth_arr, m_vis) in enumerate(clouds):
        ax3 = fig.add_subplot(gs[0, idx], projection="3d")
        pts_cam, _ = xyz_from_depth(depth_arr, K, m_vis)
        pts_cam = pts_cam[::12]
        pts_rob = transform_xyz(pts_cam, T_robot_cam)
        keep = (
            (pts_rob[:, 0] >= roi[0]) & (pts_rob[:, 0] <= roi[1])
            & (pts_rob[:, 1] >= roi[2]) & (pts_rob[:, 1] <= roi[3])
            & (pts_rob[:, 2] >= roi[4]) & (pts_rob[:, 2] <= roi[5])
        )
        pr = pts_rob[keep]
        sc = ax3.scatter(pr[:, 0], pr[:, 1], pr[:, 2], c=pr[:, 0], cmap="viridis", vmin=0.5, vmax=2.6, s=1.2, alpha=0.8)
        if sc_ref is None:
            sc_ref = sc
        ax3.set_xlim(roi[0], roi[1])
        ax3.set_ylim(roi[2], roi[3])
        ax3.set_zlim(roi[4], roi[5])
        ax3.set_xlabel("X fwd (m)", fontsize=8)
        ax3.set_ylabel("Y left (m)", fontsize=8)
        ax3.set_zlabel("Z up (m)", fontsize=8)
        ax3.view_init(elev=22, azim=-128)
        ax3.set_title(title, fontsize=10)

    cax = fig.add_axes([0.92, 0.48, 0.012, 0.36])
    cb = fig.colorbar(sc_ref, cax=cax)
    cb.set_label("Robot X_fwd (m)")

    ax_prof = fig.add_subplot(gs[1, :])
    prof = b3d["profile_1d"]
    u_arr = np.array(prof["u"])
    ref_prof = np.array([np.nan if v is None else v for v in prof["ref"]])
    ax_prof.plot(u_arr, ref_prof, "k-", linewidth=2.4, label="Reference")
    ax_prof.plot(u_arr, prof["rgb_only"], "--", color="#4c72b0", linewidth=1.8, label="A: RGB-only")
    ax_prof.plot(u_arr, prof["depth_only_linear"], "-.", color="#dd8452", linewidth=1.8, label="B: Linear+NN")
    ax_prof.plot(u_arr, prof["c_fusion_full"], "-", color="#2ca02c", linewidth=2.0, label="C: Fusion Full")
    ax_prof.axvline(prof["u0"], color="#c44e52", linestyle=":", linewidth=1.2, label=f"Boundary u={prof['u0']}")
    ax_prof.set_xlabel(f"Pixel column u along row v={prof['v0']}")
    ax_prof.set_ylabel("Depth Z_cam (m)")
    ax_prof.set_title("1D Depth Profile Across Sharp Object Boundary (1% density)", fontsize=10.5)
    ax_prof.legend(ncol=5, loc="lower left", fontsize=8.8, frameon=True)
    fig.suptitle(f"3D Point Clouds in robot_ego Frame (T_robot_cam, h=1.25m) & Boundary Slice ({tag})", fontsize=12, fontweight="bold")
    fig.savefig(RESULTS_DIR / "pointcloud_3d.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # 4. failure_cases.png
    # Pick Case 1: worst clean 1% c_fusion_full frame on freiburg1_desk
    sub_desk = met_df[(met_df["split"] == "test_desk") & (met_df["condition"] == "clean") & (met_df["density"] == 0.01) & (met_df["method"] == "c_fusion_full") & (met_df["seed"] == 0)]
    worst_desk = sub_desk.sort_values("abs_rel", ascending=False).iloc[0]
    # Pick Case 2: worst clean 0.2% c_fusion_full frame on freiburg1_xyz
    sub_xyz = met_df[(met_df["split"] == "test") & (met_df["condition"] == "clean") & (met_df["density"] == 0.002) & (met_df["method"] == "c_fusion_full") & (met_df["seed"] == 0)]
    worst_xyz = sub_xyz.sort_values("abs_rel", ascending=False).iloc[0]

    params = cfg["experiment"]["locked_params"]
    all_dens = [float(d) for d in cfg["experiment"]["densities"]]

    fig, axes = plt.subplots(2, 4, figsize=(16.8, 7.6), gridspec_kw={"wspace": 0.14, "hspace": 0.25})
    for r_i, (wrow, label_tag) in enumerate([
        (worst_desk, "Case 1: Unseen Desk (1% clean, occlusion/edge)"),
        (worst_xyz, "Case 2: Extreme Sparsity (0.2% clean, edge & floor)"),
    ]):
        mrow = man_df[(man_df["sequence"] == wrow["sequence"]) & (man_df["id"] == wrow["frame_id"])].iloc[0]
        rgb_w, ref_w, valid_w = load_rgbd_pair(
            BASE_DIR, mrow, cfg["camera"]["depth_scale"], cfg["camera"]["valid_min_m"], cfg["camera"]["valid_max_m"]
        )
        z_rgb_w = np.load(CACHE_DIR / f"{cache_key(mrow)}.npy")
        masks_w, eval_w = generate_nested_masks(valid_w, all_dens, mrow["id"], seed=0)
        pm_w = masks_w[float(wrow["density"])]
        z_pred_w = run_fusion_variant("c_fusion_full", rgb_w, z_rgb_w, ref_w, pm_w, params, seed=0)
        err_w = np.where(valid_w, np.abs(z_pred_w - ref_w), np.nan)

        # Find 80x80 patch with highest mean error
        err_fill = np.where(eval_w, np.abs(z_pred_w - ref_w), 0.0)
        patch_score = cv2.boxFilter(err_fill.astype(np.float32), -1, (80, 80))
        cy, cx = np.unravel_index(np.argmax(patch_score), patch_score.shape)
        y1, y2 = max(0, cy - 40), min(rgb_w.shape[0], cy + 40)
        x1, x2 = max(0, cx - 40), min(rgb_w.shape[1], cx + 40)

        rgb_box = rgb_w.copy()
        cv2.rectangle(rgb_box, (x1, y1), (x2, y2), (255, 40, 40), 3)
        axes[r_i, 0].imshow(rgb_box)
        axes[r_i, 0].set_title(f"{label_tag}\nframe={wrow['frame_id']}", fontsize=9.2)

        im_fd = axes[r_i, 1].imshow(np.where(valid_w, ref_w, np.nan), cmap=cmap_d, vmin=0.4, vmax=3.5)
        axes[r_i, 1].set_title("Reference Depth (m)", fontsize=9.2)

        axes[r_i, 2].imshow(z_pred_w, cmap=cmap_d, vmin=0.4, vmax=3.5)
        axes[r_i, 2].set_title(f"C Prediction (m)\nAbsRel={wrow['abs_rel']:.3f}, p95={wrow['xyz_p95_m']:.3f}m", fontsize=9.2)

        im_fe = axes[r_i, 3].imshow(err_w, cmap=cmap_e, vmin=0.0, vmax=0.6)
        axes[r_i, 3].add_patch(plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="cyan", linewidth=2))
        axes[r_i, 3].set_title(f"Abs Error (m)\nmax patch x=[{x1},{x2}], y=[{y1},{y2}]", fontsize=9.2)

    for ax in axes.ravel():
        ax.axis("off")
    fig.colorbar(im_fd, ax=axes[:, 1:3], fraction=0.018, pad=0.02, label="Depth (m)")
    fig.colorbar(im_fe, ax=axes[:, 3], fraction=0.032, pad=0.04, label="Abs Error (m)")
    fig.suptitle("Failure Case Analysis (Selected from Worst Test Frames)", fontsize=12.5, fontweight="bold")
    fig.savefig(RESULTS_DIR / "failure_cases.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("Generated comparison.png, qualitative_depth.png, pointcloud_3d.png, failure_cases.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        default="all",
        choices=["prepare", "cache_rgb", "tune_dev", "evaluate", "latency", "boundary_3d", "plot", "all"],
    )
    args = parser.parse_args()
    cfg = load_config()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.stage in ("prepare", "all"):
        stage_prepare()
    if args.stage in ("cache_rgb", "all"):
        stage_cache_rgb(cfg)
    if args.stage in ("tune_dev", "all"):
        stage_tune_dev(cfg)
        cfg = load_config()
    if args.stage in ("evaluate", "all"):
        stage_evaluate(cfg)
    if args.stage in ("latency", "all"):
        stage_latency(cfg)
    if args.stage in ("boundary_3d", "all"):
        stage_boundary_3d(cfg)
    if args.stage in ("plot", "all"):
        stage_plot(cfg)


if __name__ == "__main__":
    main()
