import numpy as np


def xyz_from_depth(depth_m, K, mask=None):
    depth_m = np.asarray(depth_m, dtype=np.float32)
    valid = np.isfinite(depth_m) & (depth_m > 0)
    if mask is not None:
        valid &= mask
    v, u = np.nonzero(valid)
    z = depth_m[v, u]
    x = (u - K[0, 2]) * z / K[0, 0]
    y = (v - K[1, 2]) * z / K[1, 1]
    return np.stack([x, y, z], axis=-1), (v, u)


def transform_xyz(points, T_dst_src):
    # Column-vector convention: p_dst = R @ p_src + t.
    return points @ T_dst_src[:3, :3].T + T_dst_src[:3, 3]


def make_T_robot_cam(cam_height_m=1.25, pitch_deg=0.0):
    """4x4 transform from camera_optical (x-right, y-down, z-fwd) to robot_ego (x-fwd, y-left, z-up)."""
    r_base = np.array(
        [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
        dtype=np.float64,
    )
    theta = np.deg2rad(pitch_deg)
    c, s = np.cos(theta), np.sin(theta)
    # Positive pitch_deg pitches camera downward around camera +x (robot -y).
    r_pitch = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = r_base @ r_pitch
    T[:3, 3] = [0.0, 0.0, float(cam_height_m)]
    return T


def xyz_pair_error(pred_m, ref_m, K, eval_mask):
    """Pixel-paired 3D Euclidean error ||p_hat - p||_2 (m) on valid evaluated pixels."""
    eval_mask = np.asarray(eval_mask, dtype=bool)
    eval_pixels = int(eval_mask.sum())
    valid = eval_mask & np.isfinite(pred_m) & (pred_m > 0) & np.isfinite(ref_m) & (ref_m > 0)
    valid_pixels = int(valid.sum())
    if valid_pixels == 0:
        return {
            "xyz_median_m": np.nan,
            "xyz_p95_m": np.nan,
            "xyz_mean_m": np.nan,
            "valid_pixels": 0,
            "eval_pixels": eval_pixels,
        }
    p_hat, _ = xyz_from_depth(pred_m, K, valid)
    p_ref, _ = xyz_from_depth(ref_m, K, valid)
    err = np.linalg.norm(p_hat - p_ref, axis=1)
    return {
        "xyz_median_m": float(np.median(err)),
        "xyz_p95_m": float(np.percentile(err, 95)),
        "xyz_mean_m": float(np.mean(err)),
        "valid_pixels": valid_pixels,
        "eval_pixels": eval_pixels,
    }


if __name__ == "__main__":
    K = np.array([[2.0, 0.0, 1.0], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0]])
    z = np.zeros((3, 3), np.float32)
    z[1, 2] = 2.0
    p, _ = xyz_from_depth(z, K)
    assert np.allclose(p, [[1.0, 0.0, 2.0]])
    T = np.eye(4)
    T[0, 3] = 0.3
    assert np.allclose(transform_xyz(p, T), [[1.3, 0.0, 2.0]])
    print("Geometry checks passed")

    T_rc = make_T_robot_cam(cam_height_m=1.25, pitch_deg=0.0)
    p_cam = np.array([[0.0, 0.0, 2.0]], dtype=np.float64)
    p_rob = transform_xyz(p_cam, T_rc)
    assert np.allclose(p_rob, [[2.0, 0.0, 1.25]], atol=1e-6)
    p_back = transform_xyz(p_rob, np.linalg.inv(T_rc))
    assert np.max(np.abs(p_back - p_cam)) < 1e-6
    print("T_robot_cam round-trip passed")
