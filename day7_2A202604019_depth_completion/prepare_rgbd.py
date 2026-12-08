import csv
import sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

SEQUENCES = {
    "rgbd_dataset_freiburg1_xyz": {
        "url": "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz",
        "splits": [("dev", "first_third", 8), ("test", "second_half", 16)],
    },
    "rgbd_dataset_freiburg1_desk": {
        "url": "https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz",
        "splits": [("test_desk", "all", 16)],
    },
}


def read_index(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        t, rel = line.split()[:2]
        rows.append((float(t), rel))
    return rows


def match_pairs(seq_root: Path):
    rgb = read_index(seq_root / "rgb.txt")
    dep = read_index(seq_root / "depth.txt")
    candidates = sorted(
        (abs(t - s), i, j)
        for i, (t, _) in enumerate(rgb)
        for j, (s, _) in enumerate(dep)
        if abs(t - s) <= 0.020
    )
    used_rgb, used_dep, pairs = set(), set(), []
    for dt, i, j in candidates:
        if i in used_rgb or j in used_dep:
            continue
        used_rgb.add(i)
        used_dep.add(j)
        pairs.append((rgb[i][0], rgb[i][1], dep[j][1], dt))
    pairs.sort()
    assert len(pairs) >= 40, f"Not enough synchronized pairs in {seq_root}"
    return pairs


def build_manifest(data_dir: Path | None = None, out_csv: Path | None = None):
    data_dir = (data_dir or BASE_DIR / "data").resolve()
    out_csv = out_csv or BASE_DIR / "manifest.csv"
    rows = []
    for seq_name, meta in SEQUENCES.items():
        seq_root = data_dir / seq_name
        if not seq_root.exists():
            raise FileNotFoundError(f"Missing extracted TUM sequence: {seq_root}")
        pairs = match_pairs(seq_root)
        groups = {
            "first_third": pairs[: len(pairs) // 3],
            "second_half": pairs[len(pairs) // 2 :],
            "all": pairs,
        }
        for split_name, group_key, count in meta["splits"]:
            grp = groups[group_key]
            for k in np.linspace(0, len(grp) - 1, count, dtype=int):
                t, rgb_file, depth_file, dt = grp[k]
                rgb_rel = (seq_root / rgb_file).relative_to(BASE_DIR).as_posix()
                dep_rel = (seq_root / depth_file).relative_to(BASE_DIR).as_posix()
                rows.append(
                    [
                        f"{t:.6f}",
                        seq_name,
                        split_name,
                        rgb_rel,
                        dep_rel,
                        f"{dt * 1000:.3f}",
                        meta["url"],
                    ]
                )

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "sequence", "split", "rgb", "depth", "gap_ms", "source_url"])
        w.writerows(rows)

    df = pd.read_csv(out_csv, dtype={"id": str})
    dev_ids = set(df.loc[df["split"] == "dev", "id"])
    test_ids = set(df.loc[df["split"].isin(["test", "test_desk"]), "id"])
    assert len(dev_ids & test_ids) == 0, "Overlap between dev and test IDs!"
    smoke_check(df)
    print(f"Saved {len(rows)} pairs to {out_csv}")
    return df


def smoke_check(df: pd.DataFrame):
    for split_name in df["split"].unique():
        row = df.loc[df["split"] == split_name].iloc[0]
        rgb = cv2.imread(str(BASE_DIR / row["rgb"]))
        raw = cv2.imread(str(BASE_DIR / row["depth"]), cv2.IMREAD_UNCHANGED)
        assert rgb is not None and raw is not None and raw.ndim == 2
        assert rgb.shape == (480, 640, 3) and raw.dtype == np.uint16
        ref_m = raw.astype(np.float32) / 5000.0
        valid = (ref_m > 0.3) & (ref_m <= 5.0) & np.isfinite(ref_m)
        assert valid.mean() > 0.2
        print(f"Smoke [{split_name}] id={row['id']} shape={rgb.shape} dtype={raw.dtype} valid={valid.mean():.3f}")


if __name__ == "__main__":
    data_arg = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    build_manifest(data_arg)
