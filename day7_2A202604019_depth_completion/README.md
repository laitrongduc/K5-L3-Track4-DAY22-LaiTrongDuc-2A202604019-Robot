# Day 07 · Đề tài 01: Depth Completion (`2A202604019`)

**Bài toán:** Kết hợp ảnh RGB đơn (`Depth-Anything-V2-Metric-Indoor-Small-hf`, đầu vào `280×280` trên CPU) với điểm đo độ sâu thưa để khôi phục bản đồ độ sâu dày theo mét và đám mây điểm 3D trong khung tọa độ robot (`robot_ego`).

---

## 1. Câu hỏi nghiên cứu

Một mô hình metric depth đơn ảnh thường gặp sai lệch thang đo (scale/shift) khi sang camera thật, trong khi nội suy thuần từ các điểm đo thưa lại dễ suy giảm khi mật độ rất thấp hoặc có điểm nhiễu/outlier.

- **Giả thuyết đã chốt trước:** Ở cùng mật độ điểm đo thưa (0,2%–10%), phương pháp hợp nhất **C** (căn chỉnh affine bền vững RANSAC+Huber + lọc outlier theo MAD + lan truyền phần dư nhận biết biên RGB/depth) đạt `AbsRel` và sai số 3D Euclidean (`XYZ`) thấp hơn cả **A** (RGB-only) và **B** (nội suy tuyến tính + nearest fallback), suy giảm chậm hơn khi giảm mật độ xuống 0,2% và giữ ổn định khi 10% điểm đo bị outlier.
- **Metric chính:** `AbsRel ↓` trên tập pixel đánh giá chung `eval_mask` (pixel hợp lệ nằm ngoài hợp của tất cả mask prompt đến 10%).
- **Metric phụ:** `RMSE (m) ↓`, `δ1 ↑`, `Coverage ↑`, `XYZ median / p95 (m) ↓`, và độ trễ `p50 / p95 (ms/frame)`.
- **Điều kiện thành công chốt trước trên dev:** `AbsRel ≤ 0.10`, `δ1 ≥ 0.85`, `Coverage ≥ 0.99`.

---

## 2. Thiết kế thí nghiệm

### Dữ liệu & tách tập không rò rỉ
- **Bộ A chính (`rgbd_dataset_freiburg1_xyz`):** 8 khung `dev` lấy từ `1/3` đầu chuỗi thời gian; 16 khung `test` lấy từ `1/2` sau chuỗi thời gian (có khoảng đệm thời gian, 0 khung trùng ID).
- **Bộ A mở rộng tổng quát hóa (`rgbd_dataset_freiburg1_desk`):** 16 khung `test_desk` chưa từng dùng khi chọn tham số.
- **Quy ước đơn vị & proxy:** Ảnh RGB `640×480`, depth PNG 16-bit chia `5000.0` ra mét, vùng hợp lệ `(0.3, 5.0]` m, tham số nội tại ROS xấp xỉ cho ảnh đã đăng ký (`fx=fy=525.0`, `cx=319.5`, `cy=239.5`). Độ sâu Kinect gốc được coi là **reference/proxy**, không phải nhãn 3D hoàn hảo.
- **Mask lồng nhau & đối chứng công bằng:** Mỗi `(frame_id, seed)` sinh 5 mask lồng nhau `0.2% ⊂ 0.5% ⊂ 1% ⊂ 5% ⊂ 10%` trên pixel hợp lệ, lặp qua 3 seed (`0, 1, 2`). Mọi phương pháp đều chấm trên cùng `eval_mask = valid_ref & ~mask(10%)` (`3,310,240` pixel trên `xyz` test; `3,301,164` pixel trên `desk` test). Không biến `NaN` thành `0`.

### Phép biến đổi hệ tọa độ 3D (`geometry.py`)
- Từ `depth_m` và `K`, back-project về `camera_optical` (`x` phải, `y` xuống, `z` tới trước):
  `x = (u - cx) * z / fx`, `y = (v - cy) * z / fy`.
- Chuyển sang hệ `robot_ego` (`x` tới trước, `y` trái, `z` lên) với camera đặt ở độ cao `h = 1.25 m`, `pitch = 0°` qua ma trận `T_robot_cam` (`4×4`):
  `p_robot = R @ p_cam + [0, 0, 1.25]^T`, với `R = [[0,0,1], [-1,0,0], [0,-1,0]]`.
- Kiểm chứng định lượng: `p_cam = [0, 0, 2.0] m` cho `p_robot = [2.0, 0, 1.25] m`, sai số round-trip `< 1e-6 m` và sai khác khoảng cách 3D giữa hai hệ tọa độ `≤ 1.33e-15 m`.

### Các phương pháp & tình huống suy giảm
| Ký hiệu | Phương pháp | Mô tả |
|---|---|---|
| **A** | `rgb_only` | `Depth-Anything-V2-Metric-Indoor-Small-hf` (`size=280`, CPU) |
| **B** | `depth_only_linear` | `LinearNDInterpolator` trên tọa độ prompt + `distance_transform_edt` nearest fallback ngoài bao lồi |
| **C0** | `c_ols_global` | Ablation: khớp affine toàn cục `s·z_rgb + t` bằng bình phương tối thiểu |
| **C1** | `c_robust_global` | Ablation: RANSAC 64 lần + Huber IRLS 10 vòng |
| **C2** | `c_unguided_local` | Ablation: C1 + lọc MAD + lưới phần dư Laplacian đồng nhất (`ds=4`) |
| **C (Ours)** | `c_fusion_full` | C1 + lọc MAD (`k_mad=3.0`) + lưới phần dư nhận biết biên RGB & depth (`lambda_reg=0.5, sigma_rgb=0.08, sigma_z=0.08`) + Guided Filter toàn phân giải |

Cấu hình **C** được chọn tự động trên tập `dev` (`dev_score = 0.0301`, trung bình `0.0307` sạch và `0.0294` với 10% outlier) và khóa cố định trước khi chạy test. Stress test trên test: `outlier_10pct` (10% điểm prompt nhân `0.4×` hoặc `2.2×`, kẹp vào `[0.35, 4.95]` m) và `noise_5cm` (nhiễu Gauss `σ = 0.05 m`).

---

## 3. Kết quả thực nghiệm

### 3.1. Bảng kết quả chính trên `freiburg1_xyz` (`test`, N = 16 khung × 3 seed, `3,310,240` pixel/seed)

| Phương pháp | Điều kiện | Mật độ | AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ | Cov / Hull | XYZ med (m) | XYZ p95 (m) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A (`rgb_only`) | clean | 0% | 0.800 ± 0.000 | 0.902 | 0.012 | 1.000 / — | 0.830 | 1.599 |
| B (`depth_only_linear`) | clean | 0.2% | **0.0302 ± 0.0001** | **0.114** | **0.970** | 1.000 / 0.969 | **0.0057** | **0.222** |
| C (`c_fusion_full`) | clean | 0.2% | 0.0379 ± 0.0005 | 0.142 | 0.942 | 1.000 / — | 0.0118 | 0.296 |
| B (`depth_only_linear`) | clean | 1.0% | **0.0140 ± 0.0002** | **0.068** | **0.989** | 1.000 / 0.993 | **0.0024** | **0.089** |
| C (`c_fusion_full`) | clean | 1.0% | 0.0329 ± 0.0001 | 0.139 | 0.942 | 1.000 / — | 0.0070 | 0.282 |
| B (`depth_only_linear`) | clean | 10.0% | **0.0047 ± 0.0000** | **0.033** | **0.997** | 1.000 / 0.999 | **0.0012** | **0.018** |
| C (`c_fusion_full`) | clean | 10.0% | 0.0308 ± 0.0001 | 0.139 | 0.943 | 1.000 / — | 0.0048 | 0.273 |
| B (`depth_only_linear`) | outlier 10% | 0.2% | 0.1072 ± 0.0031 | 0.269 | 0.834 | 1.000 / 0.969 | 0.0145 | 0.684 |
| C (`c_fusion_full`) | outlier 10% | 0.2% | **0.0370 ± 0.0009** | **0.140** | **0.947** | 1.000 / — | **0.0123** | **0.283** |
| B (`depth_only_linear`) | outlier 10% | 1.0% | 0.0962 ± 0.0006 | 0.249 | 0.842 | 1.000 / 0.993 | **0.0051** | 0.638 |
| C (`c_fusion_full`) | outlier 10% | 1.0% | **0.0319 ± 0.0003** | **0.136** | **0.946** | 1.000 / — | 0.0071 | **0.259** |
| B (`depth_only_linear`) | outlier 10% | 10.0% | 0.0883 ± 0.0002 | 0.236 | 0.845 | 1.000 / 0.999 | **0.0020** | 0.614 |
| C (`c_fusion_full`) | outlier 10% | 10.0% | **0.0298 ± 0.0000** | **0.138** | **0.945** | 1.000 / — | 0.0048 | **0.255** |
| B (`depth_only_linear`) | noise 5 cm | 1.0% | 0.0371 ± 0.0003 | **0.077** | **0.989** | 1.000 / 0.993 | 0.0283 | **0.117** |
| C (`c_fusion_full`) | noise 5 cm | 1.0% | **0.0331 ± 0.0002** | 0.126 | 0.963 | 1.000 / — | **0.0144** | 0.228 |
| B (`depth_only_linear`) | noise 5 cm | 10.0% | 0.0298 ± 0.0001 | **0.048** | **0.997** | 1.000 / 0.999 | 0.0256 | **0.080** |
| C (`c_fusion_full`) | noise 5 cm | 10.0% | **0.0271 ± 0.0001** | 0.126 | 0.965 | 1.000 / — | **0.0083** | 0.208 |

**Nhận xét chính & trả lời giả thuyết:**
1. **A (`rgb_only`)** bị lệch domain nặng từ Hypersim sang Kinect (`AbsRel = 0.800`, `δ1 = 0.012`), không dùng trực tiếp được cho đo đạc mét nếu thiếu hiệu chỉnh.
2. **Khi điểm đo sạch hoàn toàn (`clean`):** **B** đạt `AbsRel` thấp hơn **C** ở mọi mật độ (`0.0047` vs `0.0308` tại 10%), vì điểm Kinect mẫu trên bề mặt phẳng rất chính xác nên nội suy tuyến tính cục bộ không bị sai số làm trơn của lưới `ds=4` hay thiên kiến từ prior RGB. Ngược lại, **C** suy giảm chậm hơn đáng kể khi mật độ giảm 50× từ `10%` xuống `0.2%` (chỉ tăng `+0.0071` AbsRel so với `+0.0255` ở **B**).
3. **Khi có nhiễu cảm biến thực tế (`outlier_10pct`, `noise_5cm`):** **B** sụp đổ hoàn toàn dưới 10% outlier (`δ1 = 0.834–0.845 < 0.85`, không đạt ngưỡng ở bất kỳ mật độ nào; `XYZ p95` vọt lên `0.614–0.684 m`), trong khi **C** giữ `AbsRel = 0.0298–0.0370` và `δ1 ≥ 0.945`. Dưới `noise_5cm`, **C** thắng **B** về cả `AbsRel` lẫn `XYZ median` ở cả 3 mật độ (`1%/5%/10%`).
4. **Mật độ tối thiểu đạt ngưỡng (`AbsRel ≤ 0.10`, `δ1 ≥ 0.85`, `Coverage ≥ 0.99`):** **C** đạt toàn bộ ngưỡng ngay từ **`0.2%`** (~470 điểm/khung) trên cả hai điều kiện sạch và 10% outlier (`std ≤ 0.0009` qua 3 seed).

### 3.2. Kiểm tra tổng quát hóa trên chuỗi chưa thấy (`freiburg1_desk`, N = 16 khung × 3 seed, `3,301,164` pixel/seed)

| Phương pháp | Điều kiện | Mật độ | AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ | XYZ med (m) | XYZ p95 (m) |
|---|---|---:|---:|---:|---:|---:|---:|
| A (`rgb_only`) | clean | 0% | 0.932 ± 0.000 | 0.977 | 0.017 | 0.990 | 1.431 |
| B (`depth_only_linear`) | clean | 0.2% | **0.0286 ± 0.0007** | **0.110** | **0.971** | **0.0062** | **0.223** |
| C (`c_fusion_full`) | clean | 0.2% | 0.0342 ± 0.0003 | 0.134 | 0.967 | 0.0135 | 0.291 |
| B (`depth_only_linear`) | clean | 10.0% | **0.0042 ± 0.0000** | **0.031** | **0.998** | **0.0014** | **0.017** |
| C (`c_fusion_full`) | clean | 10.0% | 0.0249 ± 0.0001 | 0.128 | 0.970 | 0.0057 | 0.243 |
| B (`depth_only_linear`) | outlier 10% | 1.0% | 0.0929 ± 0.0005 | 0.255 | 0.848 | **0.0057** | 0.660 |
| C (`c_fusion_full`) | outlier 10% | 1.0% | **0.0278 ± 0.0001** | **0.128** | **0.970** | 0.0084 | **0.243** |

Cấu hình khóa từ `freiburg1_xyz dev` giữ nguyên hiệu năng trên `freiburg1_desk`: **C** đạt `AbsRel = 0.0249–0.0342` sạch và `0.0278` (1%) dưới 10% outlier, vượt trội hoàn toàn `B` (`0.0929`) và `C0` (`0.0824`) khi có outlier.

### 3.3. Nghiên cứu cắt bỏ thành phần (Ablation trên `freiburg1_xyz test`)

| Biến thể | Clean 0.2% AbsRel | Clean 1.0% AbsRel | Clean 10% AbsRel | Outlier 10% (1.0%) AbsRel / XYZ p95 |
|---|---:|---:|---:|---:|
| `c_ols_global` (chỉ OLS) | 0.0777 | 0.0780 | 0.0773 | 0.0915 / 0.328 m |
| `c_robust_global` (RANSAC+Huber) | 0.0657 | 0.0657 | 0.0656 | 0.0659 / 0.341 m |
| `c_unguided_local` (+ MAD + Laplacian đều) | 0.0421 | 0.0345 | **0.0285** | 0.0335 / 0.274 m |
| `c_fusion_full` (+ trọng số biên + Guided Filter) | **0.0379** | **0.0329** | 0.0308 | **0.0319 / 0.259 m** |

- `RANSAC+Huber` chặn hoàn toàn ảnh hưởng của 10% outlier lên bước căn chỉnh toàn cục (`0.0659` so với `0.0915` của OLS).
- Bổ sung lưới phần dư cục bộ giảm `AbsRel` thêm ~50% (`0.0657` xuống `0.0329`).
- Trọng số biên RGB+depth và Guided Filter giúp ở mật độ rất thưa (`0.2%–1%`) và khi có outlier, giảm thêm `0.0042` AbsRel tại `0.2%` và giảm `XYZ p95` tại `1%` (`0.259 m` vs `0.274 m`).

### 3.4. Độ trễ CPU & tài nguyên (`latency.csv`, Ryzen 5 3550H CPU, `280×280`, warm-up = 5)

| Pipeline | Mật độ | p50 (ms) | p95 (ms) | Mean (ms) | Peak RSS (MB) |
|---|---:|---:|---:|---:|---:|
| `rgb_only` | 0% | 294.1 | 368.5 | 309.0 | 657.8 |
| `depth_only_linear` | 1% | 55.8 | 60.9 | 56.2 | 657.8 |
| `depth_only_linear` | 10% | 343.3 | 371.7 | 341.4 | 657.8 |
| `c_fusion_post` (sau RGB) | 1% | 104.3 | 120.3 | 107.3 | 657.8 |
| `c_fusion_e2e` (RGB + fusion) | 1% | 397.6 | 492.3 | 410.0 | 657.8 |
| `c_fusion_e2e` (RGB + fusion) | 10% | 421.0 | 522.4 | 434.3 | 657.8 |

`c_fusion_e2e` chạy khoảng `~2.4 FPS` trên CPU (trong đó inference `MetricDepth` chiếm ~73% thời gian); đáng chú ý ở `10%`, `c_fusion_post` (~128 ms) nhanh hơn hẳn Delaunay `LinearNDInterpolator` (`343 ms`) vì giải hệ thưa kích thước cố định `120×160`.

### 3.5. Đánh giá biên vật thể & khoảng cách 3D trong `robot_ego` (`boundary_and_3d.json`)
Trên khung kiểm tra `rgbd_dataset_freiburg1_xyz_1305031119.079223` (mật độ `1%`, `5,345` pixel thuộc dải biên ±5 px quanh bước nhảy `> 0.25 m`, hai vùng đối diện bước nhảy tại `v=96, u=88` cách nhau `1.622 m` theo Kinect reference):
- **Khoảng cách tâm 3D giữa vùng tiền cảnh (`1.558 m`) và hậu cảnh (`2.917 m`):**
  - Reference: `1.622 m` | **A**: `3.096 m` (+90.9%) | **B**: `1.603 m` (-1.2%) | **C**: `1.674 m` (+3.2%).
- **Sai số trên dải biên (`5,345` pixel):** **A** (`AbsRel 0.819`, `XYZ p95 3.588 m`), **B** (`0.098`, `0.680 m`), **C** (`0.166`, `1.179 m`). Dù lát cắt 1D ở Hình 3 cho thấy **C** tránh hiện tượng "điểm bay" bắc cầu qua khe hở (`u=74..88`) tốt hơn **B**, sai số cục bộ quanh mép ở lưới `ds=4` vẫn cao hơn trung bình toàn ảnh do làm mịn giữa các ô `4×4` trên một số cạnh khuất.

![So sánh AbsRel theo mật độ](results/comparison.png)
![Định tính depth và bản đồ sai số 1%](results/qualitative_depth.png)
![Point cloud 3D trong robot_ego và lát cắt biên](results/pointcloud_3d.png)

---

## 4. Phân tích lỗi (Failure Analysis)

![Phân tích hai trường hợp lỗi thực tế](results/failure_cases.png)

1. **Case 1 — `freiburg1_desk` (`1305031464.295667`, 1% clean): `AbsRel = 0.047`, `RMSE = 0.206 m`, `XYZ p95 = 0.513 m`.**
   - **Bằng chứng:** Ô vuông cyan ở rìa trái bàn (`x=[0, 40], y=[253, 333]`) và vùng sau màn hình máy tính có dải sai số `> 0.5 m` (màu sáng trên Error map).
   - **Nguyên nhân khả dĩ:** Mật độ điểm đo tham chiếu ở sát mép khung hình và khe sau màn hình thưa hẳn (vùng tối đen là `NaN` của Kinect), khiến lưới `ds=4` tại rìa phải ngoại suy phần dư từ mặt bàn gần hơn, cộng thêm biến dạng hình học của `Depth-Anything-V2` ở vùng sâu phức tạp phía sau màn hình.
   - **Kiểm tra tiếp theo:** Giảm bước xuống mẫu lưới xuống `ds=2` tại các ô gần biên sâu (`|∇z_align| > 0.2 m`) hoặc chặn độ lớn phần dư cục bộ tại ô không có điểm inlier gần đó.

2. **Case 2 — `freiburg1_xyz` (`1305031124.350354`, 0.2% clean): `AbsRel = 0.070`, `RMSE = 0.198 m`, `XYZ p95 = 0.521 m`, `δ1 = 0.810`.**
   - **Bằng chứng:** Ô sai số lớn nhất nằm ở đáy khung hình (`x=[286, 366], y=[385, 465]`) dưới gầm bàn tối.
   - **Nguyên nhân khả dĩ:** Ở mật độ `0.2%`, toàn khung chỉ có `472` điểm prompt; vùng gầm bàn tối phía dưới gần như không trúng điểm đo nào, khiến lưới Laplacian chỉ còn dựa vào `z_align` ở đó — nơi mà mô hình RGB ước lượng sai độ sâu tương đối giữa nền nhà tối và mặt bàn sáng phía trên.
   - **Kiểm tra tiếp theo:** Bổ sung tín hiệu khoảng tin cậy theo khoảng cách tới điểm inlier gần nhất (distance-to-prompt) để gắn cờ các vùng dưới ngưỡng mật độ cục bộ cho tầng downstream (như lập bản đồ tránh vật cản).

---

## 5. Ứng dụng thật, giới hạn & hướng dẫn chạy lại

### Ứng dụng & giới hạn
- **Nên dùng:** Định vị chướng ngại trong nhà, đo kích thước vật thể ở cự ly `0.5–4 m` với cảm biến depth thưa/dToF giá rẻ kết hợp camera RGB, nơi cảm biến thưa dễ có outlier đa đường phản xạ (multipath).
- **Không được dùng:** Suy diễn kết quả giảm mật độ này thành bằng chứng thay thế LiDAR thật hay đảm bảo an toàn giao thông ngoài trời. Giới hạn của bài: (1) dùng depth Kinect đã đăng ký để lấy mẫu điểm thưa đồng trục chứ không phải LiDAR lệch trục thật; (2) dùng nội tại ROS xấp xỉ của TUM thay cho hiệu chuẩn chính xác; (3) tốc độ ~2.4 FPS trên CPU Ryzen 5 3550H chưa đạt real-time 20–30 FPS nếu không export ONNX/GPU.
- **Cần kiểm tra thêm khi lên phần cứng thật:** Đo sai số chiếu chéo ngoại tại `T_cam_lidar` giữa hai cảm biến độc lập và kiểm tra thời gian chạy sau khi export ONNX/TensorRT.

### Nguồn dữ liệu & Checksum
- `rgbd_dataset_freiburg1_xyz.tgz` ([link tải TUM](https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz)) — SHA256: `a0236d97b8c30cd93b653656d2b6c293ff7c982a4130ef2a1a8beecdb124ef98`
- `rgbd_dataset_freiburg1_desk.tgz` ([link tải TUM](https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_desk.tgz)) — SHA256: `e983d6830916e66dc4a46a71368046b149b283de87769690e7aa4e0b9483530c`
- Checkpoint: `depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf` (cached trong `data/hf_cache/`).

### Hướng dẫn chạy lại toàn bộ
```bash
# Từ thư mục gốc repo (đã kích hoạt .venv hoặc gọi trực tiếp .venv/bin/python)
.venv/bin/python day7_2A202604019_depth_completion/geometry.py
.venv/bin/python day7_2A202604019_depth_completion/run.py --stage all
```
Có thể chạy lẻ từng bước qua `--stage [prepare|cache_rgb|tune_dev|evaluate|latency|boundary_3d|plot]`.

### Checklist tự kiểm tra (Mục 9.4)
- [x] Chọn đúng 1 đề tài (`01 · Depth Completion`), tự viết `completion.py`, `run.py`, `geometry.py`, có đầu ra 3D (`xyz_from_depth` + `T_robot_cam`).
- [x] Tách `dev` (8 khung) và `test` (16 khung `xyz` + 16 khung `desk`) không trùng ID; khóa tham số trên `dev` trước khi đánh giá `test`.
- [x] Có baseline A & B, bảng metric đầy đủ (N khung, số pixel, mean ± std qua 3 seed), 4 biểu đồ/hình định tính và 2 failure case thực tế.
- [x] Ghi đầy đủ seed, phiên bản môi trường (`requirements.txt`), thiết bị (`CPU`), input size (`280×280`), checksum và lệnh chạy lại.
- [x] Phân biệt rõ dữ liệu đo thật TUM, mô phỏng điểm thưa và Kinect reference/proxy; khai báo rõ `K`, `T_robot_cam`, frame và đơn vị mét.
