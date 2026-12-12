# NeurIPS 2026 Smart Buildings — Progressive Physics + ML HVAC Controller

Bộ mã nguồn và chuỗi notebook nộp bài cho cuộc thi **NeurIPS 2026 Smart Buildings Competition**: điều khiển hệ thống HVAC đa tòa nhà theo cơ chế **zero-shot**, **100% offline (pure-NumPy)**, không phụ thuộc GPU hay thư viện học sâu bên ngoài, tối ưu đồng thời hàm mục tiêu cuộc thi:

$$
\text{Loss} = 0.6 \cdot W_{\text{Comfort}} + 0.2 \cdot W_{\text{Energy}}(\text{TOU}) + 0.2 \cdot W_{\text{Carbon}}
$$

---

## 1. Lộ trình tiến hóa kiến trúc (`v1 → v5 Final`)

Toàn bộ giải pháp được phát triển theo chuỗi kế thừa chặt (**strict superset**), nâng cấp từ thuần vật lý sang kết hợp **Online ML** và **Nightly Batch ML**:

| Phiên bản | Notebook Kaggle | Module chính trong `src/policies/` | Trọng tâm nâng cấp | Nhóm phương pháp |
| :---: | :--- | :--- | :--- | :--- |
| **01 (`v1`)** | [01_physics_heat_balance.ipynb](notebooks/submissions/01_physics_heat_balance.ipynb) | [v1_physics_heat_balance.py](src/policies/v1_physics_heat_balance.py) | 2-Node Air+Mass Observer (bù trễ `observation_delay = 1`), Heat-Balance Dispatch, Free-Cooling Economizer, TOU+Carbon động, lò hơi cân bằng năng lượng & Bayesian holiday cutoff | Thuần Vật lý |
| **02 (`v2`)** | [02_adaptive_physics_online_arx.ipynb](notebooks/submissions/02_adaptive_physics_online_arx.ipynb) | [v2_adaptive_physics_online_arx.py](src/policies/v2_adaptive_physics_online_arx.py) | Hình học tường chung (`_parse_geometry`, `_nbr_heat`), **Gated 2nd-Order Online RLS ARX**, lưới AHU `0.5 K` + `P_exact` liên tục, late-start preheat khóa `06:00`, **OccupancySense V2.1** | Vật lý + **Online ML** |
| **03 (`v3`)** | [03_nightly_batch_ml_conformal.ipynb](notebooks/submissions/03_nightly_batch_ml_conformal.ipynb) | [v3_nightly_batch_ml_conformal.py](src/policies/v3_nightly_batch_ml_conformal.py) | Biên theo kích thước phòng/nhiễu thấp, **Nightly Batch ML**: **Asymmetric Split-Conformal Quantile** + **Ridge Afternoon Coil Forecaster** xả bồn EOD | + **Nightly Batch ML** |
| **04 (`v4`)** | [04_matched_filter_occ_slab_eod.ipynb](notebooks/submissions/04_matched_filter_occ_slab_eod.ipynb) | [v4_matched_filter_occ_slab_eod.py](src/policies/v4_matched_filter_occ_slab_eod.py) | **OccupancySense V4** (2-step matched filter, Heteroscedastic LLR, Dirichlet cap, active-zone veto), **Slab Deep-Freeze Preheat (`> 17.0 K`)**, **EOD Tank Thermal Drain (`312 K`)** | + Statistical Occ & Extreme Cold |
| **05 (`v5` / Final)** | [05_final_dual_observer_safety.ipynb](notebooks/submissions/05_final_dual_observer_safety.ipynb) | [v5_final_dual_observer_safety.py](src/policies/v5_final_dual_observer_safety.py) | **Dual-Observer ARX OccupancySense V5** (hợp nhất 1-node + RLS ARX `3.3×` SNR) + **OccupancySense V6 Safety** (6-step neighbor-wall domino shield `1.45×`, integer-plausibility LLR, gap-z floor) | **Bản nộp Final** |

---

## 2. Kết quả Benchmark & Kiểm định

### 2.1. Hiệu năng các giai đoạn (theo báo cáo đánh giá trong các notebook)

| Giai đoạn | `6 Unseen × 4d` (↓) | `STRAT10` (10×7d) (↓) | `UNSEEN9` (9×7d) (↓) | `LONG10` (4×10d) (↓) | `LONG10 Half-2` (↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `01` (`V7 Pro`) | `0.01026` | — | — | — | — |
| `02` (`V9 Champion`) | `0.01017` | — | — | — | — |
| `03` (`V11 ML Champion`) | **`0.010040`** | `0.007052` | `0.014676` | `0.026127` | `0.023997` |
| `04` (`V13 Champion`) | — | `0.007025` | `0.014466` | `0.025690` | `0.023405` |
| **`05` (`V15 Champion` — Final)** | — | **`0.006899`** | **`0.014300`** | **`0.025415`** | **`0.023215`** |

### 2.2. Kiểm định Offline, AST & Tốc độ thực tế (`verify_submission.py`)
Kiểm tra trực tiếp trên môi trường `starter_kit` (`building_train_1/fairbanks_1`, 39 zones, 24 bước):

| Notebook | Syntax | Offline | AST Match vs `src/policies/` | Avg (ms/step) | P95 (ms/step) | Trạng thái |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_physics_heat_balance.ipynb` | OK | OK | MATCH | `0.71` | `1.30` | **PASS** |
| `02_adaptive_physics_online_arx.ipynb` | OK | OK | MATCH | `1.06` | `1.66` | **PASS** |
| `03_nightly_batch_ml_conformal.ipynb` | OK | OK | MATCH | `0.90` | `1.06` | **PASS** |
| `04_matched_filter_occ_slab_eod.ipynb` | OK | OK | MATCH | `0.96` | `1.51` | **PASS** |
| `05_final_dual_observer_safety.ipynb` | OK | OK | MATCH | `1.04` | `1.59` | **PASS** |

---

## 3. Cấu trúc thư mục

```text
ML_Smart_Building/
├── README.md
├── notebooks/
│   └── submissions/                        # 5 notebook standalone nộp Kaggle (Internet OFF)
│       ├── 01_physics_heat_balance.ipynb
│       ├── 02_adaptive_physics_online_arx.ipynb
│       ├── 03_nightly_batch_ml_conformal.ipynb
│       ├── 04_matched_filter_occ_slab_eod.ipynb
│       └── 05_final_dual_observer_safety.ipynb   <-- Bản nộp Final
├── src/
│   ├── policies/                           # 5 bản chính (v1..v5) + các mốc trung gian (v1.1..v4.2)
│   │   ├── __init__.py                     # POLICY_REGISTRY, get_policy_class(), PLAN_V1..V4_STAGES
│   │   ├── v1_physics_heat_balance.py      # + v1_1 .. v1_4
│   │   ├── v2_adaptive_physics_online_arx.py # + v2_1 .. v2_3
│   │   ├── v3_nightly_batch_ml_conformal.py  # + v3_1 .. v3_2
│   │   ├── v4_matched_filter_occ_slab_eod.py # + v4_1 .. v4_2
│   │   └── v5_final_dual_observer_safety.py
│   └── submission/
│       ├── __init__.py
│       └── verify_submission.py            # Kiểm tra syntax, offline compliance, AST match & latency
└── starter_kit/                            # Simulator & bộ đánh giá chính thức của ban tổ chức
```

Các giai đoạn trung gian trong `src/policies/` đều được đối chiếu khớp **bit-for-bit** ở các điểm chuyển tiếp (`v1.4 → v2`, `v2.3 → v3`, `v3.2 → v4`, `v4.2 → v5`) qua 48 bước chạy thực tế trên `starter_kit`:
- `PLAN_V1_STAGES`: `v1.0 → v1.1 → v1.2 → v1.3 → v1.4 → v1.5 (v2)`
- `PLAN_V2_STAGES`: `v2.0 → v2.1 → v2.2 → v2.3 → v2.4 (v3)`
- `PLAN_V3_STAGES`: `v3.0 → v3.1 → v3.2 → v3.3 (v4)`
- `PLAN_V4_STAGES`: `v4.0 → v4.1 → v4.2 → v4.3 (v5 Final)`

---

## 4. Hướng dẫn sử dụng & Kiểm thử

### 4.1. Kiểm tra toàn bộ 5 notebook nộp bài
Chạy từ thư mục gốc `ML_Smart_Building`:

```powershell
# Kiểm tra đầy đủ (Syntax + Offline + AST Match + Runtime & Latency trên starter_kit)
starter_kit\.venv\Scripts\python.exe -m src.submission.verify_submission --steps 24

# Hoặc chỉ kiểm tra nhanh phần tĩnh (không cần simulator)
starter_kit\.venv\Scripts\python.exe -m src.submission.verify_submission --skip-runtime
```

### 4.2. Gọi bất kỳ phiên bản policy nào từ Python

```python
from src.policies import get_policy_class

PolicyCls = get_policy_class("final")  # hoặc "v1".."v5", "v1.1".."v4.2"
policy = PolicyCls(building_meta_data, action_spec)
action = policy.get_action(obs)
```

### 4.3. Nộp bài lên Kaggle
1. Upload file [notebooks/submissions/05_final_dual_observer_safety.ipynb](notebooks/submissions/05_final_dual_observer_safety.ipynb) lên Kaggle Notebook.
2. Gắn dataset cuộc thi `neurips-2026-smart-buildings` và tắt Internet (**Internet OFF**).
3. Chạy `Save & Run All` để khởi chạy `SmartBuildingsInferenceServer(SubmissionPolicy).run(...)`.
