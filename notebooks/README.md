# `notebooks/` — Khám phá, Phân tích & Nộp bài Kaggle

Toàn bộ notebook chạy bằng Jupyter kernel của `starter_kit/.venv` và chỉ `import` logic từ `src/` (không viết logic chính dài trong notebook).

## Cấu trúc thư mục

| Thư mục | Vai trò | Quy ước đặt tên |
| :--- | :--- | :--- |
| `eda/` | Khám phá tòa nhà, sơ đồ AHU–Zone, cảm biến, 5 khí hậu và baseline. | `01_inspect_buildings.ipynb`, `02_weather_baselines.ipynb` |
| `analysis/` | So sánh các phiên bản policy và phân tích lỗi (Comfort / Energy / Carbon). | `01_compare_policies.ipynb`, `02_rollout_deep_dive.ipynb` |
| `experiments/` | Nháp thử ý tưởng nhanh trước khi đưa code sạch vào `src/`. | `YYMMDD_<tên>_<ý_tưởng>.ipynb` (tránh conflict Git) |
| `submissions/` | Notebook sạch dùng để upload & Submit trên Kaggle (Internet OFF). | `kaggle_submission_v1.ipynb`, ... |
