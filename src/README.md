# `src/` — Mã nguồn chính

Thư mục chứa toàn bộ code thuật toán, xử lý dữ liệu, huấn luyện và đánh giá (tách biệt khỏi `starter_kit/` của ban tổ chức).

## Cấu trúc thư mục

| Thư mục | Vai trò |
| :--- | :--- |
| `features/` | Parse `building_meta_data` (index zone/AHU/action) và trích xuất đặc trưng từ `obs` dùng chung. |
| `policies/` | Các phiên bản bộ điều khiển (`v1_...`, `v2_...`, `v3_...`) — mỗi ý tưởng tạo file mới, không ghi đè bản cũ. |
| `models/` | Kiến trúc model ML/RL (Thermal Predictor, GNN / Attention policy bất biến kích thước tòa nhà). |
| `training/` | Script tối ưu tham số (Optuna), thu thập dữ liệu rollout và huấn luyện model. |
| `evaluation/` | Script benchmark local (`smoke`, `5climates`, `full`) và so sánh Comfort / Energy / Carbon. |
| `submission/` | Script kiểm tra độc lập (offline, tốc độ ms/step) và đóng gói nộp lên Kaggle. |
