# Green Taxi: thu thập dữ liệu và dự báo số chuyến theo khu vực

## 1. Bài toán

Dự báo **số lượt Green Taxi đón khách sẽ phát sinh trong ngày kế tiếp** cho từng khu vực trong 12 NYC taxi zone được chọn từ dữ liệu năm 2023. Sau ngày cần dự báo, nhãn được tính bằng số lượt pickup trong các bản ghi chuyến TLC hợp lệ; dữ liệu này không bao gồm nhu cầu chưa được phục vụ. Dữ liệu lấy từ [NYC TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page): crawler tìm link Parquet theo tháng, lưu file gốc và SHA-256, làm sạch timestamp/zone, xây panel ngày–zone và SQLite. Dữ liệu công khai được phát hành theo tháng có độ trễ; mô phỏng dự báo cập nhật hằng ngày giả định đơn vị vận hành có log chuyến nội bộ.

## 2. Kiến trúc

Model đã khóa là **LightGBM** (300 cây, tối đa 15 lá, ít nhất 15 mẫu/lá), fit trên 2023–2024. Đầu vào gồm zone, lịch, số chuyến trễ 1/7/28 ngày và trung bình trượt 7/28 ngày chỉ dùng quá khứ. Phần dư `log1p(actual) - LightGBM` được hiệu chỉnh riêng theo zone bằng **EWMA α = 0,02** sau khi toàn bộ zone của ngày đã được dự báo. Dự báo cuối trên thang `log1p` trộn **75% LightGBM đã hiệu chỉnh + 25% lag 7**, rồi đổi về số chuyến.

Cấu hình và hash nằm trong [model lock](configs/tlc_green_final_model_lock.json); file model nằm local tại `results/tlc_final_model/lightgbm_2023_2024.txt` và không đưa vào Git. RMSLE/MAE hồi cứu: 2025 **0,240207/12,238053**, 01–08/2026 **0,336646/12,066503**, 09/2026 **0,294950/12,327613**. Quy tắc chọn và giới hạn diễn giải nằm ở [báo cáo kiến trúc](reports/TLC_ARCHITECTURE_SELECTION.md); [ba kịch bản thực nghiệm](reports/TLC_COURSE_EXPERIMENTS.md) có baseline IT3190, ablation, mốc train, 5 bảng và 9 biểu đồ độc lập với độ lệch chuẩn giữa zone.

## 3. Cách chạy

Yêu cầu Python 3.11+ và kết nối mạng khi tải dữ liệu. Trong PowerShell, tại thư mục repo:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

**Nếu đang dùng workspace này với dữ liệu và model local đã có:**

```powershell
.\.venv\Scripts\python.exe -m scripts.freeze_tlc_final_model --verify
.\.venv\Scripts\python.exe -m scripts.evaluate_tlc_frozen_model
.\.venv\Scripts\python.exe -m scripts.query_tlc_database summary
```

**Để tạo lại pipeline từ một bản checkout mới:**

```powershell
.\.venv\Scripts\python.exe -m scripts.collect_tlc_green --stage all
.\.venv\Scripts\python.exe -m scripts.build_tlc_database
.\.venv\Scripts\python.exe -m scripts.run_tlc_green_forecast --stage develop
.\.venv\Scripts\python.exe -m scripts.run_tlc_green_forecast --stage test
.\.venv\Scripts\python.exe -m scripts.confirm_tlc_green_2026 --stage collect
.\.venv\Scripts\python.exe -m scripts.confirm_tlc_green_2026 --stage prepare
.\.venv\Scripts\python.exe -m scripts.prepare_tlc_green_incremental 2026-09
.\.venv\Scripts\python.exe -m scripts.select_tlc_architecture
.\.venv\Scripts\python.exe -m scripts.freeze_tlc_final_model --restore
.\.venv\Scripts\python.exe -m scripts.evaluate_tlc_frozen_model
.\.venv\Scripts\python.exe -m scripts.report_tlc_course_experiments
```

Lệnh `--restore` chỉ nhận model tái tạo có đúng SHA-256 đã khóa. File thô, SQLite, model và kết quả sinh ra nằm ngoài Git. Các báo cáo dữ liệu và kết quả gốc còn lại trong `reports/`.
