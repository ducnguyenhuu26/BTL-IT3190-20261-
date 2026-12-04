# Xác nhận mô hình Green Taxi đã khóa trên tám tháng mới của năm 2026

## Câu hỏi và dữ liệu

Kiểm tra liệu mô hình dự báo số chuyến Green Taxi theo khu vực, vốn đã chọn bằng 2023–2024 và được kiểm tra trên 2025, có còn hữu ích ở **01–08/2026** không. [Giao thức viết trước khi xem nhãn 2026](TLC_2026_CONFIRMATION_PROTOCOL.md) cố định tháng, khu vực, mô hình, metric và cách đánh giá. Tệp tháng lấy trực tiếp từ [NYC TLC](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page); [manifest URL, thời gian và SHA-256](../provenance/tlc_green_2026_manifest.json) đi kèm.

Tám tệp chứa **337.114** chuyến thô, giữ **335.887** sau cùng quy tắc thời gian pickup và mã khu vực như nghiên cứu chính. [Audit theo tháng](tables/tlc_green_2026_monthly_quality.csv) ghi số hàng thiếu/lệch tháng/zone không hợp lệ. Một tệp tải thiếu phần cuối đã bị phát hiện bằng kiểm tra Parquet và tải lại trước khi xử lý. Panel có 243 ngày × 12 khu vực = **2.916 khu vực-ngày**, trong đó một ô bằng 0 vì không có pickup hợp lệ. [Audit tổng](tables/tlc_green_2026_quality_audit.json).

## Chia tập và chống rò rỉ thông tin

| Giai đoạn | Vai trò | Có dùng để sửa mô hình 2026? |
|---|---|---|
| 2023 | Fit LightGBM, chọn 12 zone theo tổng chuyến | Chỉ trong lượt huấn luyện gốc |
| 01–06/2024 | Chọn tham số Kalman theo RMSLE | Chỉ trong lượt chọn gốc |
| 07–12/2024 | Quan sát tiếp diễn | Không |
| 2025 | Test đã báo cáo trước lần này | Không |
| 01–08/2026 | Xác nhận thời gian mới | Không |

Model, tập feature và tham số được kiểm SHA-256 bằng `selection_lock.json` gốc trước khi dự báo. Ở ranh giới 2025–2026, nhãn 2025 chỉ tạo lag và trung bình trượt của những ngày đầu 2026; tất cả cửa sổ đã `shift(1)`. Mỗi ngày $t$ chỉ được dùng nhãn của ngày $t$ **sau khi** dự báo ngày đó, nhằm cập nhật trạng thái cho $t+1$. Không huấn luyện lại cây, chọn zone hay tune Kalman từ 2026. Bài kiểm thử thay nhãn đầu 2026 xác nhận đặc trưng cùng ngày không đổi. Nguồn, panel, khóa và kết quả dự báo được đối chiếu bằng hash và hàng ngày-zone khi tạo báo cáo.

## Kết quả trên toàn bộ 2.916 khu vực-ngày

| Phương pháp | RMSLE ↓ | MAE chuyến/khu vực-ngày ↓ |
|---|---:|---:|
| Số chuyến cùng thứ tuần trước (lag 7) | 0,429788 | **13,711** |
| LightGBM đã fit trên 2023 | 0,463367 | 15,984 |
| LightGBM + Kalman đã khóa | **0,380911** | 13,837 |

Kalman giảm RMSLE so với LightGBM **0,082456** (khoảng **17,8%**), với khoảng bootstrap ghép cặp theo chín khối 28 ngày, 2.000 lần rút mẫu: **[−0,108260; −0,057264]**. Cả [8/8 tháng](tables/tlc_green_2026_monthly_metrics.csv) và [12/12 khu vực](tables/tlc_green_2026_zone_metrics.csv) cải thiện so với LightGBM. Đẳng thức $\Delta\mathrm{MSE}_{\log}=\overline{d^2}-2\overline{ed}$ cho $\overline{d^2}=0,060252$ và $2\overline{ed}=0,129867$, vì vậy phần sửa theo đúng hướng lỗi nền trên tập này.

So với **baseline lag 7**, Kalman có RMSLE thấp hơn **0,048876**, nhưng khoảng bootstrap 95% **[−0,125555; +0,011020] cắt qua 0**. Kalman hơn baseline này ở 5/8 tháng và 10/12 khu vực theo RMSLE, trong khi MAE hơi cao hơn **0,126 chuyến/khu vực-ngày**. Vì vậy không kết luận lợi thế ổn định trước baseline đơn giản trên mọi metric.

![RMSLE theo tháng và theo khu vực trên tập xác nhận 2026](figures/tlc_green_2026_confirmation.png)

## Diễn giải và giới hạn

RMSLE Kalman năm 2026 (**0,380911**) cao hơn test 2025 (**0,263461**): hiệu năng tuyệt đối suy giảm ở thời gian mới, dù cơ chế thích nghi vẫn sửa được phần đáng kể sai lệch của LightGBM cố định. Tháng 1–2/2026 có lỗi cao; hai ngày 25/01 và 23/02 xuất hiện số chuyến rất thấp đồng thời ở nhiều khu vực so với dự báo. Đây chỉ là chẩn đoán hậu nghiệm, **không loại các ngày này khỏi điểm chính**, và dữ liệu chuyến không đủ để kết luận nguyên nhân. Nếu bỏ riêng hai ngày ấy để mô tả độ nhạy hậu nghiệm, RMSLE Kalman là 0,321926 trên 2.892 khu vực-ngày; con số này không thay kết quả chính.

TLC công bố tệp theo tháng có độ trễ, nên backtest phản hồi hằng ngày tương ứng với đơn vị vận hành có log nội bộ mỗi ngày. Tập xác nhận cùng thành phố/dịch vụ với train; nó đo khả năng chịu dịch chuyển theo thời gian, chưa chứng minh chuyển sang đô thị khác. Việc test 2025 đã được quan sát trước khi quyết định chạy 2026 cũng cần nói rõ; ưu điểm của kiểm tra này là **mô hình và tham số đã khóa, không đổi theo nhãn 2026**.

## Chạy lại từ nguồn tới báo cáo

```powershell
.\.venv\Scripts\python.exe -m scripts.confirm_tlc_green_2026 --stage collect
.\.venv\Scripts\python.exe -m scripts.confirm_tlc_green_2026 --stage prepare
.\.venv\Scripts\python.exe -m scripts.confirm_tlc_green_2026 --stage evaluate
.\.venv\Scripts\python.exe -m scripts.report_tlc_green_2026
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
```

`evaluate` có marker chống chạy lại trên cùng artifact. Dữ liệu thô, model và dự báo lớn nằm local trong các thư mục Git-ignored; bảng audit, manifest, hình và báo cáo nhỏ được đưa vào repo.
