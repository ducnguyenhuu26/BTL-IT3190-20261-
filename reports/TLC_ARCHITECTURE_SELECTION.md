# Tinh chỉnh kiến trúc dự báo Green Taxi

## Quyết định theo quy trình chọn trên 2024

Ứng viên cuối là **LightGBM 300 cây, 15 lá, ít nhất 15 mẫu/lá; huấn luyện lại bằng 2023–2024 → EWMA phần dư theo zone với α = 0,02 → trộn 75% dự báo đã sửa với 25% lag 7 trên thang log1p**. Đầu ra cuối là `expm1` của dự báo log, chặn dưới bằng 0. Mỗi ngày dự báo toàn bộ zone trước khi nhãn ngày đó cập nhật EWMA. Dữ liệu đầu vào và 12 zone giống nghiên cứu Green Taxi gốc.

Quy trình tái lập: `python -m scripts.select_tlc_architecture`. Script kiểm SHA-256 của panel, chọn LightGBM trong 18 cấu hình trên Q1/2024, chọn bộ hiệu chỉnh trên Q2/2024 trong 35 ứng viên (không sửa, 27 Kalman, 5 EWMA, 2 trung bình phần dư), rồi chọn trọng số trộn trong {0; 0,25; 0,5; 0,75; 1} trên Q2/2024. Sau đó refit LightGBM với cùng cấu hình bằng toàn bộ 2023–2024; giữ nguyên α/trọng số để đánh giá 2025–2026. Biến thể refit đến H1/2024 được đánh giá riêng từ H2/2024. Các thử nghiệm được thiết kế sau khi nhóm đã nhìn thấy điểm 2025–2026, nên đây là phân tích hồi cứu; không gọi các kỳ đó là test mù mới. Artifact mô hình, grid, bảng điểm và metadata nằm trong `results/tlc_architecture_selection/` ngoài Git. Nghiên cứu gốc cùng khóa chọn mô hình của nó không bị thay đổi.

## Bảng so sánh trên cùng ngày và zone

RMSLE càng thấp càng tốt. Mọi phương pháp dùng thông tin trước ngày dự báo, với cùng panel 12 zone. Các biến thể `+ EWMA + lag7` dùng α = 0,02 và trọng số 0,75/0,25 đã chọn bằng LightGBM trên Q2/2024, để kiểm tra độ nhạy theo mô hình nền. Bộ lọc online chạy liên tục từ 01/01/2024 qua các kỳ; vì vậy điểm của nhánh Kalman trong bảng này có thể khác bảng nghiên cứu gốc vốn khởi tạo lại trạng thái ở ranh giới đánh giá.

| Phương pháp | H2/2024 | 2025 | 01–08/2026 | 09/2026 |
|---|---:|---:|---:|---:|
| Lag 1 | 0,4559 | 0,4488 | 0,5556 | 0,4420 |
| Lag 7 | 0,3473 | 0,3213 | 0,4298 | 0,3885 |
| Lag 28 | 0,3447 | 0,3329 | 0,4452 | 0,4085 |
| Trung bình 7 ngày | 0,4041 | 0,4000 | 0,4818 | 0,4201 |
| Trung bình 28 ngày | 0,4095 | 0,4063 | 0,4876 | 0,4287 |
| Ridge | 0,3874 | 0,4583 | 0,6610 | 0,5785 |
| CART | 0,3414 | 0,3863 | 0,5497 | 0,5187 |
| Random Forest | 0,2877 | 0,3074 | 0,4527 | 0,4073 |
| Extra Trees | 0,2995 | 0,3437 | 0,5140 | 0,4604 |
| HistGradientBoosting | 0,2856 | 0,3161 | 0,4699 | 0,4158 |
| LightGBM gốc, 31 lá | 0,2814 | 0,3029 | 0,4634 | 0,3982 |
| LightGBM chọn bằng Q1, 15 lá | 0,2829 | 0,3069 | 0,4624 | 0,4093 |
| LightGBM gốc + Kalman | **0,2701** | 0,2601 | 0,3628 | 0,3172 |
| LightGBM gốc + EWMA | 0,2714 | 0,2614 | 0,3632 | 0,3181 |
| LightGBM gốc + EWMA + lag7 | 0,2686 | **0,2549** | **0,3499** | 0,3127 |
| LightGBM gốc + Kalman + lag7 | 0,2693 | 0,2554 | 0,3500 | 0,3134 |
| Random Forest + EWMA + lag7 | 0,2780 | 0,2660 | 0,3573 | 0,3246 |
| Extra Trees + EWMA + lag7 | 0,2713 | 0,2592 | 0,3559 | 0,3160 |
| HistGradientBoosting + EWMA + lag7 | 0,2701 | 0,2606 | 0,3555 | 0,3132 |
| **Ứng viên chọn bằng 2024: LightGBM 15 lá + EWMA + lag7** | 0,2720 | 0,2568 | 0,3530 | **0,3072** |
| Refit đến H1/2024 + EWMA + lag7 | 0,2703 | 0,2516 | 0,3418 | 0,2950 |
| Refit đến hết 2024, LightGBM đơn | — | 0,2404 | 0,3607 | 0,3055 |
| **Ứng viên cuối: refit đến hết 2024 + EWMA + lag7** | — | **0,2402** | **0,3366** | **0,2950** |
| Refit đến hết 2024 + Kalman + lag7 | — | 0,2405 | 0,3373 | 0,2958 |

MAE của ứng viên cuối trên 2025, 01–08/2026 và 09/2026 lần lượt là **12,238; 12,067; 12,328 chuyến/zone-ngày**. Với LightGBM gốc + Kalman + lag7 cùng giao thức chạy liên tục, MAE là **12,940; 12,861; 13,454**. Bảng đầy đủ RMSLE và MAE cho mọi mô hình/kỳ nằm ở `results/tlc_architecture_selection/comparison.csv`. Mô hình refit được lưu ngoài Git với SHA-256 trong `selection.json`.

## Underfitting, overfitting và độ ổn định lựa chọn

| LightGBM | Train 2023 RMSLE | Q1/2024 RMSLE | Nhận xét |
|---|---:|---:|---|
| 100 cây, 7 lá, min 30 | 0,2184 | 0,2586 | Khả năng biểu diễn thấp hơn; lỗi train và validation cùng cao hơn ứng viên chọn |
| **300 cây, 15 lá, min 15** | 0,1641 | **0,2492** | Tốt nhất trên Q1/2024 trong grid 18 cấu hình |
| Gốc: 300 cây, 31 lá, min 30 | 0,1432 | 0,2580 | Lỗi train thấp hơn nhưng validation cao hơn |
| 600 cây, 31 lá, min 15 | **0,1048** | 0,2592 | Khoảng cách train–validation lớn, dấu hiệu overfitting tương đối |

Khoảng cách train–validation cũng chịu ảnh hưởng thay đổi theo thời gian; nó không tự chứng minh overfitting. Việc thử Q1/2024 ngoài train là phép kiểm quan trọng. `num_leaves` và `min_child_samples` là các nút kiểm soát độ phức tạp theo [hướng dẫn LightGBM](https://lightgbm.readthedocs.io/en/stable/Parameters-Tuning.html). Trên Q2/2024, EWMA α = 0,02 đạt RMSLE 0,22946, Kalman tốt nhất đạt 0,22978; chênh lệch nhỏ. Trộn trọng số 0,75 hạ RMSLE Q2 xuống 0,22841, nhưng MAE Q2 tăng từ 14,391 lên 14,561 so với EWMA thuần. Không nên gọi trọng số này tối ưu cho mọi metric.

Sau refit bằng 2023–2024, LightGBM 15 lá có RMSLE **0,1915 trên train** và **0,2404 trên 2025**. Khoảng cách này nhỏ hơn khoảng cách 0,1641 → 0,2492 của lượt train chỉ dùng 2023, phù hợp với nhận định thêm dữ liệu gần thời điểm dự báo giúp giảm sai lệch ngoài train. Đây vẫn là so sánh qua các giai đoạn khác nhau, không phải phép đo overfitting thuần túy.

Một biến thể dùng **LightGBM gốc 31 lá + EWMA + lag7** chỉ kém ứng viên được chọn 0,00072 RMSLE ở Q2/2024, rồi tốt hơn ở H2/2024, 2025 và 01–08/2026. Biến thể **LightGBM gốc 31 lá + Kalman + lag7** cũng chọn trọng số 0,75 trên Q2/2024, và tốt hơn ứng viên 15 lá trên RMSLE lẫn MAE của 2025 và 01–08/2026. Đây là dấu hiệu lựa chọn cụ thể về số lá và bộ hiệu chỉnh chưa ổn định. Giữ ứng viên 15 lá theo quy tắc Q1/Q2 đã nêu; không đổi sang 31 lá bằng cách nhìn điểm các kỳ sau rồi vẫn gọi đó là kiểm tra độc lập.

Bootstrap ghép cặp theo khối 28 ngày, 2.000 lần rút mẫu, so ứng viên **train 2023** với LightGBM gốc + Kalman chạy liên tục: chênh RMSLE 95% trên 2025 là **[−0,00994; +0,00471]**, cắt qua 0; trên 01–08/2026 là **[−0,01791; −0,00234]**. Đây là độ bất định mô tả trên dữ liệu đã quan sát, không bảo đảm lợi thế tương lai.

Với **ứng viên cuối đã refit đến hết 2024**, bootstrap tương tự so với LightGBM gốc + Kalman + lag7 cho chênh RMSLE 95% **[−0,02116; −0,00990]** trên 2025 và **[−0,01784; −0,01081]** trên 01–08/2026. Mức cải thiện chủ yếu đi cùng việc bổ sung 2024 vào train; không được quy toàn bộ lợi ích cho EWMA. So riêng cùng mô hình refit, blend chỉ hạ RMSLE 2025 từ 0,24045 xuống 0,24021, còn lợi ích trên 01–08/2026 rõ hơn: từ 0,36065 xuống 0,33665.

## Kết luận kiến trúc

**Chốt ở mức ứng viên thực nghiệm:** dùng dữ liệu train mới nhất đến hết 2024 cho LightGBM, hiệu chỉnh EWMA và trộn lag 7, với cấu hình/trọng số đã chọn theo 2024 ở trên. Bằng chứng mạnh nhất là giá trị của **dữ liệu train mới hơn** và **hiệu chỉnh online + nhánh lag 7** trên 2026. Bằng chứng về 15 so với 31 lá và EWMA so với Kalman còn yếu. Không thể khẳng định kiến trúc này là tối ưu toàn cục hoặc sẽ thắng ở thời gian tương lai chưa quan sát. Dự báo ngày kế tiếp với cập nhật nhãn hằng ngày giả định có log chuyến nội bộ; TLC công bố theo tháng có độ trễ. Việc refit bằng cả 2024 ngay trước 01/01/2025 cũng chỉ phù hợp kịch bản có log nội bộ sẵn sàng, không phù hợp lịch công bố công khai của TLC.

## Bản khóa mô hình

Cấu hình và trọng số cuối được đóng băng trong [tlc_green_final_model_lock.json](../configs/tlc_green_final_model_lock.json). Model LightGBM nằm tại `results/tlc_final_model/lightgbm_2023_2024.txt` ngoài Git; SHA-256 của model là `4933ec339e0d51409678f3951e777036bfa9fc51d8ef905a5c027da392110c18`. Khóa ghi hash của dữ liệu train, panel nguồn và mã đặc trưng/hiệu chỉnh/chọn mô hình, đồng thời từ chối ghi đè khi chạy lại lệnh đóng băng.

```powershell
.\.venv\Scripts\python.exe -m scripts.freeze_tlc_final_model --verify
.\.venv\Scripts\python.exe -m scripts.evaluate_tlc_frozen_model
```

Lượt replay từ đúng file model và trọng số đã khóa tái tạo RMSLE/MAE: **0,240207/12,238053** trên 2025, **0,336646/12,066503** trên 01–08/2026 và **0,294950/12,327613** trên 09/2026. Đây là kết quả đã quan sát, không phải dự báo tương lai chưa có nhãn.
