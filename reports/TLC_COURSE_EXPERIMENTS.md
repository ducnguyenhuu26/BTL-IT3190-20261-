# Ba kịch bản thực nghiệm Green Taxi

## Giao thức chung

Nhãn là số chuyến Green Taxi đã hoàn thành theo ngày và 12 NYC taxi zone chọn từ 2023. Các mô hình dự báo ngày kế tiếp với đặc trưng lịch, lag và rolling chỉ lấy từ quá khứ. Baseline học trên cùng 2023–2024, dùng cùng panel và các kỳ đánh giá: 2025 (4.380 zone-ngày), 01–08/2026 (2.916), 09/2026 (360). RMSLE và MAE càng thấp càng tốt. File gốc và model nằm ngoài Git; các bảng dưới đây tái tạo bằng `python -m scripts.report_tlc_course_experiments` sau khi hoàn tất pipeline trong README.

Ridge/linear regression, kNN, random forest và SVM tương ứng các họ phương pháp nêu trong [đề cương IT3190 của SoICT](https://users.soict.hust.edu.vn/khoattq/ml-dm-course/IT3190/Intro.pdf). CART là cây hồi quy phù hợp nhãn đếm; ID3/C4.5 là thuật toán phân lớp nên không ép vào nhãn liên tục bằng cách chia lớp tùy tiện. Gradient boosting, Extra Trees và LightGBM là đối chứng ensemble bổ sung. Các cấu hình baseline được giữ cố định trong script, không chọn theo 2025–2026. Mọi so sánh sau khi đã nhìn kết quả các năm này là phân tích hồi cứu, không phải test mù mới.

Mỗi kịch bản có ba hình độc lập cho H1/2025, H2/2025 và 01–09/2026; mỗi hình có trục và chú giải riêng. Mỗi điểm theo ngày là **trung bình RMSLE trượt 7 ngày của 12 zone**; vùng mờ là **±1 độ lệch chuẩn giữa 12 zone**, không phải khoảng tin cậy hay sai số của mô hình. Trục dọc dùng thang log, với giới hạn riêng cho từng hình để thấy dao động. Bảng dùng RMSLE gộp trên toàn bộ zone-ngày của kỳ, nên không lấy trực tiếp giá trị trên hình để thay điểm trong bảng. [CSV theo tháng](tables/tlc_green_course_monthly_std.csv) là bản tổng hợp bổ sung, không phải các điểm vẽ của đường theo ngày.

### EWMA là gì?

**EWMA** (*Exponentially Weighted Moving Average*) là trung bình trượt có trọng số giảm dần theo tuổi dữ liệu: sai số mới ảnh hưởng nhiều hơn, sai số cũ mờ dần. Với residual (r_{g,t}=log(1+y_{g,t})-f_{g,t}), mức hiệu chỉnh mỗi zone được cập nhật:

\[
b_{g,t+1}=(1-\alpha)b_{g,t}+\alpha r_{g,t}.
\]

Trong cấu hình này \(\alpha=0{,}02\), nên \(b_{g,t+1}=0{,}98b_{g,t}+0{,}02r_{g,t}\): 98% mức sửa trước đó được giữ lại, 2% là ảnh hưởng sai số mới. Nếu mô hình thường dự báo thấp ở một zone, residual dương sẽ từ từ nâng dự báo các ngày sau ở zone đó. Đây là **bước hiệu chỉnh sau LightGBM**, không phải cây thứ 301 và không phải thuật ngữ giả định người nghe đã biết.

![Sơ đồ kiến trúc mô hình dự báo Green Taxi](figures/tlc_green_architecture.png)

## Kịch bản 1 — Nhiều họ mô hình trên cùng tập dữ liệu

Ridge, kNN và SVR dùng zone one-hot; kNN/SVR chuẩn hóa đặc trưng bằng thống kê train. Các mô hình cây dùng cùng bộ đặc trưng, không có nhãn cùng ngày. Với Random Forest, Extra Trees và HistGradientBoosting, bảng thêm biến thể dùng đúng EWMA α=0,02 và blend 0,75/0,25 như LightGBM để kiểm tra liệu phần hậu xử lý cũng giúp các họ cây khác. Mô hình cuối cập nhật trạng thái sau khi dự báo đủ 12 zone của từng ngày.

| Phương pháp | RMSLE 2025 | MAE 2025 | RMSLE 01–08/2026 | RMSLE 09/2026 |
|---|---:|---:|---:|---:|
| **LightGBM + EWMA + lag7 (đã khóa)** | **0,2402** | 12,238 | **0,3366** | **0,2950** |
| LightGBM | 0,2404 | 12,236 | 0,3607 | 0,3055 |
| HistGradientBoosting + EWMA + lag7 | 0,2446 | 12,475 | 0,3408 | 0,2987 |
| HistGradientBoosting | 0,2456 | 12,588 | 0,3607 | 0,3092 |
| Extra Trees + EWMA + lag7 | 0,2509 | 12,368 | 0,3456 | 0,3102 |
| Random Forest | 0,2542 | 12,701 | 0,3533 | 0,3056 |
| SVR (RBF) | 0,2556 | **12,220** | 0,4139 | 0,3270 |
| Random Forest + EWMA + lag7 | 0,2558 | 12,780 | 0,3472 | 0,3122 |
| Extra Trees | 0,2608 | 12,298 | 0,3939 | 0,3481 |
| CART hồi quy | 0,2806 | 14,615 | 0,3740 | 0,3131 |
| Seasonal naive, lag 7 | 0,3213 | 15,577 | 0,4298 | 0,3885 |
| kNN, k=15 | 0,3335 | 16,137 | 0,5804 | 0,4594 |
| Ridge tuyến tính | 0,3981 | 21,736 | 0,5891 | 0,5109 |

Mô hình đã khóa thấp nhất về RMSLE trong ba kỳ ở bảng này. Chênh RMSLE so với LightGBM đơn ở 2025 rất nhỏ (0,00024), vì vậy không nên diễn giải là thắng chắc về thống kê. Nó **không** thấp nhất về MAE 2025: SVR và LightGBM đơn nhỉnh hơn khoảng 0,018 và 0,002 chuyến/zone-ngày. Đến 01–08/2026, hiệu chỉnh online giúp giảm RMSLE so với LightGBM đơn từ 0,3607 xuống 0,3366. [CSV đủ RMSLE và MAE](tables/tlc_green_course_baselines.csv).

![So sánh mô hình, H1 2025](figures/tlc_green_course_baselines_2025_h1.png)

![So sánh mô hình, H2 2025](figures/tlc_green_course_baselines_2025_h2.png)

![So sánh mô hình, tháng 1–9 2026](figures/tlc_green_course_baselines_2026_jan_sep.png)

## Kịch bản 2 — Ablation và kiểm soát độ phức tạp

Giữ nguyên trọng số LightGBM đã khóa, chỉ bật/tắt EWMA và nhánh lag 7. Dòng `LightGBM + lag7` trộn 75% dự báo gốc với 25% lag 7. Dòng cuối trộn 75% LightGBM đã hiệu chỉnh với 25% lag 7. Trạng thái EWMA chạy liên tục từ 01/01/2025 đến 30/09/2026. Đây là phép đánh giá các thành phần đã khóa, không chọn lại kiến trúc từ điểm 2025–2026.

| Thành phần | RMSLE 2025 | MAE 2025 | RMSLE 01–08/2026 | MAE 01–08/2026 | RMSLE 09/2026 |
|---|---:|---:|---:|---:|---:|
| LightGBM | 0,2404 | 12,236 | 0,3607 | 12,588 | 0,3055 |
| LightGBM + EWMA | **0,2332** | **12,158** | **0,3346** | 12,396 | **0,2850** |
| LightGBM + lag7 | 0,2443 | 12,287 | 0,3504 | 12,156 | 0,3026 |
| **LightGBM + EWMA + lag7 (đã khóa)** | 0,2402 | 12,238 | 0,3366 | **12,067** | 0,2950 |

EWMA đơn có RMSLE tốt hơn model đã khóa trên cả ba kỳ; blend giúp MAE 01–08/2026 nhưng làm RMSLE cao hơn EWMA đơn. Đây là đánh đổi thật, không được trình bày rằng mọi thành phần đều cải thiện mọi metric. Cấu hình blend 0,75 được chọn trên Q2/2024 trước các kỳ đánh giá này. [CSV ablation](tables/tlc_green_course_ablation.csv).

![Ablation, H1 2025](figures/tlc_green_course_ablation_2025_h1.png)

![Ablation, H2 2025](figures/tlc_green_course_ablation_2025_h2.png)

![Ablation, tháng 1–9 2026](figures/tlc_green_course_ablation_2026_jan_sep.png)

Độ phức tạp cây được chọn bằng Q1/2024, sau khi fit 2023. Bảng nhỏ dưới đây là bốn điểm đại diện trong grid 18 cấu hình, không phải bốn lượt fit thêm trên test:

| Số cây | Số lá tối đa | Min mẫu/lá | Train 2023 RMSLE | Q1/2024 RMSLE |
|---:|---:|---:|---:|---:|
| 100 | 7 | 30 | 0,2184 | 0,2586 |
| **300** | **15** | **15** | 0,1641 | **0,2492** |
| 300 | 31 | 30 | 0,1432 | 0,2580 |
| 600 | 31 | 15 | **0,1048** | 0,2592 |

600 cây làm train thấp hơn nhiều mà Q1 không cải thiện; đây là dấu hiệu rủi ro overfitting tương đối. 100 cây/7 lá yếu hơn cả train lẫn Q1, phù hợp với giới hạn biểu diễn. Chênh lệch theo thời gian cũng ảnh hưởng khoảng cách train–validation, nên bảng này không chứng minh riêng tác động overfitting. [CSV grid đại diện](tables/tlc_green_course_hyperparameters.csv).

## Kịch bản 3 — Mốc dừng train và độ bền theo thời gian

Giữ đúng LightGBM 300 cây/15 lá/min 15, chỉ đổi mốc kết thúc dữ liệu train: 2023, H1/2024, hết 2024. Đo cùng 2025 và 2026. Đây là LightGBM **chưa** hiệu chỉnh để tách lợi ích của dữ liệu mới khỏi EWMA/blend; tất cả mốc đều trước 2025.

| Train đến | RMSLE 2025 | MAE 2025 | RMSLE 01–08/2026 | RMSLE 09/2026 |
|---|---:|---:|---:|---:|
| 12/2023 | 0,3069 | 14,754 | 0,4624 | 0,4093 |
| 06/2024 | 0,2760 | 13,305 | 0,4081 | 0,3661 |
| **12/2024** | **0,2404** | **12,236** | **0,3607** | **0,3055** |

Thêm dữ liệu gần kỳ dự báo giúp rõ rệt hơn việc đổi tiểu cấu hình. 2026 vẫn khó hơn 2025, kể cả khi dùng mốc train mới nhất. Không gọi các đỉnh lỗi theo tháng là biến cố được xác minh. [CSV mốc train](tables/tlc_green_course_train_cutoff.csv); [CSV điểm theo tháng và std](tables/tlc_green_course_monthly_std.csv).

![Mốc train, H1 2025](figures/tlc_green_course_train_cutoff_2025_h1.png)

![Mốc train, H2 2025](figures/tlc_green_course_train_cutoff_2025_h2.png)

![Mốc train, tháng 1–9 2026](figures/tlc_green_course_train_cutoff_2026_jan_sep.png)

## Giới hạn khi thuyết trình

Ba kịch bản dự báo số lượt pickup Green Taxi sẽ phát sinh tại 12 zone NYC. Nhãn chỉ được tính sau ngày dự báo từ các bản ghi chuyến hợp lệ, nên không suy ra nhu cầu chưa được phục vụ. TLC phát hành file theo tháng có độ trễ; hiệu chỉnh online hằng ngày chỉ khả thi với log chuyến nội bộ. Đã xem kết quả 2025–2026 trước khi thiết kế các thí nghiệm mở rộng, nên lợi thế được báo cáo là bằng chứng hồi cứu, chưa phải bảo đảm trên thời gian tương lai. [Báo cáo chọn kiến trúc](TLC_ARCHITECTURE_SELECTION.md) giải thích quy tắc chọn theo 2024 và hash model đã khóa.
