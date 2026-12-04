# Giao thức xác nhận theo thời gian: Green Taxi 01–08/2026

Giao thức này được viết **trước khi tải và đọc nhãn 2026**. Nguồn là [TLC Trip Record Data](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), tám tệp Green Taxi tháng 01–08/2026 đang được TLC liệt kê. Tháng 09/2026 chưa tải được tại lúc lập giao thức. Chỉ dùng tám tháng đầy đủ; không cắt một tháng đang cập nhật.

## Đóng băng lựa chọn

- Giữ đúng 12 khu vực được chọn bằng tổng chuyến của **train 2023**; không chọn lại từ 2026.
- Giữ nguyên file LightGBM đã fit trên 2023, tập feature và tham số Kalman chọn ở H1/2024. Không huấn luyện, chỉnh tham số hoặc chọn mô hình theo 2025/2026.
- Đối chiếu SHA-256 của khóa chọn mô hình, mã nguồn và mô hình trước dự báo 2026; dữ liệu 2026 có manifest URL/thời điểm/hash riêng.
- Test 2025 đã được quan sát và báo cáo trước lần này. Vì vậy 2026 là **kiểm tra thời gian mới với mô hình đã khóa**, không gọi là toàn bộ nghiên cứu được thiết kế mù từ đầu.

## Xử lý dữ liệu và thông tin được phép

Từng tệp tháng được kiểm hash; chỉ giữ pickup đúng tháng và `PULocationID` nguyên trong 1–263. Đếm chuyến theo ngày và zone, dựng lưới ngày × 12 zone từ 01/01 đến 31/08/2026. Chỉ gán 0 khi tệp tháng có mặt, hợp lệ và thực sự không có chuyến được giữ ở zone-ngày đó. Nối đuôi dữ liệu 2025 đã khóa **chỉ để tạo lag/rolling ở đầu 2026**. Đặc trưng ngày $t$ gồm lịch, zone, lag 1/7/28 và rolling 7/28 đã `shift(1)`; không dùng nhãn ngày $t$ hoặc vùng khác cùng ngày. Bộ lọc bắt đầu từ prior $N(0,0)$ ở đầu 2026, dự báo ngày $t$ trước rồi mới cập nhật bằng nhãn của chính zone đó để dự báo $t+1$.

## Phép đo định trước

Đối chiếu seasonal naive (lag 7), LightGBM và LightGBM + Kalman trên **cùng toàn bộ zone-ngày 2026**. Metric chính: RMSLE trên `log1p(count)`; phụ: MAE số chuyến, chênh lệch RMSLE theo 12 zone và theo tám tháng, khoảng bootstrap ghép cặp theo khối 28 ngày với 2.000 lần rút mẫu. Giữ kết quả dù Kalman kém baseline. Không dùng phép đo này để đổi bộ dữ liệu, zone, tham số hay kiến trúc trong báo cáo xác nhận.

## Giới hạn diễn giải

TLC công bố tệp tháng có độ trễ; dự báo với phản hồi hằng ngày mô phỏng log nội bộ của đơn vị vận hành. Số chuyến thực hiện không bằng mọi nhu cầu chưa được phục vụ. Tập 2026 là cùng thành phố và loại dịch vụ, nên xác nhận độ bền theo **thời gian**, không chứng minh chuyển miền sang thành phố khác.
