# NamInsight

[English](README.md) · [Kiến trúc](docs/ARCHITECTURE.md) · [Đánh giá](evals/README.md) · [Chính sách dữ liệu](SECURITY.md) · [Phát hành](docs/RELEASE.md)

NamInsight nhận câu hỏi tiếng Việt hoặc tiếng Anh về đơn hàng, khách mua và hỗ trợ. Bạn xem chỉ số, bộ lọc, câu SQL và tham số trước khi duyệt. Câu trả lời, bảng, biểu đồ và CSV cùng tham chiếu một kết quả.

Bản **1.0.0rc1** dành cho một người sử dụng trên máy tin cậy. Dữ liệu đi kèm là giả lập, không cần khóa API hay tải model để chạy thử.

![Từ câu hỏi đến kết quả và biểu đồ trong NamInsight](docs/media/walkthrough.gif)

## Chạy ngay

Trong thư mục dự án, dùng [uv](https://docs.astral.sh/uv/) và Python 3.12–3.14. Lần đầu cần mạng để cài thư viện.

```sh
uv run --locked naminsight demo
```

> Tổng giá trị đơn hoàn tất của khách có phiếu hỗ trợ đang mở là bao nhiêu?

**300 đơn vị mẫu.** Một khách có hai đơn 100 và 200 cùng ba phiếu mở. Nếu nối trực tiếp từng đơn với từng phiếu, tổng sẽ bị nhân ba thành 900. NamInsight kiểm tra khách có phiếu mở bằng `EXISTS`, sau đó đối chiếu bằng `IN` trong cùng câu lệnh. Chỉ kịch bản CLI cố định này tự duyệt trên dữ liệu SQLite trong bộ nhớ.

Để dùng giao diện web và PostgreSQL, chạy Docker Compose v2.

```sh
docker compose up --build --wait
```

Vào [127.0.0.1:8000](http://127.0.0.1:8000), chọn **Tổng giá trị đơn hàng**, kiểm tra phạm vi rồi bấm **Duyệt truy vấn**. Mở **Cách tính** để xem chứng cứ. Gõ `/history` để xem lại kết quả hoặc `/review` để mở lại lệnh đang chờ. Dừng bằng `docker compose down` để giữ dữ liệu. Nếu không dùng container, chạy `make web` khi chưa đặt DSN để thử bằng SQLite.

[Màn hình chính](docs/media/workspace.png) · [Biểu đồ](docs/media/chart.png) · [Điện thoại](docs/media/mobile.png) · [Thiết lập, sao lưu và phục hồi](docs/DATABASE.md)

## Những câu nên thử

| Câu hỏi | Kết quả trên dữ liệu mẫu |
| --- | --- |
| Có bao nhiêu đơn hoàn tất? | 3 |
| Bình quân giá trị mỗi đơn hoàn tất? | 266,67 đơn vị mẫu |
| What percentage of support tickets are resolved? | 1 trong 4, tức 25% |
| Plot a bar chart of order counts by status. | 1 đơn hủy, 3 đơn hoàn tất |
| So sánh tổng giá trị đơn hoàn tất tháng 1 và tháng 2 năm 2025. | Từ 100 lên 700. Số đơn đóng góp +225, giá trị bình quân đóng góp +375 |
| Mất bao lâu để giải quyết một phiếu hỗ trợ? | Thiếu thời điểm tạo và đóng phiếu |

[Danh mục](catalog/README.md) có bảy chỉ số gồm số đơn, tổng giá trị, bình quân mỗi đơn, bình quân mỗi khách mua, số người mua khác nhau, số phiếu đang mở và tỷ lệ giải quyết. Có thể nhóm theo một chiều, lọc theo thời gian đặt đơn, trạng thái, hạng khách hiện tại và điều kiện có phiếu mở. Phân rã giữa hai tháng liền kề chỉ giải thích chênh lệch về mặt số học.

**Đọc kỹ phạm vi trước khi duyệt.** Cách diễn đạt mới có thể khiến hệ thống bỏ sót điều kiện hoặc từ chối nhầm. Việc xác minh phép tính không đủ để bảo đảm hệ thống hiểu đúng ý người hỏi.

## Dùng dòng lệnh

```sh
uv run --locked naminsight --thread sales ask "How many completed orders?"
uv run --locked naminsight --thread sales history
```

Nhập `y` để duyệt. Dùng `--thread sales show RUN_ID` để đọc lại kết quả hoặc `--thread sales resume RUN_ID` để duyệt tiếp sau gián đoạn. Lệnh chờ có hiệu lực 5 phút, kết quả lưu mặc định 24 giờ. Web cấp phạm vi mới cho mỗi phiên. Dùng CLI nếu cần đọc lại sau khi khởi động lại máy chủ.

## Chọn chế độ

Cấu hình qua biến môi trường theo [.env.example](.env.example). Nếu có `NAMINSIGHT_DSN_FILE` hoặc `NAMINSIGHT_DSN`, ứng dụng dùng PostgreSQL ngay cả ở chế độ quy tắc. Compose đi kèm cấp riêng tài khoản chỉ đọc.

| `NAMINSIGHT_MODE` | Cấu hình | Mức kiểm thử |
| --- | --- | --- |
| `demo` | Mặc định, quy tắc trên máy | SQLite và PostgreSQL 15 |
| `local` | `NAMINSIGHT_BASE_URL` và `NAMINSIGHT_MODEL`, máy chủ tương thích JSON Schema | Đã thử Qwen3-4B-Instruct-2507 Q4_K_M qua llama.cpp |
| `cloud` | HTTPS, tên model và `NAMINSIGHT_API_KEY_FILE` | Chỉ giả lập giao thức |

```sh
NAMINSIGHT_MODE=local NAMINSIGHT_BASE_URL=http://127.0.0.1:8080/v1 \
NAMINSIGHT_MODEL=qwen-local make web
```

Ở chế độ có model, câu hỏi gốc, ngày tham chiếu và lựa chọn đã chuẩn hóa của lượt trước có thể được gửi đến máy chủ model **trước khi duyệt SQL**. Hệ thống không gửi các hàng kết quả cho model. Giao diện chưa có xác thực tài khoản. Giữ ứng dụng trên máy cục bộ và đọc [SECURITY.md](SECURITY.md) trước khi đổi nguồn dữ liệu.

## Kiểm thử và đóng gói

| Lệnh | Nội dung |
| --- | --- |
| `make check` | Ruff, định dạng và mypy |
| `make test` | Kiểm thử ngoại tuyến |
| `make postgres` | Bộ đầy đủ với PostgreSQL tạm trên Linux và Podman hoặc Docker |
| `make eval` | Chấm các bộ câu hỏi song ngữ, mỗi câu ba lượt |
| `make build` | Gói nguồn, wheel, danh mục thành phần Python và mã kiểm tra SHA-256 |

Đọc [báo cáo chất lượng](evals/README.md) để phân biệt điểm lần đầu và điểm sau tinh chỉnh. [Đo tải](evals/LATENCY.md) và [đo truy vấn trên 120.004 đơn](evals/SCALE.md) ghi rõ điều kiện đo. [Báo cáo gốc](docs/research/2026-12/README.md) và [kế hoạch ban đầu](docs/KE_HOACH_1.0.md) lưu lại cơ sở thiết kế bản 1.0.

[Đóng góp](CONTRIBUTING.md) · [Thay đổi](CHANGELOG.md) · [Apache-2.0](LICENSE)
