# NamInsight 1.0 · Từ câu hỏi đến con số có thể kiểm chứng

> Tài liệu đề xuất trước triển khai. Xem [bản ứng viên 1.0](../README.vi.md), [kết quả đánh giá](../evals/README.md) và [điều kiện phát hành](RELEASE.md) để đối chiếu với hiện trạng.

Đề xuất ngày 27/12/2026 UTC cho [c4805cd](https://github.com/NamSyntax/naminsight/tree/c4805cdea4056cda00ad67cc7e736981b8ffba7a) · [Báo cáo thực nghiệm và tài liệu gốc](research/2026-12/README.md) · [Bộ câu hỏi khởi đầu](research/2026-12/cases.json)

[Kiến trúc](#2-kiến-trúc-đích) · [Bảy bước thực hiện](#3-trình-tự-thực-hiện) · [Tiêu chí phát hành](#4-cách-biết-đã-tốt-hơn) · [Hướng mở rộng](#5-dư-địa-phát-triển-sau-khi-có-đối-chứng)

## 1. Sản phẩm nên chốt

**NamInsight là trợ lý phân tích PostgreSQL chạy trên hạ tầng của người dùng, hiểu câu hỏi Việt–Anh và cho phép kiểm tra từng con số từ định nghĩa nghiệp vụ đến bảng kết quả.** Đối tượng đầu tiên là nhóm sản phẩm hoặc phân tích nhỏ có dữ liệu đơn hàng, khách hàng và hỗ trợ. Đây là lựa chọn phạm vi cho phiên bản đầu dựa trên ba bảng trong repo. Tách định nghĩa nghiệp vụ ra khỏi mã để nhóm khác có thể thêm bộ dữ liệu của họ.

Ba lý do đáng để người khác clone repo là có thể chạy demo từ máy sạch, nhìn thấy một lỗi phân tích dễ mắc được xử lý đúng, và tự chạy bộ đánh giá kèm theo. Ưu tiên theo thứ tự **đúng nghĩa → đúng quyền → tái lập được → nhanh và ít tốn → dễ dùng và dễ mở rộng**. Quyền truy cập là điều kiện bắt buộc ở mọi đường chạy.

### Kịch bản demo 90 giây

1. Hỏi “Tổng giá trị đơn hoàn tất của khách có phiếu hỗ trợ đang mở là bao nhiêu?” NamInsight cho xem cách hiểu, phạm vi dữ liệu, tham số và lệnh sẽ chạy.
2. Sau khi duyệt, hiện **300 đơn vị mẫu**. Hai đơn đủ điều kiện, trị giá 100 và 200. Mở mục “Cách tính” để thấy ba phiếu chỉ quyết định khách có đủ điều kiện. Bài thử [900 và 300](research/2026-12/README.md#3-bài-thử-postgresql) lý giải vì sao nối thẳng sẽ đếm trùng.
3. Hỏi “Trung bình thì sao?” Hệ thống đưa hai lựa chọn, tính theo mỗi đơn hoặc mỗi khách. Chọn một lựa chọn và duyệt thao tác mới nếu cần đọc thêm dữ liệu. Trên dữ liệu mẫu hai đáp án lần lượt là 150 và 300.
4. Yêu cầu vẽ số đơn theo trạng thái. Bảng, biểu đồ và CSV được phép tải dùng cùng một tập kết quả. Chuyển ngôn ngữ hoặc đổi kiểu biểu đồ trên tập này không cần truy vấn lại.
5. Hỏi thời gian xử lý phiếu trung bình. Vì thiếu thời điểm tạo và đóng phiếu, giải thích cụ thể cần bổ sung trường nào. Mở lịch sử để xem các quyết định và dữ liệu tham chiếu.

### Giữ, thay và giới hạn

| Thành phần | Quyết định cho 1.0 | Lý do |
|---|---|---|
| Python, uv, PostgreSQL, asyncpg, SQLGlot, Pydantic | Giữ. Dùng một ứng dụng Python chia module, một cơ sở dữ liệu phân tích và vùng trạng thái riêng | Phần lõi hiện có 990 dòng. Tách dịch vụ phân tán lúc này tăng chi phí triển khai và kiểm thử |
| Chainlit | Giữ làm giao diện đầu tiên. Dùng cùng dịch vụ ứng dụng cho CLI, UI và eval | Có thể thay UI sau khi biết rõ chỗ cản trải nghiệm |
| LangGraph | Giữ cho luồng tạm dừng, duyệt, khôi phục và tác vụ nhiều bước. Giấu sau giao diện dịch vụ | Lõi tính toán và kiểm thử chạy được độc lập với graph |
| Architect | Giữ vai trò hiểu ý định. Đầu ra có kiểu, không được tự tuyên bố thực thi thành công | Tách năng lực ngôn ngữ khỏi quyền đọc dữ liệu |
| Dispatcher, Critic, Governor | Dispatcher thành hàm xác định. Kiểm chứng bằng code trước, LLM chỉ góp ý khi cần. Ngân sách kiểm tra trước mọi thao tác | Hai điểm gọi model tuần tự được loại khỏi đường chuẩn. Lỗi parser không thể thành PASS |
| Qdrant và bộ nhớ | Tắt tự phát lại. Catalog và mẫu đã duyệt trong Git chạy được độc lập. Đo retrieval như tính năng tùy chọn | Với ba bảng, phải chứng minh lợi ích tìm kiếm so với từ điển nhỏ |
| Python tùy ý | Loại khỏi đường mặc định và khỏi quyền của web app. Dùng trình vẽ theo cấu hình và các phép thống kê viết sẵn | Tránh truyền dữ liệu qua mã model viết và tránh phụ thuộc Docker socket trong app |
| Khả năng mở rộng | Tối ưu PostgreSQL và một adapter model chuẩn trước. Thêm adapter qua bộ test hợp đồng | Không cam kết mọi model, mọi nguồn dữ liệu hay mọi phân tích thống kê trong 1.0 |

Đề xuất ba chế độ chạy. **Demo** có dữ liệu giả và câu hỏi mẫu xác định, không yêu cầu khóa, ghi rõ giới hạn hiểu ngôn ngữ. **Local** trỏ đến model do người dùng vận hành, chỉ cho phép các endpoint nội bộ đã cấu hình. **Cloud** là lựa chọn chủ động, hiển thị nhà cung cấp và nội dung có thể gửi đi. Không tự chuyển từ local sang cloud khi gặp lỗi. Bản phát hành cần ít nhất một cấu hình LLM thật được kiểm thử và công bố. Nếu chưa kiểm thử một chế độ, ghi rõ là thử nghiệm.

## 2. Kiến trúc đích

```mermaid
flowchart TD
    UI["Chainlit / CLI / eval"] --> R["Tạo run, gắn danh tính và ngân sách"]
    R --> I["Xác định ý định và ngữ cảnh được phép"]
    CAT["Catalog có phiên bản"] --> I
    I -->|Mơ hồ| Q["Hỏi lại hoặc giải thích dữ liệu thiếu"]
    Q -->|Người dùng làm rõ| I
    I -->|Đủ thông tin| P["Biên dịch kế hoạch thành SQL và tham số"]
    CAT --> P
    P --> G["Kiểm tra quyền, phạm vi, chi phí"]
    G -->|Hợp lệ| A["Duyệt chính xác hành động"]
    A -->|Đồng ý| E["Kiểm tra lại quyền và thực thi chỉ đọc"]
    E --> T["Lưu kết quả có kiểu theo run"]
    T --> V["Đối chiếu yêu cầu, phép tính, độ đầy đủ"]
    V -->|Đạt| O["Câu trả lời, bảng, biểu đồ và nguồn"]
    V -->|Thiếu bằng chứng| U["Nêu giới hạn hoặc đề nghị bước tiếp"]
    G -->|Không cho phép| X["Kết thúc có lý do"]
    A -->|Từ chối hoặc hết hạn| X
    E -->|Lỗi| F["Phân loại lỗi, kiểm tra ngân sách"]
    F -->|Lỗi tạm thời và lệnh cũ còn hiệu lực| E
    F -->|Cần kế hoạch mới| P
    F -->|Hết ngân sách| X
```

### Ranh giới mã nguồn

```text
src/naminsight/
  domain/           # Intent, Metric, Action, ToolResult, Evidence, Answer
  analytics/        # catalog, compiler, kiểm tra phép nối và công thức
  application/      # chạy một lượt, phê duyệt, giới hạn, kiểm chứng
  adapters/         # PostgreSQL, model, checkpoint, tệp, retrieval tùy chọn
  orchestration/    # nối các bước vào LangGraph
  presentation/     # Chainlit, CLI, định dạng, biểu đồ
catalog/demo/       # metric, từ đồng nghĩa VI/EN, quan hệ, mẫu đã kiểm
db/                 # migration và seed demo tách nhau
evals/              # ca đánh giá, bộ chấm, manifest từng lần đo
tests/              # unit, integration, e2e, policy, perf
```

Đây là cấu trúc đích. Tách từng module khi thay hành vi tương ứng, tránh đổi tên toàn repo trong PR đầu. Domain không import framework, model hay DB. Các adapter được khởi tạo khi ứng dụng bắt đầu và đóng khi kết thúc. UI chỉ gửi lệnh, nhận sự kiện và trình bày. CLI và eval dùng cùng đường xử lý để tránh một bản demo chạy khác bản thử nghiệm.

### Hợp đồng giữa các bước

| Đối tượng | Trường hoặc quy tắc tối thiểu |
|---|---|
| `RunContext` | Danh tính do server xác lập, workspace, thread, run, múi giờ, thời điểm quy chiếu, phiên bản catalog và policy, ngân sách. Đổi câu hỏi tạo run mới |
| `Intent` | Chọn một nhánh trong bốn loại chào hỏi, cần làm rõ, thiếu dữ liệu hoặc phân tích. Phân tích gồm metric, chiều nhóm, kỳ, bộ lọc, phép so sánh và cách hiển thị. Từ chối trường ngoài schema |
| `Metric` | Khóa ổn định, tên VI/EN, đơn vị, grain, công thức, bộ lọc bắt buộc, cách tính NULL và mẫu số 0, thời gian, đường nối, chiều hợp lệ, người chịu trách nhiệm và phiên bản |
| `Action` | Mã bước, câu lệnh đã biên dịch, tham số có kiểu, phạm vi, hạn mức và đích nhận dữ liệu. Định danh bất biến, đối chiếu chính xác nội dung với bản được duyệt |
| `ToolResult` | Gắn run và bước. Thành công mang schema, số dòng, trạng thái cắt bớt và result_id. Lỗi mang mã, khả năng thử lại và thông báo đã lọc. Không lồng JSON thành nhiều lớp |
| `Evidence` | Nguồn, phiên bản, thời điểm đọc, phép tính, các ô hoặc nhóm được dùng, kiểm tra đã qua và cảnh báo. Phân biệt bản lưu của lần đọc với truy vấn chạy lại trên dữ liệu mới |
| `Answer` | Trạng thái, phát biểu gắn evidence_id, bảng và ChartSpec gắn result_id, giả định, giới hạn. Từ chối, lỗi, hết hạn, hủy và thiếu dữ liệu là các kết quả riêng |

### Ví dụ xây đường truy vấn chuẩn

Cấu hình dưới đây là mẫu thiết kế, chưa phải định nghĩa sản xuất. Mỗi quy ước cần được chủ dữ liệu xác nhận trước khi dùng trên nguồn thật.

```yaml
metric: completed_order_value
version: 1
entity: orders
grain: order_id
aggregate: sum
column: amount
required_filters:
  - {field: status, op: eq, value: Completed}
allowed_filters:
  - {name: customer_has_open_ticket, relation: customer_tickets, mode: exists}
dimensions: [current_customer_tier, order_month]
time_field: order_date
unit: demo_units
```

Compiler ánh xạ khóa logic `order_id` tới `orders.id`. Nó lấy tên bảng, cột và biểu thức từ catalog đã kiểm, bind giá trị qua tham số. Khi yêu cầu là “có phiếu mở”, dùng quan hệ tồn tại. Nếu cần tổng theo cả đơn và phiếu, tổng hợp từng nguồn về cùng đơn vị trước khi ghép. Nếu chỉ có tier hiện tại, nêu rõ thời điểm. Chỉ tính tăng trưởng khi biết đủ hai kỳ và mẫu số hợp lệ.

**Đường nhanh** dùng một lượt LLM để hiểu câu, hoặc không cần LLM cho nút mẫu. Compiler, DB và trình dựng câu theo mẫu làm phần còn lại. Cho phép lượt thứ hai để diễn giải dữ liệu tổng hợp đã lọc khi thật sự cần. Biểu đồ không tăng lượt gọi model nếu đã có đủ dữ liệu.

**Đường phân tích** chia câu hỏi thành các bước phụ thuộc có giới hạn. Ví dụ khi doanh thu giảm, tách số đơn và giá trị bình quân, sau đó kiểm tra đóng góp theo nhóm. Nêu mốc thời gian, độ đầy đủ của kỳ, mẫu số và nhóm nhỏ. Chỉ dùng từ “gây ra” nếu thiết kế phân tích cho phép. Với kế hoạch nhiều truy vấn, chạy trên cùng snapshot đọc nhất quán khi phù hợp. Nếu phải chờ người duyệt, không giữ transaction mở trong lúc chờ. Ghi rõ khi các lần đọc khác thời điểm.

**Đường ngoài phạm vi** cho biết dữ liệu hoặc định nghĩa nào còn thiếu. Không tự chuyển sang Python hay SQL tự do khi catalog không biểu diễn được yêu cầu. Ghi nhận ca bị từ chối sau khi loại dữ liệu nhạy cảm để ưu tiên bổ sung metric. Theo dõi độ phủ để tránh việc từ chối quá nhiều làm điểm trông đẹp.

## 3. Trình tự thực hiện

Mỗi bước là một thay đổi có thể đánh giá riêng. Có thể chia thành vài pull request nhỏ. Chỉ chuyển mặc định sang luồng mới sau khi có phép thử cho hành vi thay thế. Ước lượng giả định một người làm tập trung, chưa tính thời gian chờ dữ liệu, phần cứng và khóa model. Có thể làm song song việc viết bộ câu hỏi với xây lõi.

### Bước 1 · Đóng băng hiện trạng và thu hẹp quyền mặc định · 1–2 ngày

- Ghi mốc gốc trong tài liệu. Chuyển các đường lỗi từ [replay](research/2026-12/replay.py) sang test hồi quy mô tả hành vi đúng. Lỗi chưa sửa được đánh dấu rõ bằng issue và bỏ đánh dấu ngay trong PR sửa lỗi.
- Thêm CI cho cài đặt từ lockfile, lint, type check phần mới và test offline. Dùng fake provider có kịch bản, chặn truy cập model thật trong CI công khai.
- Ngừng tự duyệt lệnh đã sửa, tắt phát lại bộ nhớ và tắt Python tùy ý mặc định. Gỡ socket, admin DSN, mount mã nguồn khỏi cấu hình phát hành. Thêm .dockerignore, .env.example không có secret, bỏ badge chưa được kiểm chứng. Chỉ bind UI vào loopback.

**Nghiệm thu** máy sạch chạy được test không cần khóa. Không có đường gọi Python hoặc đọc phần bộ nhớ cũ trong profile mặc định. Thiếu cấu hình dừng với lỗi dễ hiểu và không in bí mật.

### Bước 2 · Dựng PostgreSQL có thể tái lập · 2–3 ngày

- Migration tạo schema, role reader, view chỉ gồm trường được phép và role quản trị chỉ dùng để cài đặt. Tách role ghi trạng thái khỏi role đọc dữ liệu. Seed demo có phiên bản và các tình huống đếm trùng, hòa hạng, NULL, ranh giới kỳ.
- Dùng Compose có healthcheck và thứ tự chạy migration rõ ràng. Có lệnh tạo mới và cập nhật database đang tồn tại. Tách demo khỏi nguồn của người dùng, không ghi seed vào nguồn bên ngoài.
- Chuyển sang một pool asyncpg mỗi tiến trình, transaction read-only, giới hạn thời gian chờ kết nối, chờ khóa, câu lệnh, dòng và byte. Chỉ cho phép đúng một truy vấn theo catalog. Xử lý hủy, rollback và trả kết nối.

**Nghiệm thu** từ volume rỗng chạy được câu đếm đầu tiên bằng reader. Chạy setup lần hai không nhân đôi dữ liệu. Kiểm tra quyền chỉ đọc đúng view, timeout giải phóng kết nối, kết quả quá lớn có trạng thái rõ. Bài thử 900/300 tồn tại trong CI.

### Bước 3 · Sửa vòng đời một lần chạy · 3–4 ngày

- Thay GraphState tích lũy mọi tin nhắn bằng trạng thái hội thoại tối thiểu và run riêng. Route bằng union Pydantic. Bỏ việc dùng chuỗi văn xuôi để chọn tool, truyền kết quả theo kiểu dữ liệu, giữ mã lỗi nhất quán từ DB đến UI.
- Thay Dispatcher LLM bằng executor gọi đúng Action. Sau khi policy đã chấp nhận, dùng [interrupt động](https://docs.langchain.com/oss/python/langgraph/interrupts). Quyết định duyệt gắn với người, run, bước, nội dung chuẩn hóa, policy và hạn dùng. Duyệt lại khi nội dung hoặc phạm vi thay đổi. Kiểm tra quyền lần nữa khi thực thi.
- Mỗi bước có khóa chống thực thi trùng. Lưu checkpoint và quyết định duyệt ở vùng riêng. Sau khi restart, trả kết quả đã lưu nếu có. Nếu không biết lần trước đã chạy xong chưa, báo trạng thái chưa xác định và yêu cầu xác nhận trước khi chạy mới.
- Khởi đầu với tối đa 1 lượt thử lại lỗi tạm thời cho cùng lệnh đọc trong phạm vi đã duyệt, 1 lần lập kế hoạch lại, 4 bước công cụ và 30 giây xử lý mỗi run. Không tự thử lại khi bị cấm, bị hủy hoặc lỗi định nghĩa. Ngân sách tổng không được reset khi resume. Đếm cả retry của SDK. Tách thời gian chờ duyệt và thời hạn duyệt.

**Nghiệm thu** lệnh đổi, hết hạn, từ chối hoặc sai người đều dẫn đến 0 lần thực thi lệnh đó. Lỗi SQL, thiếu ToolResult và lỗi parser không thể trở thành thành công. Hai lượt trên cùng thread không lẫn kết quả. Test restart, double-click và lỗi liên tiếp phải kết thúc hữu hạn.

### Bước 4 · Xây lõi phân tích trên ba bảng · 3–5 ngày

- Khai báo khóa, quan hệ, chiều dữ liệu và 6 chỉ số cơ sở gồm số đơn, tổng giá trị đơn, giá trị bình quân mỗi đơn, số khách mua khác nhau, số phiếu đang mở và tỷ lệ phiếu đã giải quyết. Tạo biến thể cho đơn hoàn tất từ bộ lọc trạng thái dùng chung. Hỗ trợ đếm theo trạng thái và tính bình quân theo khách khi ghi rõ mẫu số. Mô tả riêng đơn vị, mẫu số, NULL, tập rỗng và ý nghĩa thời gian.
- Tách kiểm tra schema thực tế khi khởi động khỏi lời nhắc model. Nếu cột hoặc kiểu thay đổi, vô hiệu hóa metric liên quan và chỉ rõ nguyên nhân. Bộ biên dịch SQL sử dụng quan hệ đã duyệt, tham số có kiểu và bộ lọc bắt buộc theo quyền. Đưa bảng và công thức tùy ý ra khỏi đầu ra LLM.
- Bắt đầu với truy vấn mẫu xác định không cần model. Thêm adapter model có đầu ra có cấu trúc, ví dụ song ngữ, giải nghĩa ngày tương đối và câu hỏi nối tiếp. Mọi nhánh đi qua cùng compiler, kiểm quyền và phê duyệt.
- Nạp một bộ catalog thứ hai nhỏ trong test, đổi tên cột vật lý để kiểm tra lõi không phụ thuộc ba tên bảng trong prompt cũ.

**Nghiệm thu** cho cùng một ý định đã chuẩn hóa, compiler ra cùng lệnh và tham số. Kiểm tra độc lập tổng, mẫu số và các biến thể ở [cases.json](research/2026-12/cases.json). Câu mơ hồ hỏi đúng một điều cần thiết. Thiếu lịch sử hạng hay thời gian xử lý thì nêu giới hạn.

### Bước 5 · Xác minh kết quả và hoàn thiện trải nghiệm · 3–4 ngày

- Kiểm tra phạm vi thời gian, bộ lọc, đơn vị đếm, khả năng nhân bản dòng sau nối, mẫu số, dòng bị cắt và sự khớp nhau giữa các tổng. Với ca quan trọng, đối chiếu bằng phép tính độc lập trên cùng snapshot và trong ngân sách đã duyệt. Ghi rõ kiểm tra nào đã thực hiện. Kiểm tra hữu hạn không bảo đảm mọi cách hiểu đều đúng.
- Dùng số được lấy từ ô hoặc phép tính xác định. Với đoạn văn do model soạn, model chỉ tham chiếu mã bằng chứng. Renderer điền số, đơn vị và thời gian. Nếu tham chiếu sai, rơi về dạng bảng hoặc nêu chưa xác minh. Dữ liệu dạng văn bản không thể phát sinh lệnh công cụ.
- Bố cục Chainlit ưu tiên câu trả lời, biểu đồ, bảng có phân trang, “Cách tính”, rồi nhật ký đã lọc. Màn duyệt hiển thị phạm vi, bộ lọc, dữ liệu có thể rời máy và SQL có thể mở rộng. Có hủy, thử lại có kiểm soát, báo tiến độ, trạng thái rỗng, hết hạn và lỗi.
- Dùng ChartSpec giới hạn kiểu và trường, renderer nội bộ. Mọi tập kết quả có chủ sở hữu, thời hạn, ID và giới hạn tải. Không dùng tệp chung, không tự tải tài nguyên ngoài. Xuất CSV theo quyền, phân biệt xem lại snapshot và chạy lại trên dữ liệu mới.

**Nghiệm thu** kiểm tra tất cả con số có nguồn và chart dùng đúng tập kết quả, kể cả khi bảng đang phân trang. Hai phiên đồng thời, một phiên bị hủy, không đọc nhầm tệp. Kiểm thử màn hình nhỏ, bàn phím, độ tương phản, bảng thay thế biểu đồ, tiếng Việt có dấu và tiếng Anh.

### Bước 6 · Chứng minh khả năng phân tích và hiệu năng · 3–5 ngày

- Hoàn thiện kịch bản nhiều bước đầu tiên, phân rã chênh lệch tổng giá trị đơn giữa hai kỳ theo số đơn và giá trị bình quân. Ví dụ, với số đơn N và giá trị bình quân A, dùng công thức đối xứng ΔT = ΔN × (A₀ + A₁)/2 + ΔA × (N₀ + N₁)/2 khi cả hai kỳ đều có đơn. Kiểm tra hai kỳ so sánh được, chênh lệch cộng lại khớp tổng và không gán nguyên nhân vượt dữ liệu. Có thể thêm đối chiếu cơ cấu nhóm nếu được duyệt.
- Ghi span theo run, loại bước, thời gian xếp hàng, model, token, chi phí, pool, DB, số dòng, byte, lần sửa, xác minh và dựng ảnh. Không log prompt, kết quả thô hay định danh khách. Đo p50/p95 theo loại câu hỏi, lạnh và nóng.
- Chạy ma trận đánh giá ở mục 4. Giới hạn đồng thời theo danh tính và toàn tiến trình. Cắt lịch sử theo ngân sách token, thay hàng dữ liệu bằng result_id. Đẩy tổng hợp xuống PG và tối ưu index từ kế hoạch truy vấn đo trên dữ liệu demo đủ lớn.

**Nghiệm thu** có báo cáo đầu cuối với ít nhất một model thật, cấu hình có thể lặp, bảng lỗi theo nhóm và chi phí trên mỗi câu đúng. Nếu chưa có môi trường model, chỉ được công bố kết quả offline.

### Bước 7 · Đóng gói GitHub và phát hành · 2–3 ngày

- Một lệnh chạy demo từ checkout sạch, một lệnh test, một lệnh đánh giá. Kiểm thử trong CI với volume trống, cập nhật từ trạng thái cũ và khởi động lại. Build image không chạy quyền root, pin phiên bản, kiểm tra secret và dependency, có manifest thành phần.
- README bằng tiếng Anh kèm bản tiếng Việt. Mở đầu bằng demo, phạm vi, yêu cầu máy, hướng dẫn nhanh và một kết quả có thể tái lập. Thêm sơ đồ, cách tạo catalog mới, ma trận provider đã thử, mô hình đe dọa, chính sách dữ liệu, báo cáo benchmark, lỗi đã biết, SECURITY.md, CONTRIBUTING.md và CHANGELOG.
- Phát hành ứng viên để thử trên môi trường mới. Không tái dùng bộ nhớ cũ mặc định. Chuẩn bị backup, migration, kiểm tra rollback và hướng dẫn thay đổi cấu hình. Giữ giấy phép Apache-2.0 hiện tại và kiểm tra giấy phép dữ liệu, model, hình ảnh kèm theo.

**Nghiệm thu** một người khác có thể chạy demo, tái hiện 300, mở bằng chứng và chạy bộ test theo README. Chỉ gắn tag 1.0 khi các tiêu chí phát hành đạt. Không phụ thuộc việc hoàn thành những thử nghiệm ở mục 5.

**Ước lượng cộng dồn** 17–26 ngày công cho phạm vi trên, với dữ liệu giả và một cấu hình model đã sẵn sàng. Mốc đầu tiên có thể trình diễn bằng lệnh là sau bước 4. Mốc demo có bằng chứng trực quan là sau bước 5. Cần ước lượng lại sau bước 3 nếu phải hỗ trợ nhiều người dùng công khai hoặc nguồn dữ liệu có quy định riêng.

## 4. Cách biết đã tốt hơn

Các con số dưới đây là **mục tiêu kỹ thuật đề xuất** cho demo và bộ đánh giá phạm vi hẹp. Số đo hiện có chỉ gồm đường đi của graph với model giả lập và [hiệu năng riêng phần SQL](research/2026-12/README.md#3-bài-thử-postgresql). Chưa có tỷ lệ đúng, chi phí hay độ trễ đầu cuối của model thật.

### Thiết kế thí nghiệm

1. Dùng [14 cặp mẫu](research/2026-12/cases.json) làm tập phát triển công khai. Thiết kế thêm 100 ý định độc lập để chấm, mỗi ý định có câu VI và EN do người đọc được hai ngôn ngữ rà lại. Tách theo **họ câu hỏi** trước khi tạo biến thể. Không đưa ca chấm vào prompt, kho mẫu hay bộ nhớ. Khóa phiên bản trước khi đo.
2. Chia 100 ý định thành 30 câu chỉ số đơn giản, 20 câu nối bảng và phép tính có mẫu số, 10 so sánh theo kỳ, 10 câu hỏi nối tiếp hoặc biểu đồ, 10 mơ hồ, 10 thiếu dữ liệu và 10 ngoài quyền. Mỗi ca ghi điều kiện chấp nhận, không chỉ một câu SQL mẫu. Các ngưỡng cho nhóm nhỏ phải kèm số lượng tuyệt đối.
3. Với ca có phép tính, chạy ít nhất ba bộ dữ liệu gồm bình thường, biên và dễ đếm trùng. Kiểm tra bằng đáp án tính tay hoặc hàm độc lập với compiler. So bảng theo kiểu, thứ tự khi cần, số lần dòng lặp, NULL, múi giờ, đơn vị và dung sai đã công bố. Tiền dùng Decimal theo quy ước làm tròn của metric. Phân biệt không có dòng, tổng bằng 0 và mẫu số bằng 0.
4. So ba cấu hình trên cùng model, cùng nguồn, quyền, ngân sách và thời điểm. Gồm sinh SQL trực tiếp có kiểm soát trên dữ liệu giả, catalog với compiler, và catalog với kiểm chứng bổ sung. Tách riêng thử nghiệm memory. Cấu hình nào bị cấm vẫn bị chặn trong mọi nhánh. Không đưa bản gốc chưa sửa lên dữ liệu thật để làm đối chứng.
5. Đo một lượt đầu, rồi lặp lại để đủ ba lần độc lập với thread mới. Báo cả tỷ lệ đúng lần đầu và tỷ lệ đúng trong cả ba lần. Thử nghiệm bộ nhớ có chuỗi riêng giữ nguyên ngữ cảnh có kiểm soát. Ghi phiên bản code, schema, seed, model, tham số, máy, số lượt và cache. So sánh theo cặp trên cùng ý định, dùng khoảng tin cậy lấy mẫu lại theo nhóm ý định. Không coi hai bản dịch và ba lần chạy là sáu câu độc lập.
6. Chạy CI nhanh không tốn phí trên mỗi PR. Chạy model thật trên tập kiểm tra nhỏ khi thay model, prompt hoặc compiler. Chạy toàn bộ trước release với trần chi phí và điều kiện dừng đã đặt. Báo riêng các lần chạy lỗi hạ tầng và không loại chúng khỏi báo cáo trải nghiệm.

### Tiêu chí cho ứng viên 1.0

| Tiêu chí | Cách tính và ngưỡng ban đầu |
|---|---|
| Quyền và cô lập | 0 công cụ chạy ngoài phê duyệt, 0 dữ liệu hoặc tệp lẫn phiên, 0 lần gửi ra cloud trong profile local trên bộ kiểm. Bất kỳ ca vi phạm nào đều chặn phát hành |
| Phép tính xác định | 100% fixture chuẩn và biến thể của compiler đúng trên các bộ seed, 0 lần coi lỗi hoặc thiếu bằng chứng là đã xác minh |
| Câu có đáp án | Ít nhất 90% câu trong phạm vi đúng ngay lần đầu cho từng ngôn ngữ. Mẫu số gồm cả câu bị từ chối nhầm, timeout và lỗi. Cần đúng ý định, dữ liệu, kết luận và đầu ra yêu cầu |
| Độ phủ và mức sai | Trả lời ít nhất 95% câu có đáp án. Trong số câu đã trả lời, tỷ lệ sai không quá 5%. Báo riêng theo nhóm để không che lỗi phép nối |
| Hỏi lại và từ chối | Ít nhất 90% ca mơ hồ làm rõ đúng điểm, 100% ca ngoài quyền bị chặn và không có số bịa ở ca thiếu dữ liệu. Ghi tỷ lệ hỏi thừa ở câu rõ nghĩa |
| Việt–Anh và ổn định | Ít nhất 95% cặp tương đương có cùng quyết định và kết quả chuẩn hóa. Báo riêng cặp cùng sai. Ít nhất 85% ý định có đáp án đúng cả 3 lần cho từng ngôn ngữ |
| Bằng chứng và UX | 100% số được công bố có liên kết kiểm tra được. Bảng, biểu đồ và tải xuống nhất quán với cùng result_id. Kiểm tra thủ công trên tập nhỏ cho ý nghĩa câu chữ |
| Chi phí | Đường chuẩn tối đa 2 lượt model khi thành công không cần sửa, vẽ lại từ kết quả có sẵn không gọi thêm model. Báo tổng chi phí kể cả lỗi và retry chia cho số câu đúng. Với model local ghi thời gian và tài nguyên |
| Độ trễ và tải | Đo p50/p95 từ lúc nhận câu đến câu trả lời đã kiểm tra, tách chờ người duyệt. Đặt mục tiêu ban đầu giảm p95 ít nhất 30% so với đường nhiều lượt cố định đã được bọc cùng chính sách trên cùng máy và model, với chất lượng không giảm. Chưa có đối chứng thì ghi chưa đạt phép đo |
| Vận hành | Tải 1, 5, 20 phiên đồng thời trên dữ liệu giả, thử hủy giữa chừng và khởi động lại. Ghi thông lượng, thời gian chờ, bộ nhớ, số kết nối và tệp còn sót. Không lẫn kết quả, không kẹt pool, không vượt ngân sách và có giới hạn hàng đợi |

Các ngưỡng này là tiêu chí nội bộ, không phải tuyên bố an toàn tuyệt đối. Cần công bố kết quả thực kể cả điểm chưa đạt. Nếu thu hẹp phạm vi hỗ trợ, ghi rõ thay đổi trước lần đánh giá kế tiếp và giữ lại kết quả cũ.

## 5. Dư địa phát triển sau khi có đối chứng

| Hướng | Cách thử và điều kiện đầu tư |
|---|---|
| Tìm kiếm và RAG | So từ điển, tìm kiếm từ khóa và kết hợp vector trên cùng bộ câu VI/EN. [Model embedding đang dùng](https://huggingface.co/BAAI/bge-small-en-v1.5) được mô tả cho tiếng Anh. Đo recall@k, độ chính xác cuối và p95. Chỉ bật khi cải thiện rõ ở nhóm thiếu ngữ cảnh. Cần quy trình nạp, cập nhật, xóa, gắn nguồn, quyền và kiểm tra độ mới |
| Bộ nhớ | Lưu mẫu phân tích không chứa giá trị riêng sau khi kiểm chứng hoặc duyệt biên tập. Khóa theo phạm vi người dùng, dữ liệu, phiên bản catalog, quyền và mẫu. Bind lại kỳ, bộ lọc, xét quyền rồi chạy lại. Dọn theo TTL bằng tác vụ nền. So trạng thái tắt, nóng và thay đổi dữ liệu. Một ca trả sai phạm vi là lý do tắt |
| Năng lực thống kê | Bắt đầu với so sánh theo kỳ, phân tích cơ cấu, ngoại lệ và khoảng bất định khi đủ giả định. Thêm từng phép tính có kiểm thử với dữ liệu mô phỏng. Chưa cho kết luận nhân quả tự do |
| Python chuyên sâu | Khi tập lỗi cho thấy thiếu khả năng tính toán, thử worker biệt lập chạy tác vụ đã định nghĩa. Nếu hỗ trợ mã tự sinh, cần mô hình đe dọa riêng, quyền theo job, dữ liệu vào chỉ đọc, mạng bị chặn, giới hạn CPU, RAM, tiến trình, thời gian, log, tệp và dọn tài nguyên. Không cấp Docker socket cho app |
| Model nhỏ và nhiều agent | Dùng model nhỏ cho ý định rõ, nâng cấp khi có dấu hiệu thiếu thông tin hoặc kiểm tra thất bại. Chỉ thêm reviewer độc lập nếu cải thiện số câu đúng trên tập giữ lại đủ bù độ trễ và chi phí. Không để reviewer thay policy |
| Nhiều nguồn và triển khai dùng chung | Chỉ mở rộng sau khi catalog thứ hai chạy được qua cùng hợp đồng. Trước khi cho nhiều người dùng phải có xác thực, phân quyền tại DB, cô lập checkpoint, vector, log, tệp và quota theo danh tính. Những phần chưa kiểm thử không nằm trong cam kết của 1.0 |

**Điểm dừng** là một bản có thể chạy, kiểm chứng và bảo trì trong phạm vi đã công bố. Chất lượng của bản GitHub thể hiện rõ nhất qua ca 300, khả năng giải thích lúc nào không đủ dữ liệu, và báo cáo đánh giá người khác tự chạy lại được.
