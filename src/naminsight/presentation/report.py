"""One evidence source for the CLI, UI, charts, downloads and paginated tables."""

import csv
import io
import json
from datetime import UTC, datetime

from naminsight.analytics import Catalog
from naminsight.application.runs import Evidence, Run
from naminsight.domain import Cell, DataError

PAGE_SIZE = 10
MESSAGES = {
    "web_login_required": (
        "Hãy đăng nhập qua giao diện web.",
        "Web account mode is active. Please sign in through the web app.",
    ),
    "authentication_required": ("Hãy đăng nhập lại.", "Please sign in again."),
    "role_restricted": (
        "Tài khoản xem chỉ được đếm đơn theo thời gian và trạng thái.",
        "Viewers can count orders by date and status only.",
    ),
    "missing_schema": (
        "Nguồn dữ liệu thiếu cột hoặc kiểu dữ liệu cần thiết.",
        "Check the view columns and types for this measure.",
    ),
    "database_timeout": (
        "Truy vấn quá hạn. Hãy thử một khoảng thời gian ngắn hơn.",
        "The query timed out. Try a smaller date range.",
    ),
    "database_unavailable": ("Chưa kết nối được cơ sở dữ liệu.", "The database is unavailable."),
    "model_unavailable": ("Chưa kết nối được mô hình.", "The model is unavailable."),
    "model_invalid": (
        "Không đọc được phản hồi của mô hình.",
        "The model returned an invalid selection.",
    ),
    "result_limit": (
        "Quá nhiều dữ liệu. Hãy thu hẹp phạm vi.",
        "The result exceeded its limit. Narrow the scope.",
    ),
    "not_found": ("Không tìm thấy kết quả trong phiên này.", "No matching result in this session."),
    "pending": ("Đang chờ duyệt.", "Waiting for a decision."),
    "aggregate_only": (
        "Chỉ hỗ trợ dữ liệu tổng hợp. Hãy hỏi số lượng hoặc tổng giá trị.",
        "Only aggregate analysis is allowed. Ask for a count or a total.",
    ),
    "missing_tier_history": (
        "Chỉ có hạng khách hiện tại. Cần lịch sử hạng để xác định hạng lúc đặt đơn.",
        "Only current tiers are available. Order-time tiers need membership history.",
    ),
    "missing_ticket_timestamps": (
        "Cần thời điểm tạo và đóng phiếu. Dữ liệu hiện chỉ cho biết trạng thái.",
        "Ticket timestamps are unavailable. The data only provides resolution status.",
    ),
    "causality_not_identified": (
        "Dữ liệu quan sát này chưa đủ để kết luận nguyên nhân. Có thể so sánh theo nhóm.",
        "These observations cannot establish causality. Try comparing groups.",
    ),
    "empty_population": (
        "Không đủ quan sát để tính chỉ số cho phạm vi này. Hãy thử thay bộ lọc.",
        "Not enough observations to compute this measure. Try changing the filters.",
    ),
    "average_grain": (
        "Tính trung bình trên **mỗi đơn** hay trên **mỗi khách** mua hàng?",
        "Average **per order** or **per customer** who bought something?",
    ),
    "period": (
        "Hãy nêu kỳ cần tính. Để so sánh, chọn hai tháng liền nhau, ví dụ tháng 1 và 2 năm 2025.",
        "Which period? For a comparison choose adjacent months, such as January and February 2025.",
    ),
    "tier": (
        "Bạn muốn lọc theo hạng hiện tại nào? Silver, Gold hay Platinum?",
        "Which current customer tier do you mean? Silver, Gold or Platinum?",
    ),
    "metric": (
        "Bạn muốn tính chỉ số nào? Ví dụ số đơn, số khách mua, tổng hoặc bình quân giá trị đơn, số phiếu mở hay tỷ lệ giải quyết.",
        "Which measure do you need? For example, order count, distinct buyers, total or average order value, open tickets or resolution rate.",
    ),
    "group_by": (
        "Bạn muốn nhóm theo tháng, trạng thái đơn hay hạng khách hiện tại?",
        "Group by month, order status or current customer tier?",
    ),
    "pending_review": (
        "Còn một lệnh đang chờ. Gõ /review để xem lại.",
        "A query is waiting for a decision. Type /review to open it.",
    ),
    "busy": ("Đang xử lý. Vui lòng thử lại sau.", "Already processing. Please try again shortly."),
    "rejected": ("Đã từ chối. Không đọc dữ liệu.", "Rejected. No query was run."),
    "cancelled": ("Đã hủy lần chạy.", "Run cancelled."),
    "expired": ("Lệnh đã hết hạn. Hãy hỏi lại.", "Review expired. Ask again to start a new run."),
    "greet": ("Hãy thử “Có bao nhiêu đơn hoàn tất?”", "Try “How many completed orders?”"),
    "unknown": (
        "Chưa xác nhận được kết quả. Hệ thống không tự chạy lại.",
        "The outcome is unconfirmed. The query will not be repeated automatically.",
    ),
    "unsupported": (
        "Chưa có định nghĩa phù hợp. Hãy hỏi về đơn hàng, khách mua hoặc phiếu hỗ trợ.",
        "No matching definition. Try asking about orders, buyers or support tickets.",
    ),
}


def message(code: str, vi: bool = False) -> str:
    if code in MESSAGES:
        return MESSAGES[code][0 if vi else 1]
    prefix = "Không có kết quả đã kiểm chứng" if vi else "No verified result"
    return f"{prefix} · `{code}`"


def describe(run: Run, catalog: Catalog) -> str:
    intent = run.plan.intent
    lang = run.plan.lang
    vi = lang == "vi"
    if not intent:
        return message(run.reason or run.status, vi)
    parts = [catalog.label(intent.metric, lang)]
    if intent.status:
        parts.append(
            {"Completed": "Hoàn tất", "Pending": "Đang chờ", "Cancelled": "Đã hủy"}[intent.status]
            if vi
            else intent.status
        )
    if intent.tier:
        parts.append(catalog.label("tier", lang) + " " + intent.tier)
    if intent.open_only:
        parts.append("Khách có phiếu mở" if vi else "Buyers with open tickets")
    if intent.group_by:
        parts.append(("Theo " if vi else "By ") + catalog.label(intent.group_by, lang).lower())
    if intent.start:
        parts.append(f"≥ {intent.start}")
    if intent.end:
        parts.append(f"< {intent.end}")
    return " · ".join(parts)


def query_text(run: Run) -> str:
    query = run.action.query if run.action else run.evidence.query if run.evidence else None
    if not query:
        return ""
    params = json.dumps(query.params, ensure_ascii=False)
    label = "Tham số" if run.plan.lang == "vi" else "Parameters"
    return f"```sql\n{query.sql}\n```\n\n{label} `{params}`"


def review(run: Run, catalog: Catalog) -> str:
    if not run.action or run.status != "pending":
        raise DataError("not_pending")
    vi = run.plan.lang == "vi"
    read = "Chỉ đọc" if vi else "Read only"
    limits = (
        "Tối đa 2 lần đọc cùng lệnh nếu mất kết nối. Kết quả ở lại ứng dụng."
        if vi
        else "Up to two attempts of this read on connection failure. Results stay in the app."
    )
    return (
        f"**{describe(run, catalog)}**\n\n"
        f"{read} · {run.source} · {run.catalog} · `{run.action.fingerprint[:12]}`\n\n"
        f"{limits}\n\n{query_text(run)}"
    )


def _number(cell: Cell) -> str:
    return str(cell) if cell is not None else "—"


def table(evidence: Evidence, page: int = 0) -> str:
    result = evidence.result
    if page < 0 or page * PAGE_SIZE >= len(result.rows):
        raise DataError("invalid_page")
    rows = result.rows[page * PAGE_SIZE : (page + 1) * PAGE_SIZE]
    lines = [" | ".join(result.columns), " | ".join("---" for _ in result.columns)]
    lines.extend(" | ".join(map(_number, row)) for row in rows)
    return "\n".join(f"| {line} |" for line in lines)


def summary(run: Run, catalog: Catalog) -> str:
    vi = run.plan.lang == "vi"
    if not run.evidence or run.status != "succeeded":
        return message(run.reason or run.status, vi)
    result = run.evidence.result
    unit = {"demo_units": " đơn vị mẫu" if vi else " sample units", "percent": "%"}.get(
        result.unit, ""
    )
    pieces = [f"**{describe(run, catalog)}**"]
    if len(result.columns) == 1:
        pieces.append(f"## {_number(result.rows[0][0])}{unit}")
    if result.decomposition:
        d = result.decomposition
        if vi:
            pieces.append(
                f"Chênh lệch **{d['delta']:+}{unit}**. Đóng góp theo số đơn **{d['volume']:+}**, "
                f"theo giá trị bình quân **{d['average']:+}**. Đây là phân rã số học."
            )
        else:
            pieces.append(
                f"Change **{d['delta']:+}{unit}**. Order count contributed **{d['volume']:+}** "
                f"and average value **{d['average']:+}**. This is an arithmetic decomposition."
            )
    if result.denominator is not None:
        scale = " × 100" if result.unit == "percent" else ""
        pieces.append(f"{result.numerator} ÷ {result.denominator}{scale}")
    if "exists_in_reconciliation" in result.checks:
        pieces.append(
            "Mỗi đơn được tính một lần, kể cả khi khách có nhiều phiếu mở. Hai phép tính cho cùng kết quả."
            if vi
            else "Each order counts once, even with multiple open tickets. Two calculations agree."
        )
    if len(result.columns) > 1:
        pieces.append(table(run.evidence))
    stamp = datetime.fromtimestamp(run.evidence.read_at, UTC).strftime("%Y-%m-%d %H:%M UTC")
    pieces.append(f"`{run.evidence.result_id[:12]}` · {run.source} · {run.catalog} · {stamp}")
    return "\n\n".join(pieces)


def csv_bytes(evidence: Evidence) -> bytes:
    data = io.StringIO(newline="")
    writer = csv.writer(data)
    writer.writerow(evidence.result.columns)
    for row in evidence.result.rows:
        writer.writerow(
            "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@")) else v
            for v in row
        )
    return data.getvalue().encode("utf-8-sig")


def chart(run: Run, catalog: Catalog):
    from plotly import graph_objects as go

    intent = run.plan.intent
    if not intent or not run.evidence or not (intent.chart or intent.compare):
        raise DataError("invalid_chart")
    data = run.evidence.result
    if len(data.columns) < 2:
        raise DataError("invalid_chart")
    x = [row[0] for row in data.rows]
    y = [row[-1] for row in data.rows]
    label = catalog.label(data.columns[-1], run.plan.lang)
    if intent.chart == "line":
        series = go.Scatter(x=x, y=y, mode="lines+markers", line={"width": 3, "color": "#138674"})
    else:
        series = go.Bar(x=x, y=y, marker_color="#148875", text=y, textposition="auto")
    axis: dict = {"rangemode": "tozero"}
    if data.unit in {"orders", "tickets", "customers"} and all(
        isinstance(v, int) and v <= 10 for v in y
    ):
        axis["dtick"] = 1
    if data.unit == "percent":
        axis["ticksuffix"] = "%"
    figure = go.Figure(series)
    figure.update_layout(
        title={"text": label, "x": 0.02},
        margin={"t": 55, "l": 50, "r": 20, "b": 45},
        template="plotly_white",
        meta={"result_id": run.evidence.result_id},
        bargap=0.36,
        xaxis={"type": "category"},
        yaxis=axis,
    )
    return figure
