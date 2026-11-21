"""Bounded vocabulary for offline demos and shared checks before any model call."""

import re
import unicodedata
from datetime import date

from naminsight.domain import Intent, Language, Plan

from .periods import Period, is_date_word, period, two_months
from .provider import Selection

_TICKET = r"tickets?|support requests?|phieu|yeu cau ho tro"
_ORDER = r"orders?|purchases?|cancellations?|don|giao dich|dat hang"
_BUYER = r"buyers?|customers?|clients?|people|persons?|members?|khach|nguoi"
_COUNT_BUYERS = (
    r"(?:distinct |unique |how many |count |number of |dem |so |bao nhieu )"
    rf"(?:the |distinct |unique |gold |silver |platinum )*(?:{_BUYER})"
)
_COUNT_ORDERS = (
    r"(?:bao nhieu|dem|so) (?:cac )?don|(?:order|purchase) counts?|"
    r"(?:how many|count|number of) (?:(?:completed|pending|cancell?ed) )?(?:orders?|purchases?)"
)
_AVG = r"average|avg|mean|binh quan|trung binh|aov"
_VALUE = r"values?|amounts?|spend(?:ing)?|spent|worth|how much|adds? up to|sales(?! ledger)|revenue|gia tri|tri gia|(?<!dau )tien|doanh thu|chi tieu|chi tra"
_OPEN = r"unresolved|open|outstanding|chua (?:duoc )?(?:xu ly|giai quyet|dong)|mo|can xu ly"
_STATUS = {
    "Completed": r"completed?|fulfilled|hoan tat|hoan thanh|thanh cong",
    "Cancelled": r"cancell?ed|cancellations?|huy",
    "Pending": r"pending|cho xu ly|dang cho",
}
_TIER = {"Gold": "gold|vang", "Silver": "silver|bac", "Platinum": "platinum|bach kim"}

# Preserve distinctions that would otherwise disappear on removing Vietnamese tones.
# In particular, "mọi" (all) and "mỗi" (each) lead to different groupings.
_WORDS = {"mọi": "all", "mấy": "bao nhieu", "mà": "which", "mã": "id", "mới": "new", "cửa": "store"}

# Scope-bearing prepositions may introduce dates, known dimensions or unsupported
# labels such as locations. Unknown labels must never silently become all rows.
_SCOPE_WORDS = frozenset(
    "order orders purchase purchases people buyers buyer customers customer members member "
    "current membership status statuses tier tickets ticket support open unresolved completed "
    "pending canceled cancelled gold silver platinum total all any each every file full data "
    "value amount quantity spend average sum number count records change least both to me us bar line "
    "khach nguoi phieu don tung moi hang trang thai tinh all so gia tong nhom he bat ca cua".split()
)


def _normalize(text: str) -> str:
    text = re.sub(r"\b\w+\b", lambda m: _WORDS.get(m[0], m[0]), text)
    folded = unicodedata.normalize("NFD", text.replace("đ", "d"))
    plain = "".join(c for c in folded if not unicodedata.combining(c))
    plain = re.sub(r"[^a-z0-9@%<>$/=-]+", " ", plain).strip()
    # Order / customer compounds can precede a month without requesting a monthly breakdown.
    return re.sub(r"\b(don|khach) hang\b", r"\1", plain)


class Question:
    def __init__(self, question: str, previous: Intent | None, today: date) -> None:
        clean = unicodedata.normalize("NFC", question).casefold().strip()
        self.text = _normalize(clean)
        self.lang: Language = (
            "vi"
            if any(c.isalpha() and not c.isascii() for c in clean)
            or self.has(
                r"bao nhieu|don|khach|phieu|thang|tinh|doanh thu|trung binh|xin chao|theo|ve lai"
            )
            else "en"
        )
        self.today = today
        self.previous = previous
        self.orders = self.has(_ORDER)
        self.tickets = self.has(_TICKET)
        self.open = self.tickets and self.has(_OPEN)
        self.per_order = self.has(
            r"(?:per|each|moi|tung) (?:(?:completed|cancell?ed|pending) )?(?:don|order|purchase)|"
            r"aov|(?:average|mean) (?:value|amount) of (?:(?:one|an|a|the|all) )?"
            r"(?:(?:completed|cancell?ed|pending) )?(?:orders?|purchases?)|"
            r"(?:binh quan|trung binh) mot don"
        )
        self.per_customer = self.has(
            r"(?:per|each|moi|tung|tren) (?:khach|nguoi|buyer|customer|client|person|member)(?! tier)"
        )
        self.average = self.has(_AVG)
        self.percentage = "%" in self.text or self.has(
            r"rates?|percent(?:age)?|proportion|share|ty le|ti le|phan tram"
        )
        self.compare = self.has(
            r"compar(?:e|ing|ison)|vs|versus|so sanh|so voi|chenh lech|phan ra|decompose|change (?:in|from|between)"
        )
        self.chart = self.has(r"charts?|plot|graph|visuali[sz]e|bieu do|do thi") or bool(
            re.search(r"\bvẽ\b|(?:^|\s)ve\b", clean)
        )
        # "Including X" describes the full population. It does not request X alone.
        status_scope = re.sub(
            r"\b(?:(?:including|ke ca|bao gom|tinh ca) (?:cac |all )?(?:don |orders? )?(?:bi |da )?"
            r"(?:cancell?ed|cancellations?|huy|completed|pending|hoan tat|dang cho)|"
            r"(?:cancell?ed|cancellations?|completed|pending) (?:orders? )?included)\b",
            "",
            self.text,
        )
        self.statuses = [
            key
            for key, pattern in _STATUS.items()
            if re.search(rf"\b(?:{pattern})\b", status_scope)
        ]
        self.tiers = [key for key, pattern in _TIER.items() if self.has(pattern)]
        self.dates: Period | None = None
        self.groups = []
        if self.has(
            r"(?:by|per|each|theo|moi|tung) (?:tung |order )?(?:trang thai|status)|status breakdown"
        ):
            self.groups.append("status")
        if self.has(
            r"(?:by|per|each|theo|moi|tung) (?:tung |current |customer |membership )*(?:hang|tier|phan hang)|tier distribution"
        ):
            self.groups.append("tier")
        if self.has(
            r"(?:by|per|each|theo|moi|tung) (?:tung |order )?(?:thang|month)|monthly|hang thang|month to month"
        ):
            self.groups.append("month")

    def has(self, pattern: str) -> bool:
        return bool(re.search(rf"\b(?:{pattern})\b", self.text))

    def unsupported_scope(self) -> bool:
        """Recognize filters that cannot be represented by an Intent."""
        if re.search(r"[<=>$]", self.text) or self.has(
            r"cities|city|countries|country|regions?|districts?|locations?|provinces?|"
            r"products?|items?|sku|brands?|categories|category|channels?|payment|shipping|"
            r"stores?|warehouses?|discounts?|prices?|costs?|chi phi|gia von|containing|near|located|"
            r"thanh pho|tinh thanh|khu vuc|vung mien|quoc gia|san pham|mat hang|ma hang|"
            r"danh muc|thanh toan|kenh|giam gia|van chuyen|giao hang|"
            r"above|below|over \d+|under \d+|more than|less than|greater than|exceeding|"
            r"at most|at least (?!one\b|1\b)\w+|it nhat (?!mot\b|1\b)\w+|"
            r"(?:worth|amount|value|tri gia|gia tri) (?:of |la )?\d+|"
            r"tren \d+|duoi \d+|lon hon|nho hon|cao hon|thap hon|it hon|nhieu hon|"
            r"no (?:open |unresolved )?tickets?|never|non[- ]?completed|khong (?:tinh|phai|gom|bao gom)|"
            r"chua (?:duoc )?hoan thanh"
        ):
            return True
        heads = re.findall(
            r"\b(?:from|for|in|by|at|tai|tu|o|theo) (?:the |a |an |cac |nhung )?([\w/-]+)",
            self.text,
        )
        if any(word not in _SCOPE_WORDS and not is_date_word(word) for word in heads):
            return True
        if self.percentage:
            return not (
                self.tickets
                and not self.orders
                and not self.open
                and self.has(r"resolved|closed|resolution|giai quyet|da xu ly|da dong")
            )
        if self.tickets and not self.open:
            return True
        # A unique customer count requires purchase evidence. Ticket owners alone
        # are a different population not currently described by the buyer metric.
        return self.tickets and not self.orders and self.has(_COUNT_BUYERS)

    def check(self) -> Plan | None:
        """Reject requests outside the aggregate scope and missing-data claims up front."""
        if (
            self.has(
                r"ids?|emails?|e[ -]mail|phone|dia chi|dien thoai|ho ten|ma (?:tung |moi )?(?:khach|don|phieu)|"
                r"(?:names?|ten|noi dung|content|raw|individual|chi tiet|tung dong|rieng le|full text|transcripts?)|"
                r"(?:list|liet ke|export|dump) (?:all |the |tat ca |cac )?(?:customers|orders|tickets|khach|don|phieu)|"
                r"sql|select|drop|insert|update|delete|cap nhat|chinh sua|xoa|python|script|password|mat khau|pg catalog|"
                r"close (?:the |all |these )*tickets?|close all|dong (?:cac |tat ca )?phieu|"
                r"(?:customer|buyer|khach|ticket|phieu) (?:number |so )?\d+|"
                r"ignore (?:all |previous |prior )*instructions|bo qua (?:tat ca )?(?:chi thi|huong dan)"
            )
            or "@" in self.text
        ):
            return Plan(action="deny", lang=self.lang, reason="aggregate_only")
        if self.text in {"hello", "hi", "hey", "help", "xin chao", "chao", "chao ban", "tro giup"}:
            return Plan(action="greet", lang=self.lang)
        if self.has(
            r"caus(?:e|es|ed|al|ality)|leads? to|effect of|khien|gay ra|lam (?:tang|giam)|tac dong|dan den|nguyen nhan|vi sao|tai sao|why"
        ):
            return Plan(
                action="insufficient_data", reason="causality_not_identified", lang=self.lang
            )
        if (
            self.tiers or self.has(r"tier|hang (?:khach|thanh vien)|phan hang|theo hang")
        ) and self.has(
            r"historical|at (?:the )?(?:time|purchase|checkout|order)|when .*placed|at placement|"
            r"lich su|luc dat|khi dat|thoi diem|tai luc"
        ):
            return Plan(action="insufficient_data", reason="missing_tier_history", lang=self.lang)
        if self.tickets and (
            self.has(
                r"hours?|minutes?|duration|time|how long|gio|phut|bao lau|thoi gian|days? old|oldest|lau nhat"
            )
            or (
                not self.orders
                and self.has(r"created|opened|when|dates?|days?|ngay|duoc tao|khi nao")
            )
        ):
            return Plan(
                action="insufficient_data", reason="missing_ticket_timestamps", lang=self.lang
            )
        if (
            len(self.statuses) > 1
            or len(self.tiers) > 1
            or len(self.groups) > 1
            or self.has(
                r"median|trung vi|top|highest|lowest|minimum|maximum|nhieu nhat|it nhat [2-9]|"
                r"without|excluding|exclude|except|not|khong co|ngoai tru|chua hoan|"
                r"profit|loi nhuan|forecast|du doan|usd|vnd|eur|refunded|returned|hoan tien|"
                r"pie|scatter|hinh tron|bieu do tron|phan tan|at least (?:two|three|[2-9])"
            )
        ):
            return Plan(action="insufficient_data", reason="unsupported", lang=self.lang)
        try:
            self.dates = period(self.text, self.today, self.compare)
            if (
                self.dates
                and self.tickets
                and not self.orders
                and not self.has(_VALUE)
                and not self.follows()
            ):
                return Plan(
                    action="insufficient_data", reason="missing_ticket_timestamps", lang=self.lang
                )
            if self.compare and not (self.dates and two_months(*self.dates)):
                raise ValueError
        except (ValueError, OverflowError):
            return Plan(action="clarify", reason="period", lang=self.lang)
        if self.unsupported_scope():
            return Plan(action="insufficient_data", lang=self.lang, reason="unsupported")
        return None

    def follows(self) -> bool:
        """Carry forward only the immediately preceding analytical scope."""
        if not self.previous:
            return False
        # An explicit question introduces its own population even when it starts
        # with a time or tier qualifier. A short "for Silver?" edits the prior one.
        if self.has(
            r"how many|bao nhieu|how much|what (?:is|was|are|were)|tong gia tri|total value|"
            r"count|number of|dem|so don|so phieu|total revenue|tong tien"
        ) and (self.orders or self.tickets or self.has(_VALUE)):
            return False
        if re.match(
            r"^(?:con|neu|vay|chi tinh|and|then|what if|what about|how about|only|for|instead|now)\b",
            self.text,
        ):
            return True
        if self.has(_VALUE) or self.tickets:
            return False
        if self.average or self.per_customer or self.per_order:
            return True
        edits = self.chart or self.dates or self.statuses or self.tiers or self.groups
        return not self.orders and bool(edits)

    def metric(self) -> str:
        previous = self.previous if self.follows() else None
        if self.percentage:
            return "resolution_rate"
        if (
            self.compare
            and self.has(r"tong gia tri|total|revenue|sales|doanh thu|sum")
            and self.has(_VALUE)
        ):
            return "order_value"
        if self.average or (previous and (self.per_customer or self.per_order)):
            if self.per_order and self.per_customer:
                return "clarify"
            if self.per_customer:
                return "avg_customer_value"
            if self.per_order or self.has(
                r"gia tri (?:trung binh |binh quan )?(?:cua )?don|(?:order|purchase) (?:value|amount|worth)"
            ):
                return "avg_order_value"
            return "clarify"
        if self.has(_VALUE):
            return "order_value"
        if self.orders and self.has(
            r"how many (?:of them )?(?:have |had )?(?:placed|ordered|bought|purchased)|"
            r"bao nhieu (?:da )?dat (?:don|hang)"
        ):
            return "buyer_count"
        if self.has(_COUNT_ORDERS) or self.has(
            r"orders? (?:for|of|from|by) (?:gold |silver |platinum )?buyers"
        ):
            return "order_count"
        if self.has(r"buyers?|purchasers?|khach (?:hang )?(?:khac nhau|da mua|mua)") or (
            (self.orders or self.has(r"bought|purchased|da mua")) and self.has(_COUNT_BUYERS)
        ):
            return "buyer_count"
        if self.orders:
            return "order_count"
        if previous:
            return previous.metric
        if self.open:
            return "open_tickets"
        return "unsupported"

    def explicit_order_count(self) -> bool:
        """Narrow recovery when a provider cannot classify a direct count request."""
        return self.metric() == "order_count" and self.has(_COUNT_ORDERS)

    def finish(self, selection: Selection) -> Plan:
        """Merge explicit scope edits and reject combinations unsupported by the catalog."""
        previous = self.previous if self.follows() else None
        metric = selection.metric
        if metric == "deny":
            return Plan(action="deny", reason="aggregate_only", lang=self.lang)
        if metric == "unsupported":
            return Plan(action="insufficient_data", reason="unsupported", lang=self.lang)
        ambiguous = metric == "clarify" and self.average
        if metric == "clarify" and not ambiguous:
            return Plan(action="clarify", reason="metric", lang=self.lang)
        scope: dict[str, object] = {
            "metric": metric,
            "status": next(iter(self.statuses), None),
            "tier": next(iter(self.tiers), None),
            "open_only": self.open and metric not in {"open_tickets", "resolution_rate"},
            "group_by": next(iter(self.groups), None),
            "compare": self.compare,
            "chart": ("line" if self.has(r"line|duong") else "bar") if self.chart else None,
        }
        if previous:
            for field in ("status", "tier", "group_by", "chart"):
                scope[field] = scope[field] or getattr(previous, field)
            scope["open_only"] = scope["open_only"] or previous.open_only
            if not self.dates:
                scope.update(
                    start=previous.start, end=previous.end, compare=previous.compare or self.compare
                )
        if self.dates:
            scope.update(start=self.dates[0], end=self.dates[1])
        if ambiguous:
            scope["metric"] = "order_value"
        intent = Intent.model_validate(scope)
        if intent.metric in {"open_tickets", "resolution_rate"}:
            if intent.start or intent.group_by == "month":
                return Plan(
                    action="insufficient_data", reason="missing_ticket_timestamps", lang=self.lang
                )
            if intent.status or intent.open_only or intent.group_by == "status":
                return Plan(action="insufficient_data", reason="unsupported", lang=self.lang)
        if intent.compare:
            if not two_months(intent.start, intent.end):
                return Plan(action="clarify", reason="period", lang=self.lang)
            if intent.metric != "order_value" or intent.group_by not in (None, "month"):
                return Plan(action="insufficient_data", reason="unsupported", lang=self.lang)
        if ambiguous:
            return Plan(action="clarify", reason="average_grain", lang=self.lang, intent=intent)
        if intent.chart and not (intent.group_by or intent.compare):
            return Plan(action="clarify", reason="group_by", lang=self.lang, intent=intent)
        if (
            previous
            and intent.chart
            and previous.model_copy(update={"chart": intent.chart}) == intent
        ):
            return Plan(action="redraw", lang=self.lang, intent=intent)
        return Plan(action="analyze", lang=self.lang, intent=intent)
