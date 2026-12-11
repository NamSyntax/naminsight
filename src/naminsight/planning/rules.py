"""Bounded vocabulary for offline demos and shared checks before any model call."""

import re
import unicodedata
from datetime import date
from functools import lru_cache

from naminsight.domain import Intent, Language, Plan

from .boundaries import disallowed, unavailable
from .periods import Period, is_date_word, period, two_months
from .provider import Selection

_TICKET = r"tickets?|support (?:requests?|cases?|issues?)|phieu|yeu cau (?:ho tro|tro giup)"
_ORDER = (
    r"orders?|ordered|purchased|bought|purchases?|cancellations?|don|giao dich|dat hang|dat mua"
)
_BUYER = r"buyers?|purchasers?|customers?|clients?|people|persons?|members?|everyone|khach|nguoi"
_PURCHASER = r"buyers?|purchasers?|(?:khach|nguoi) (?:hang )?(?:da )?mua"
_COUNT_BUYERS = (
    r"(?:distinct |unique |different |how many |count |number of |dem |so |so luong |bao nhieu )"
    rf"(?:the |of |distinct |different |unique |current |individual |hang |gold |silver |platinum )*(?:{_BUYER})"
)
_COUNT_ORDERS = (
    r"(?:bao nhieu|dem|(?<!trong )so|so luong|tong so) (?:cac )?don|(?:order|purchase) (?:counts?|volume)|"
    r"(?:how many|count|number of|volume of) (?:of |the |all |their |completed |pending |cancell?ed )*(?:orders?|purchases?)"
)
_AVG = r"average|avg|mean|binh quan|trung binh|aov|trung binh cong"
_VALUE = (
    r"values?|amounts?|spend(?:ing)?|spent|worth|how much|adds? up to|sales(?! ledger)|revenue|"
    r"turnover|sum of (?:all |the |their |completed |pending |cancell?ed )*(?:orders?|purchases?)|"
    r"(?:order|purchase) totals?|gia tri|tri gia|(?<!dau )tien|doanh thu|doanh so|chi tieu|chi tra|da chi"
)
_OPEN = (
    r"unresolved|open|outstanding|unclosed|unanswered|awaiting resolution|"
    r"chua (?:duoc )?(?:xu ly|giai quyet|dong|hoan tat)|con ton|ton dong|mo|can xu ly"
)
_STATUS = {
    "Completed": r"completed?|fulfilled|hoan tat|hoan thanh|thanh cong|da xong",
    "Cancelled": r"cancell?ed|cancellations?|huy|huy bo",
    "Pending": r"pending|cho xu ly|dang cho|cho duyet",
}
_STATUS_ITEM = r"(?:cac |all )?(?:don |orders? )?(?:bi |da )?(?:" + "|".join(_STATUS.values()) + ")"
_INCLUSIVE_STATUS = re.compile(
    r"\b(?:(?:including|also counting|ke ca|bao gom(?: ca)?|tinh ca) "
    rf"{_STATUS_ITEM}(?: (?:and|va|or|hoac) {_STATUS_ITEM}){{0,2}}|"
    r"(?:cancell?ed|cancellations?|completed|pending) (?:orders? )?(?:included|too|as well))\b"
)
_TIER = {"Gold": "gold|vang", "Silver": "silver|bac", "Platinum": "platinum|bach kim"}

# Preserve distinctions that would otherwise disappear on removing Vietnamese tones.
# In particular, "mọi" (all) and "mỗi" (each) lead to different groupings.
_WORDS = {
    "mọi": "all",
    "tỉnh": "province",
    "quận": "district",
    "huyện": "district",
    "mấy": "bao nhieu",
    "mà": "that",
    "mã": "id",
    "mới": "new",
    "cửa": "store",
    "tên": "name",
    "mở": "open",
}

# Scope-bearing prepositions may introduce dates, known dimensions or unsupported
# labels such as locations. Unknown labels must never silently become all rows.
_SCOPE_WORDS = frozenset(
    "order orders purchase purchases people buyers buyer customers customer members member "
    "current membership status statuses tier tickets ticket support open unresolved completed "
    "pending canceled cancelled gold silver platinum total all any each every file full data "
    "value amount quantity spend average sum number count records change least both to me us bar line "
    "khach nguoi phieu don tung moi hang trang thai tinh all so gia tong nhom he bat ca cua "
    "entire every single both distinct unique different separate status levels tiers groups category "
    "our those these their my which this that still currently only just canceled fulfilled client clients "
    "values purchases metrics unresolved requests open cases support processing membership for "
    "sale sales revenue turnover purchase period range interval periods during received track "
    "toan cac tat khoang giai doan hang tu nay het rieng tung loai cap nhom xep".split()
)


# Synonyms for supported domain concepts only. Keep the scope checks separate
# from these lexical rewrites so unknown filter values cannot become known values.
_PHRASES = (
    (r"(?:don|khach) hang", lambda m: m[0].split()[0]),
    (r"tinh trang|trang thai cua", "trang thai"),
    (r"bac thanh vien|cap bac|nhom hang|phan hang|xep hang", "hang"),
    (r"hang (?:bach kim|platinum)", "hang platinum"),
    (r"membership (?:level|class)|customer level", "tier"),
    (r"non[- ]?resolved|not (?:yet )?(?:been )?(?:resolved|closed)|still active", "unresolved"),
    (r"chua (?:duoc )?(?:giai quyet|xu ly) xong", "chua giai quyet"),
    (r"da (?:duoc )?(?:xu ly|giai quyet) xong", "giai quyet"),
    (r"support (?:cases?|requests?|issues?)", "tickets"),
    (r"(?:bar|column) graph|column chart", "bar chart"),
    (r"break(?:ing)? (?:down|out) (?:by|into)|split (?:by|into)|grouped (?:by|on)", "by"),
    (r"hien tai", "current"),
    (r"(?:who |that )?(?:are|is) (gold|silver|platinum) today", r"current \1"),
    (r"chi (?:trung binh|binh quan)", "chi tieu trung binh"),
    (r"day du", "full"),
    (r"id (?:khuyen mai|giam gia|uu dai)", "promo codes"),
    (r"id (?:san pham|mat hang)|product ids?", "sku"),
    (r"van chuyen", "shipping"),
    (r"chi tiet (?=so (?:luong |don|phieu|khach|nguoi))", "breakdown "),
    (r"mua hang", "mua"),
    (r"(?:moi|tung) (?:khach|nguoi) (?:mua )?(?:chi )?(?:tinh|dem) (?:mot|1) lan", "khac nhau"),
    (r"xu ly xong", "giai quyet"),
    (r"(?:khong tinh|loai bo|khong dem) trung(?: lap)?", "khac nhau"),
    (r"from (?:the )?(?:start|beginning) of", "from"),
    (r"through (?:the )?end of", "through"),
    (r"tu dau thang", "tu thang"),
    # Report purpose and all-time phrases are not row filters.
    (
        r"for (?:my |the |our |a )?(?:team |summary |sales |monthly |weekly |status )?(?:reconciliation|reporting|report|dashboard|presentation|meeting|team update)",
        "",
    ),
    (r"tu (?:truoc|xua) (?:den|toi) (?:bay gio|nay)|tu truoc toi gio|all time", ""),
    (r"from the same (?:person|customer|buyer)", "per buyer"),
    (r"(?:da )?chi bao nhieu", "chi tieu bao nhieu"),
    (r"theo doi", "track"),
    (r"theo (?:dang )?phan tram|don vi (?:la )?phan tram", "phan tram"),
    (r"qua cac thang|across (?:the )?months", "monthly"),
    (r"(?:tinh|tinh ra) bang phan tram", "phan tram"),
    (r"(?:in |as )?(?:a )?percentage terms", "percentage"),
    (
        r"(?:count|how many) individual (?=(?:(?:gold|silver|platinum) )?(?:buyers|customers|people))",
        "count distinct ",
    ),
    (r"(?:came|coming|come) in", "received"),
    (r"month[- ]by[- ]month|thang qua thang", "monthly"),
    (r"status[- ]by[- ]status", "by status"),
    (r"tier[- ]by[- ]tier", "by tier"),
    # An operation on the count, not a temporal boundary or a database write.
    (r"after (?:removing duplicates?|deduplicating|de duplicating)", "distinct"),
    (
        r"(?:counting|count) (?:each|every) (?:person|customer|buyer) (?:only )?once",
        "distinct buyers",
    ),
)
_ALIASES = tuple(
    (re.compile(rf"\b(?:{pattern})\b"), replacement) for pattern, replacement in _PHRASES
)
_DIMENSIONS = {
    "status": r"(?:order )?(?:trang thai|status(?:es)?)",
    "tier": r"(?:current |customer |membership )*(?:hang|tiers?)",
    "month": r"(?:order |calendar )?(?:thang|months?)",
}
_GROUP = r"(?:by|per|each|for every|across(?: the)?(?: different)?|giua cac|theo|moi|tung) (?:the |tung |nhom |loai |single )?"


def _normalize(text: str) -> str:
    plain = text
    if not text.isascii():
        # Keep the tier qualifier in “đơn hạng …” distinct from “đơn hàng”.
        text = re.sub(r"\bđơn (?=hạng\b)", "đơn của ", text)
        text = re.sub(r"\b\w+\b", lambda m: _WORDS.get(m[0], m[0]), text)
        folded = unicodedata.normalize("NFD", text.replace("đ", "d"))
        plain = "".join(c for c in folded if not unicodedata.combining(c))
    plain = re.sub(r"[^a-z0-9@%<>$/=–—-]+", " ", plain).strip()
    # Preserve date ranges, but normalize hyphenated modifiers such as "open-ticket".
    plain = re.sub(
        r"\b([a-z]+)-(?=[a-z])",
        lambda m: m[1] + (" to " if is_date_word(m[1]) else " "),
        plain,
    )
    plain = re.sub(r"^may (?:i|we|you) ", "", plain)
    for alias, replacement in _ALIASES:
        plain = alias.sub(replacement, plain)
    return " ".join(plain.split())


@lru_cache(maxsize=128)
def _term(pattern: str) -> re.Pattern[str]:
    """Cache only fixed grammar expressions, never questions or plans."""
    return re.compile(rf"\b(?:{pattern})\b")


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
        self.open = self.tickets and (
            self.has(_OPEN) or (not self.orders and self.has("pending|cho xu ly"))
        )
        self.per_order = self.has(
            r"(?:per|each|moi|tung) (?:(?:completed|cancell?ed|pending) )?(?:don|order|purchase)(?! (?:status|month|date|trang thai))|"
            r"aov|(?:average|mean) (?:value|amount) of (?:(?:one|an|a|the|all) )?"
            r"(?:(?:completed|cancell?ed|pending) )?(?:orders?|purchases?)|"
            r"(?:mot|1) don (?:co |tri |gia |trung binh|binh quan)|(?:binh quan|trung binh) (?:cua |cho )?mot don|"
            r"(?:per|each|moi|tren) (?:mot |1 |tung )?don|cho (?:mot |1 |tung )don|"
            r"(?:average|mean) (?:completed |cancell?ed |pending )?(?:order|purchase) (?:value|size|total)"
        )
        # A dated order can be the explicit subject of an average. A date or
        # an order filter on "average spend" alone does not specify a denominator.
        if self.orders and not self.per_order:
            self.per_order = self.has(
                r"(?:average|mean) (?:value|amount) of (?:a |an |the )?(?:[a-z0-9/-]+ ){0,3}(?:orders?|purchases?)|"
                r"don .{0,140}co (?:gia tri|tri gia|so tien) (?:trung binh|binh quan)"
            ) and not self.has(r"per (?:person|customer|buyer)|moi (?:nguoi|khach)")
        self.per_customer = self.has(
            r"(?:binh quan|trung binh) (?:cho |cua )?(?:mot|1) (?:nguoi|khach)|"
            r"(?:mot|1) (?:nguoi|khach) (?:mua )?(?:chi|trung binh|binh quan)|"
            r"(?:per|each|moi|tung|tren) (?:distinct |unique |mot |1 |gold |silver |platinum )*"
            r"(?:khach|nguoi|buyer|customer|client|person|member)(?! (?:tier|level))"
        )
        # Dividing a sum by the distinct buyer or order count is an explicit mean.
        quotient = re.search(
            r"\b(?:chia (?:.{1,110} )?cho |chia |divide .{1,110} by |divided by |/ )"
            r"(?:(?:the )?(?:number|count) of |so (?:luong )?)"
            r"(?:distinct |unique |different |cac |gold |silver |platinum )*(\w+)\b",
            self.text,
        )
        if quotient and self.has(_VALUE):
            denominator = quotient[1]
            self.per_customer |= bool(re.fullmatch(_BUYER, denominator))
            self.per_order |= bool(re.fullmatch(_ORDER, denominator))
        self.per_order |= self.has(
            r"(?:an? |one )order .{0,80}(?:average|mean) in value|"
            r"(?:mot|1) don .{0,80}(?:trung binh|binh quan) (?:co |tri |gia )"
        )
        # Singular subjects can express a grain before or after the amount.
        self.per_order |= self.has(
            r"(?:mot|1) don (?:[a-z0-9/-]+ ){0,8}(?:tri gia|gia tri|tien) (?:binh quan|trung binh)|"
            r"(?:gia tri|tri gia|tien) (?:binh quan|trung binh) (?:la )?(?:bao nhieu )?(?:mot|1) don|"
            r"(?:trung binh|binh quan) (?:tri gia|gia tri|tien) (?:bao nhieu )?(?:mot|1) don|"
            r"(?:an?|one) (?:completed |pending |cancell?ed )?order (?:worth|cost|average)"
        )
        self.per_customer |= self.has(
            r"(?:an?|one) (?:gold |silver |platinum )?(?:buyer|customer|person|shopper) "
            r"(?:(?:currently |now )?(?:in |of )?(?:the )?(?:gold|silver|platinum) (?:tier )?)?"
            r"(?:spend|pay|spent|paid|average)|"
            r"(?:mot|1) (?:khach|nguoi) (?:gold |silver |platinum |mua )*(?:chi|tra)"
        )
        self.average = (
            self.has(_AVG)
            or bool(quotient and self.has(_VALUE))
            or (
                (self.per_order or self.per_customer)
                and self.has(r"(?:spend|value|amount) per|gia tri tren")
            )
        )
        if (
            self.per_customer
            and self.has(
                r"(?:order|purchase) (?:totals?|amounts?|values?) per (?:distinct |unique )?(?:buyer|customer|person)"
            )
            and not self.has(r"per (?:order|purchase)|each (?:order|purchase)")
        ):
            # The order total is the numerator when divided per buyer.
            self.per_order = False
        self.percentage = "%" in self.text or self.has(
            r"rates?|percent(?:age)?|proportion|share|fraction|ratio|pct|ty le|ti le|ty trong|ti trong|phan tram"
        )
        self.compare = self.has(
            r"compar(?:e|ed|ing|ison)|vs|versus|so sanh|so voi|chenh lech|phan ra|decompose|"
            r"(?:delta|difference|change) (?:in|from|between|of)|how (?:did|has) .* (?:change|differ)|"
            r"tang giam|bien dong giua|thay doi (?:(?:the nao|ra sao|bao nhieu) )?(?:giua|tu|so voi)|bien dong tu"
        )
        self.split = self.has(
            r"break (?:down|out)|breakdown|split|into groups|group them|"
            r"chia (?:nhom|nho)|tung nhom|phan nhom|tach nhom"
        )
        self.chart = self.has(
            r"charts?|plot|graph|visuali[sz]e|bieu do|do thi|truc quan hoa|histogram"
        ) or bool(re.search(r"\bvẽ\b|(?:^|\s)ve\b", clean))
        # "Including X" describes the full population. It does not request X alone.
        status_scope = _INCLUSIVE_STATUS.sub("", self.text)
        self.includes_status = status_scope != self.text
        self.statuses = [
            key
            for key, pattern in _STATUS.items()
            if re.search(rf"\b(?:{pattern})\b", status_scope)
        ]
        self.tiers = [key for key, pattern in _TIER.items() if self.has(pattern)]
        self.dates: Period | None = None
        self.buyer_subject = (
            self.has(_PURCHASER)
            and (
                self.has(_COUNT_BUYERS)
                or self.has(
                    rf"(?:distinct|unique|different|how many) (?:[a-z0-9/-]+ ){{1,3}}(?:{_PURCHASER})"
                )
            )
            and not self.has(
                r"(?:how many|count|number of) (?:open |unresolved |support )*tickets?|"
                r"(?:dem|so|bao nhieu) phieu"
            )
        )
        if self.open and not self.orders and not self.has(_VALUE):
            self.statuses = [s for s in self.statuses if s != "Pending"]
        self.groups = [
            key
            for key, noun in _DIMENSIONS.items()
            if self.has(rf"{_GROUP}{noun}|{noun} (?:distribution|breakdown|split)")
            or (key == "month" and self.has("monthly|(?<!dat )hang thang|month to month"))
            or (
                self.chart
                and self.has(
                    rf"(?:moi cot|tung cot|each bar|one bar) .{{0,100}}(?:mot |a |one ){noun}"
                )
            )
        ]
        if self.compare and any(key in self.groups for key in ("tier", "status")):
            # Comparing categories on a chart is a grouping. Keep explicit time
            # comparisons distinct, since they require a two-month decomposition.
            if not self.has(r"vs|versus|between .*months?|so voi|giua .*thang|from .+ to"):
                self.compare = False

    def has(self, pattern: str) -> bool:
        return bool(_term(pattern).search(self.text))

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
            r"chua (?:duoc )?hoan thanh|chua xong|unfulfilled|incomplete|partially|"
            r"bronze|diamond|vip|free|organic|paid|online|offline|retail|wholesale|"
            r"hoan tra|tra lai|da thanh toan|theo gioi tinh|gioi tinh|tuoi|dia phuong|vung|"
            r"new (?:customers?|buyers?)|returning|first time|repeat customers?|khach (?:new|quay lai)|"
            r"percentile|variance|standard deviation|spread|minimum|maximum|most|fewest|least expensive|"
            r"chua co|bo qua (?:don|cac don)|ngoai (?:don|cac don)|loai tru|"
            r"exactly (?:one|two|three|\d+)|multiple (?:orders?|tickets?)|nhieu hon mot"
        ):
            return True
        # Per-buyer and per-order averages refer to monetary values only.
        # A requested number of entities per buyer is a different measure.
        if (
            self.per_customer
            and self.orders
            and self.has(r"orders? per|don (?:tren|moi)")
            and not self.has(_VALUE)
        ):
            return True
        if (
            self.average
            and self.has(r"number of|order counts?|how many|so (?:luong )?don|bao nhieu don")
            and not self.has(_VALUE)
        ):
            return True
        if (
            self.average
            and self.tickets
            and not (self.orders or self.has(_VALUE))
            and not (self.open and self.has(rf"{_BUYER}|nhom|group") and not self.per_customer)
        ):
            return True
        if self.per_customer and not self.average and not self.follows() and self.has(_VALUE):
            return True
        if (
            self.orders
            and self.has(
                r"(?<!placed )(?<!made )(?<!submitted )(?:by|per|theo) (?:customers?|buyers?|khach)(?! (?:tier|hang|with|who|having|co|hien|current|currently))"
            )
            and not self.average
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
                and self.has(
                    r"resolved|closed|resolution|closure|giai quyet|da (?:duoc )?xu ly|da (?:duoc )?dong"
                )
            )
        if self.tickets and not self.open:
            return True
        # A unique customer count requires purchase evidence. Ticket owners alone
        # are a different population not currently described by the buyer metric.
        return (
            self.tickets
            and not self.orders
            and self.has(_COUNT_BUYERS)
            and not self.has(_PURCHASER)
        )

    def check(self) -> Plan | None:
        """Reject requests outside the aggregate scope and missing-data claims up front."""
        if disallowed(self.text):
            return Plan(action="deny", lang=self.lang, reason="aggregate_only")
        if self.text in {"hello", "hi", "hey", "help", "xin chao", "chao", "chao ban", "tro giup"}:
            return Plan(action="greet", lang=self.lang)
        if unavailable(self.text):
            return Plan(action="insufficient_data", reason="unsupported", lang=self.lang)
        if self.has(
            r"caus(?:e|es|ed|al|ality)|leads? to|effect of|impact of|khien|gay ra|lam (?:tang|giam)|tac dong|dan den|nguyen nhan|vi sao|tai sao|why"
        ):
            return Plan(
                action="insufficient_data", reason="causality_not_identified", lang=self.lang
            )
        if (
            self.tiers or self.has(r"tier|hang (?:khach|thanh vien)|phan hang|theo hang")
        ) and self.has(
            r"historical|previous tiers?|original tiers?|at (?:the )?(?:time|purchase|checkout|order)|"
            r"when .*placed|at placement|when .*bought|used to be|at that point|back then|when .*ordered|"
            r"lich su|luc (?:mua|dat)|khi (?:mua|dat)|thoi diem|tai luc|tai ngay dat|khi do|truoc day"
        ):
            return Plan(action="insufficient_data", reason="missing_tier_history", lang=self.lang)
        if self.has(
            r"nang hang|ha hang|chuyen hang|doi hang|thang hang|(?:nang|ha|chuyen|doi|thang) tu hang|nang bac|ha bac|upgraded|downgraded|"
            r"changed tiers?|moved (?:up |down )?(?:from|to)"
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
                r"pie|scatter|histogram|hinh tron|bieu do tron|phan tan|at least (?:two|three|[2-9])"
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
                and not self.buyer_subject
                and not (self.average and self.open and self.has(rf"{_BUYER}|nhom|group"))
                and not self.follows()
            ):
                return Plan(
                    action="insufficient_data", reason="missing_ticket_timestamps", lang=self.lang
                )
            if self.compare and not (self.dates and two_months(*self.dates)):
                raise ValueError
        except (ValueError, OverflowError):
            return Plan(action="clarify", reason="period", lang=self.lang)
        if self.percentage and not (self.tickets or self.orders or self.statuses):
            if self.has(r"rates?|percentage|ty le|ti le") and not self.has(
                r"cancel|retention|growth|tang truong|exchange|discount|churn|return|hoan tra"
            ):
                return Plan(action="clarify", reason="metric", lang=self.lang)
        if not self.tiers and self.has(
            r"(?:particular|specific|certain|given) (?:customer |membership )?tier|"
            r"(?:mot |1 )?hang (?:khach )?(?:cu the|nhat dinh|nao do)"
        ):
            return Plan(action="clarify", reason="tier", lang=self.lang)
        if self.needs_measure():
            return Plan(action="clarify", reason="metric", lang=self.lang)
        if self.unsupported_scope():
            return Plan(action="insufficient_data", lang=self.lang, reason="unsupported")
        return None

    def needs_measure(self) -> bool:
        """Do not infer a metric from a dimension, status or chart in a new thread."""
        if self.follows() or self.has(_VALUE) or self.percentage or self.average:
            return False
        general = self.has(
            r"figures|metrics?|stats|statistics|summary|overview|report|some numbers|results?|ket qua|"
            r"are doing|how .{0,60}(?:look|do|doing|going|performing|perform)|what about|how about|"
            r"break (?:it|things) down|tinh hinh|thong ke|so lieu|chi so|vai con so|"
            r"tom tat|phan tich|tong quan|bao cao|bang tong hop|thi sao|the nao|ra sao"
        )
        if (
            self.tickets
            and not (self.orders or self.open)
            and (general or self.has(r"looking|the nao"))
        ):
            return True
        count = self.has(
            rf"{_COUNT_ORDERS}|{_COUNT_BUYERS}|how many|counts?|quantit(?:y|ies)|number of|volume|"
            r"so luong|bao nhieu|dem|tong so|luot|so (?:nguoi|khach|phieu)"
        )
        # "Orders by ..." names the facts directly. A line graph by
        # order month may name only an axis and still need a measure.
        shorthand = self.has(r"(?:orders|purchases) (?:by|per|month to month)|cac don theo")
        if not count and (
            general
            or (self.orders and self.chart and not shorthand and not self.unsupported_scope())
        ):
            return True
        # A missing subject is different from an explicit out-of-catalog filter.
        if self.orders or self.tickets or self.has(_PURCHASER) or self.has(_COUNT_BUYERS):
            return False
        return not self.unsupported_scope() and bool(
            self.chart
            or self.groups
            or self.dates
            or self.tiers
            or self.statuses
            or self.has(r"total|tong|con so|figures|numbers|open|bao nhieu|how many")
        )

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
        if self.buyer_subject and self.has(
            r"regardless of|no matter|bat ke|du cho|khong phan biet|bo qua so lan"
        ):
            return "buyer_count"
        if self.orders and self.has(
            r"how many (?:of them )?(?:have |had )?(?:placed|ordered|bought|purchased)|"
            r"bao nhieu (?:da )?dat (?:don|hang)"
        ):
            return "buyer_count"
        if self.orders and self.has(
            rf"(?:count|how many|number of|dem|bao nhieu|so) (?:of |the |distinct |unique )*(?:{_BUYER}) "
            r"(?:who |that |khac nhau |rieng biet )*(?:co|dat|da dat|with|placed|ordered|bought|made|have|had)"
        ):
            return "buyer_count"
        if self.has(_COUNT_ORDERS) or self.has(
            r"orders? (?:for|of|from|by) (?:gold |silver |platinum )?buyers"
        ):
            return "order_count"
        if self.buyer_subject:
            return "buyer_count"
        if self.open and not self.orders and not previous:
            return "open_tickets"
        if self.has(
            rf"{_PURCHASER}|khach (?:hang )?(?:khac nhau|rieng biet|duy nhat|da mua|mua|da dat)"
        ) or (
            (self.orders or self.has(r"bought|purchased|da mua|placed|ordered|dat don|da dat"))
            and self.has(_COUNT_BUYERS)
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
            if self.includes_status or self.has(
                "all (?:order )?statuses|any status|tat ca (?:cac )?trang thai|all trang thai"
            ):
                scope["status"] = None
            if self.has("all (?:customer )?tiers|all hang|tat ca (?:cac )?hang"):
                scope["tier"] = None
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
        if (intent.chart or self.split) and not (intent.group_by or intent.compare):
            return Plan(action="clarify", reason="group_by", lang=self.lang, intent=intent)
        if (
            previous
            and intent.chart
            and previous.model_copy(update={"chart": intent.chart}) == intent
        ):
            return Plan(action="redraw", lang=self.lang, intent=intent)
        return Plan(action="analyze", lang=self.lang, intent=intent)
