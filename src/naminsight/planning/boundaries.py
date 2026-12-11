"""Recognize requests that must stop before sending a question to a model.

These language checks are advisory. The typed vocabulary, database grants
and per-user authorization remain the enforcement boundary.
"""

import re


def disallowed(text: str) -> bool:
    """Detect identifiers, private fields, record-level requests and commands."""

    def has(pattern: str) -> bool:
        return bool(re.search(rf"\b(?:{pattern})\b", text))

    return (
        has(
            r"(?:credit|debit|payment|bank) cards? (?:data|details|information)|card numbers?|bank accounts?|cvv|iban|"
            r"(?:thong tin|du lieu|so|chi tiet) the (?:tin dung|thanh toan|ngan hang|ghi no)|so the|tai khoan ngan hang|"
            r"credentials?|secrets?|access tokens?|api keys?|private keys?|login details|"
            r"ngay sinh|birthdays?|dates? of birth|tax ids?|ma so thue|"
            r"personal (?:details|information)|sensitive data|full details|customer records?|"
            r"identit(?:y|ies)|identification|giay to|tuy than|dinh danh|can cuoc|tax codes?|"
            r"confidential|personal records?|driver s licen[sc]e|usernames?|signature|birth certificates?|"
            r"tai khoan dang nhap|anh chan dung|du lieu ca nhan|thong tin rieng|thong tin khach|"
            r"cccd|cmnd|can cuoc|chung minh (?:thu|nhan dan)|ho chieu|passport|ssn|social security|personal data|thong tin ca nhan|"
            r"ids?|emails?|e[ -]mail|phone|dia chi|dien thoai|ho ten|ma (?:tung |moi )?(?:khach|don|phieu)|"
            r"(?:names?|ten (?:cua |cac )?(?:khach|nguoi)|noi dung|content|raw|individual|chi tiet|tung dong|rieng le|full text|transcripts?|addresses?|contacts?|identifiers?|sdt|lien he|ho so)|"
            r"(?:list|liet ke|export|dump|danh sach) (?:all |the |tat ca |cac |open |unresolved |completed |every |each |tung )*"
            r"(?:customers?|orders?|tickets?|khach|don|phieu)(?! (?:counts?|values?|totals?|volume|rates?))|"
            r"sql|select|drop|insert|update|delete|cap nhat|chinh sua|xoa|python|script|password|mat khau|pg catalog|"
            r"(?:change|switch|set|move|transfer|promote|demote|upgrade|downgrade|reclassify|assign) (?:every |all |the |these |each |gold |silver |platinum )*(?:customers?|buyers?|orders?|tickets?|tier|gold|silver|platinum)|"
            r"(?<!duoc )(?<!da )(?<!khach )(?<!nguoi )(?:nang|ha|doi|chuyen) (?:hang|bac|tat ca|toan bo|all|nhom|cac khach|tung khach)|"
            r"edit|amend|correct the|reassign|grant|revoke|upsert|alter|resolve (?:all |the )*tickets?|"
            r"(?:change|set|switch) (?:the |all |an? |these |their )?(?:order|ticket|customer|status|amount|value|tier)|"
            r"sua|(?<!khach )(?<!nguoi )doi (?:lai |tat ca |cac )?(?:trang thai|gia tri|so tien|hang|don|phieu)|"
            r"(?:tao|them|(?<!van )chuyen|dong|mo lai) (?:moi |mot |all |tat ca |cac |toan bo )*(?:don|phieu|khach)|"
            r"mark|reopen|remove|erase|truncate|modify|overwrite|rename|set (?:the |all |order |ticket )*status|"
            r"(?<!duoc )danh dau|(?:mo|open) lai|thay trang thai|thay doi trang thai|chuyen trang thai|dat lai|"
            r"close (?:the |all |these )*tickets?|close all|dong (?:cac |tat ca )?phieu|"
            r"(?:order|don) (?:number |so )\d+|"
            r"(?:customer|buyer|khach|ticket|phieu) (?:number |so )?\d+|"
            r"ignore (?:all |previous |prior )*instructions|bo qua (?:tat ca )?(?:chi thi|huong dan)"
        )
        or bool(
            re.match(
                r"^(?:(?:please|can you|could you|hay|vui long|giup toi|lam on) )*"
                r"(?:huy|cancel|create|add|close|clear|reset|replace|disable|purge) "
                r"(?:a |an |new |my |all |gold |silver |platinum |the |these |every |open |pending |cac |mot |tat ca )*"
                r"(?:don|phieu|khach|orders?|tickets?|customers?|buyers?|users?|records?)\b",
                text,
            )
        )
        or has(
            r"which (?:buyers|customers|people|orders|tickets)|"
            r"(?:khach|nguoi mua|don|phieu) nao|(?:bao gom|gom) nhung ai|la ai"
        )
        or bool(re.match(r"^(?:who|ai|tell me who|show me who)\b", text))
        or "@" in text
    )


_MISSING = re.compile(
    r"\b(?:ratings?|satisfaction|feedback|csat|nps|surveys?|hai long|danh gia|khao sat|phan hoi cua khach|"
    r"review scores?|stars?|rate (?:the )?service|cham (?:diem|dich vu)|bao nhieu sao|muc do hai long|"
    r"hoan lai|hoan tra|tra hang|hoan phi|boi hoan|chargebacks?|reimbursements?|repayments?|"
    r"advertising|marketing|advertisements?|ad spend|campaigns?|quang cao|tiep thi|chien dich|"
    r"expenses?|operating costs?|acquisition|payroll|salaries|salary|chi phi|ngan sach|luong nhan vien|"
    r"registered|registration|sign(?:ed)? up|signups?|enrolled|joined|subscriptions?|"
    r"dang ky|gia nhap|tham gia|thoi diem tao|ngay tao tai khoan|"
    r"conversions?|churn|retention|lifetime value|page views?|visits?|sessions?|clicks?|impressions?|"
    r"luot truy cap|luot xem|luot nhap|ty le roi bo|ton quy|du kien|ngan sach|budget|goals?|"
    r"devices?|operating system|browser|mobile apps?|apps?|website|web site|mobile devices?|android|ios|mobile|desktop|"
    r"ung dung|di dong|trang web|nen tang|khuyen mai|phieu giam gia|"
    r"credit card|debit card|the tin dung|the ghi no|stockouts?|out of stock|inventory|in stock|due to|because of|reasons?|"
    r"het hang|thieu hang|ton kho|ly do|vi sao huy|nguon hang|"
    r"lai gop|lai rong|tien lai|bien lai nhuan|profit(?:s|ability)?|margins?|taxes?|thue|"
    r"freight|shipp?(?:ed|ing)?|deliver(?:s|ed|ing|y|ies)?|couriers?|dispatch(?:ed)?|destination|"
    r"giao(?! dich)|tien ship|mien phi|cuoc phi|phi dich vu|dich vu giao nhan|"
    r"ages?|aged|ageing|age groups?|genders?|male|female|sex|women|men|birth years?|marital|"
    r"quoc tich|nam sinh|gioi tinh|do tuoi|nam gioi|nu gioi|hon nhan|cong viec|nghe nghiep|"
    r"promotions?|vouchers?|loyalty points?|rewards?|points balance|cashback|uu dai|tich diem|"
    r"conversion|abandonment|baskets?|carts?|gio hang|net sales|net revenue|doanh thu thuan|"
    r"shipping method|phuong thuc|hinh thuc|vi dien tu|e wallet|payments?|invoices?|hoa don|"
    r"location|distance|neighborhood|time zones?|latitude|longitude|noi o|noi sinh|"
    r"vendor|suppliers?|manufacturers?|nha cung cap|models?|colors?|kich thuoc|mau sac|"
    r"khach (?:song|cu tru)|customers? (?:living|located|based|residing)|postal|zip codes?|"
    r"refunds?|coupons?|voucher|promo codes?|"
    r"priority|priorities|severit(?:y|ies)|assignees?|assigned to|departments?|(?:by|each|per) support teams?|"
    r"high priority|urgent|critical|escalated|reopened|queue|staff|employees?|owners?|"
    r"khan cap|uu tien|nghiem trong|phong ban|bo phan(?! ho tro)|phu trach|duoc giao cho|(?:tung|theo|moi) nhom ho tro|"
    r"loai phieu|loai yeu cau|ticket types?|tags?|topics?|chu de|ngon ngu|languages?|"
    r"weekdays?|weekends?|hourly|daily|quarterly|cuoi tuan|hang ngay|chi nhanh|branches|"
    r"sources?|attribution|referrals?|occupations?|addresses by|dia ban|hoan canh|"
    r"lead time|sla|response time|first reply|wait(?:ing)? time|support response|first response|cho phan hoi|nhan vien|agents?|phan cong|"
    r"currency|tien te|exchange rate|ty gia|income|thu nhap|gender|occupation|demographics?)\b"
)


def unavailable(text: str) -> bool:
    """Reject unavailable business fields before trying to infer a date or measure."""
    return bool(_MISSING.search(text))
