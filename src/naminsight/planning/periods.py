"""Interpret normalized VI/EN dates independently of the provider. All bounds are [start, end)."""

import re
from datetime import date, timedelta

type Period = tuple[date, date]

_MONTHS = "january february march april may june july august september october november december"
_NAMES = {s: i for i, m in enumerate(_MONTHS.split(), 1) for s in (m, m[:3])}
_COUNTS = {
    word: index
    for names in (
        "one two three four five six seven eight nine ten eleven twelve".split(),
        [*"mot hai ba bon nam sau bay tam chin muoi".split(), "muoi mot", "muoi hai"],
    )
    for index, word in enumerate(names, 1)
}
_PREFIX = re.compile(
    r"\b(?:first (?:(?P<en>\w+) )?months? (?:of |in )?(?P<year>\d{4})|"
    rf"(?P<vi>{'|'.join(_COUNTS)}|\d+) thang dau (?:tien )?(?:cua )?nam (?P<nam>\d{{4}}))\b"
)
_MONTH = re.compile(
    r"\b(?:(?P<iso>\d{4})-(?P<num>\d{1,2})|"
    rf"(?:(?P<name>{'|'.join(_NAMES)})|thang (?P<vn>\d{{1,2}})|(?P<short>\d{{1,2}})(?=/\d{{4}}))"
    r"(?:(?:/| nam | )(?P<year>\d{4}))?)\b"
)


def is_date_word(word: str) -> bool:
    return (
        word in _NAMES
        or word in _COUNTS
        or word == "first"
        or word
        in {
            "year",
            "month",
            "days",
            "day",
            "months",
            "last",
            "this",
            "previous",
            "current",
            "today",
            "yesterday",
            "recently",
            "week",
            "quarter",
            "thang",
            "ngay",
            "nam",
            "tuan",
            "quy",
            "hom",
        }
        or bool(re.match(r"\d", word))
    )


def _shift(first: date, months: int) -> date:
    year, month = divmod(first.year * 12 + first.month - 1 + months, 12)
    return date(year, month + 1, 1)


def period(text: str, today: date, compare: bool) -> Period | None:
    """Raise ValueError for ambiguous dates instead of quietly dropping a time filter."""
    first = today.replace(day=1)
    if re.search(r"\b(?:before|after|since|until|prior to|sau ngay|truoc ngay|ke tu)\b", text):
        raise ValueError
    prefix = _PREFIX.search(text)
    if prefix:
        token = prefix["en"] or prefix["vi"] or "1"
        size = int(token) if token.isdecimal() else _COUNTS.get(token, 0)
        if not 1 <= size <= 12 or len(re.findall(r"\b\d{4}\b", text)) != 1:
            raise ValueError
        start = date(int(prefix["year"] or prefix["nam"]), 1, 1)
        return start, _shift(start, size)
    # Never expand an unsupported fraction of a year to the entire year.
    if re.search(
        r"\b(?:thang (?:dau|cuoi)|(?:dau|cuoi|nua) nam|first|half|q[1-4]|months of)\b", text
    ):
        if re.search(r"\b(?:nam|months?|year|\d{4})\b", text):
            raise ValueError
    if re.search(r"\b(last (two|2) months|(2|hai) thang (qua|truoc))\b", text):
        return _shift(first, -2), first

    span = re.search(r"\b(?:last (\d+) days?|(\d+) ngay (?:qua|gan day))\b", text)
    if span:
        count = int(span[1] or span[2])
        if not 1 <= count <= 3660:
            raise ValueError
        return today - timedelta(days=count - 1), today + timedelta(days=1)

    days = [date.fromisoformat(s) for s in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text)]
    for pattern, d in [
        (r"\b(today|hom nay)\b", today),
        (r"\b(yesterday|hom qua)\b", today - timedelta(days=1)),
    ]:
        if re.search(pattern, text):
            days.append(d)
    if days:
        if len(days) > 2 or days[0] > days[-1]:
            raise ValueError
        return days[0], days[-1] + timedelta(days=1)

    # A shared year is common in both "Jan and Feb 2025" and "tháng 1 và 2 năm 2025".
    text = re.sub(r"(thang \d{1,2} (?:va|voi|den|so voi) )(\d{1,2})\b", r"\1thang \2", text)
    months = list(_MONTH.finditer(text))
    years = set(re.findall(r"\b\d{4}\b", text))
    dates = []
    for match in months:
        year = match["iso"] or match["year"]
        if not year and len(years) == 1:
            year = next(iter(years))
        if not year:
            raise ValueError
        num = (
            _NAMES[match["name"]]
            if match["name"]
            else int(match["num"] or match["vn"] or match["short"])
        )
        dates.append(date(int(year), num, 1))
    if re.search(r"\b(this month|current month|thang nay)\b", text):
        dates.append(first)
    if re.search(r"\b((?:last|previous) month|thang (?:truoc|vua roi))\b", text):
        dates.append(_shift(dates[0] if dates and compare else first, -1))
    if dates:
        if len(dates) > 2:
            raise ValueError
        begin, finish = min(dates), _shift(max(dates), 1)
        if (
            len(dates) == 2
            and not compare
            and not re.search(r"\b(to|through|den)\b", text)
            and not (two_months(begin, finish) and re.search(r"\b(and|va)\b", text))
        ):
            raise ValueError
        return begin, finish

    if len(years) == 1 and not re.search(
        r"[/\-]\d|\d[/\-]|\b(quarter|quy|week|tuan|thang \d)", text
    ):
        year_num = int(next(iter(years)))
        return date(year_num, 1, 1), date(year_num + 1, 1, 1)
    if re.search(r"\b(last year|nam truoc|this year|nam nay)\b", text):
        year_num = today.year - bool(re.search(r"\b(last year|nam truoc)\b", text))
        return date(year_num, 1, 1), date(year_num + 1, 1, 1)
    if years or re.search(
        r"\b(quy|quarter|q[1-4]|tuan|weeks?|days?|ngay|last|previous|since|ytd|recently|lately|gan day|ky truoc|thang \d+)\b",
        text,
    ):
        raise ValueError
    return None


def two_months(start: date | None, end: date | None) -> bool:
    return start is not None and start.day == 1 and _shift(start, 2) == end
