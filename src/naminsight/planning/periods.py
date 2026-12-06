"""Interpret normalized VI/EN dates independently of the provider. All bounds are [start, end)."""

import re
from datetime import date, timedelta

type Period = tuple[date, date]

_MONTHS = "january february march april may june july august september october november december"
_NAMES = {s: i for i, m in enumerate(_MONTHS.split(), 1) for s in (m, m[:3])}
_NAMES["sept"] = 9
_COUNTS = {
    word: index
    for names in (
        "one two three four five six seven eight nine ten eleven twelve".split(),
        [*"mot hai ba bon nam sau bay tam chin muoi".split(), "muoi mot", "muoi hai"],
    )
    for index, word in enumerate(names, 1)
}
_MONTH_WORD = "|".join(_NAMES)
_DAY_NUMBER = r"\d{1,2}(?:st|nd|rd|th)?"
_DAY = re.compile(
    rf"\b(?:"
    rf"(?P<iso>\d{{4}}[-/]\d{{1,2}}[-/]\d{{1,2}})|"
    rf"(?P<numeric>\d{{1,2}}/\d{{1,2}}/\d{{4}})|"
    rf"(?P<month>{_MONTH_WORD}) (?P<day>{_DAY_NUMBER})|"
    rf"(?P<before>{_DAY_NUMBER}) (?:of )?(?P<after>{_MONTH_WORD})|"
    rf"ngay (?P<vi>\d{{1,2}}) thang (?P<vn>\d{{1,2}})"
    rf")(?: (?:nam )?(?P<year>\d{{4}}))?\b"
)
_BRIDGE = r"(?:through|to|den(?: het)?|cho den|[-–—])"
_NAMED_MONTH = re.compile(
    r"\bthang ("
    + "|".join(sorted(_COUNTS, key=len, reverse=True))
    + r")(?: (?=nam \d{4})|(?= \d{4}| va | den | voi | so voi |$))"
)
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
        or word in {"first", "whole", "entire", "calendar", "full", "past", "q1", "q2", "q3", "q4"}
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


def _calendar_days(text: str, today: date) -> Period | None:
    # Expand a day range sharing a month before matching individual boundaries.
    # This avoids silently interpreting a specific calendar day as a whole month.
    text = re.sub(
        rf"\bbetween (?:the )?({_DAY_NUMBER}) and (?:the )?({_DAY_NUMBER}) (?:of )?({_MONTH_WORD})\b",
        r"between \1 \3 and \2 \3",
        text,
    )
    text = re.sub(
        rf"\bbetween ({_MONTH_WORD}) ({_DAY_NUMBER}) and ({_DAY_NUMBER})\b",
        r"between \1 \2 and \1 \3",
        text,
    )
    text = re.sub(
        rf"\b({_MONTH_WORD}) ({_DAY_NUMBER}) ({_BRIDGE}) ({_DAY_NUMBER})\b",
        r"\1 \2 to \1 \4",
        text,
    )
    text = re.sub(
        rf"\b({_DAY_NUMBER}) ({_BRIDGE}) ({_DAY_NUMBER}) (?:of )?({_MONTH_WORD})\b",
        r"\1 \4 to \3 \4",
        text,
    )
    text = re.sub(
        rf"\bngay (\d{{1,2}}) {_BRIDGE} (?:ngay )?(\d{{1,2}}) thang (\d{{1,2}})\b",
        r"ngay \1 thang \3 den ngay \2 thang \3",
        text,
    )
    years = set(re.findall(r"\b\d{4}\b", text))
    days: list[date] = []
    for item in _DAY.finditer(text):
        if item["iso"]:
            year, month, day = map(int, re.split(r"[-/]", item["iso"]))
        elif item["numeric"]:
            day, month, year = map(int, item["numeric"].split("/"))
            # dd/mm/yyyy is conventional Vietnamese. Ask about ambiguous English dates.
            if day <= 12 and day != month and not re.search(r"\b(?:ngay|don|khach|thang)\b", text):
                raise ValueError
        else:
            if not item["year"] and len(years) != 1:
                raise ValueError
            year = int(item["year"] or next(iter(years)))
            month = int(item["vn"]) if item["vn"] else _NAMES[item["month"] or item["after"]]
            day = int(re.sub("[a-z]", "", item["vi"] or item["day"] or item["before"]))
        days.append(date(year, month, day))
    for pattern, offset in [(r"\b(today|hom nay)\b", 0), (r"\b(yesterday|hom qua)\b", 1)]:
        if re.search(pattern, text):
            days.append(today - timedelta(days=offset))
    if not days:
        return None
    rest = _DAY.sub(" ", text)
    if len(days) > 2 or days[0] > days[-1] or _MONTH.search(rest) or re.search(r"\b\d{4}\b", rest):
        raise ValueError
    if len(days) == 2 and not re.search(r"\b(?:through|to|den|between|giua)\b|[-–—]", rest):
        raise ValueError
    return days[0], days[-1] + timedelta(days=1)


def period(text: str, today: date, compare: bool) -> Period | None:
    """Raise ValueError for ambiguous dates instead of quietly dropping a time filter."""
    first = today.replace(day=1)
    # Normalize written months, dotted abbreviations and compact date ranges.
    text = re.sub(r"\b(theo|moi|tung|hang) thang (?:trong )?nam (?=\d{4})", r"monthly nam ", text)
    text = _NAMED_MONTH.sub(lambda m: f"thang {_COUNTS[m[1]]} ", text).strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\b(?:thang )?t(\d{1,2})(?=[ /]\d{4}|\b)", r"thang \1", text)
    text = re.sub(rf"\b({_MONTH_WORD})[-–—](?=[a-z])", r"\1 to ", text)
    text = re.sub(r"(?<=\d)[–—](?=\d)", " to ", text)
    text = re.sub(r"(?<=\d) - (?=\d)", " to ", text)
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
    if re.search(
        r"\b((?:last|past|previous) (two|2) (?:full |complete )?months|(2|hai) thang (qua|truoc|gan nhat))\b",
        text,
    ):
        return _shift(first, -2), first

    span = re.search(r"\b(?:(?:last|past) (\d+) days?|(\d+) ngay (?:qua|gan day))\b", text)
    if span:
        count = int(span[1] or span[2])
        if not 1 <= count <= 3660:
            raise ValueError
        return today - timedelta(days=count - 1), today + timedelta(days=1)

    calendar = _calendar_days(text, today)
    if calendar:
        return calendar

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
        # A union is representable as one half-open interval only when adjacent.
        if (
            len(dates) == 2
            and re.search(r"\b(or|hoac)\b", text)
            and (compare or not two_months(begin, finish))
        ):
            raise ValueError
        if (
            len(dates) == 2
            and not compare
            and not re.search(r"\b(to|through|den|sang|between|giua)\b", text)
            and not (two_months(begin, finish) and re.search(r"\b(and|va|or|hoac)\b", text))
        ):
            raise ValueError
        return begin, finish

    if re.search(
        r"\b(?:ngay \d+|day \d+|thang (?!trong\b)\w+ nam \d{4}|(?:last|past) \w+ months?)\b", text
    ):
        raise ValueError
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
