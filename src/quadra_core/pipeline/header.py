"""Find who issued a receipt and when: what is printed around the items."""

from __future__ import annotations

import datetime
import re
from collections import Counter

from quadra_core.pipeline.lexicon import is_heading, role
from quadra_core.pipeline.lines import Line

# 28/08/24, 17-09-2026, 1.6.22: day and month in the order the country writes
# them. A year glued to the time, '24-02-202618:24', still ends after 4 digits.
_DAY_MONTH = re.compile(r"(?<!\d)(\d{1,2})([/.-])(\d{1,2})\2(20\d{2}|\d{2})")
_YEAR_FIRST = re.compile(r"(?<!\d)(20\d{2})([/.-])(\d{1,2})\2(\d{1,2})(?!\d)")
# The month as a word, in English or Italian: '25 MAR 2018', 'Mar 25, 2018',
# '26 Ago 2026'. Its first three letters name it; the two languages are listed
# a year apart. Only a month's whole name or those three letters count, and no
# price may follow: '2 MARGHERITA 12,00' is two pizzas.
_MONTHS = (
    *("january", "february", "march", "april", "may", "june", "july", "august"),
    *("september", "october", "november", "december"),
    *("gennaio", "febbraio", "marzo", "aprile", "maggio", "giugno", "luglio"),
    *("agosto", "settembre", "ottobre", "novembre", "dicembre"),
)
_MONTH = "(?P<month>" + "|".join(f"{m[:3]}(?:{m[3:]})?" for m in _MONTHS) + ")"
_DAY_NAME = re.compile(
    rf"(?<!\d)(?P<day>\d{{1,2}})[\s./-]{{0,2}}{_MONTH}[\s.,/-]{{0,2}}"
    r"(?P<year>20\d{2}|\d{2})(?![\d.,]\d|\d)",
    re.IGNORECASE,
)
_NAME_DAY = re.compile(
    rf"\b{_MONTH}[\s.]{{0,2}}(?P<day>\d{{1,2}})[\s,]{{1,3}}(?P<year>20\d{{2}})(?!\d)",
    re.IGNORECASE,
)
# The time printed after it: '12:10', '13.57', '10:17:32 PM'.
_TIME = re.compile(
    r"\W{0,3}([01]?\d|2[0-3])[:.]([0-5]\d)(?!\d)(?:[:.]\d\d)?\s?(?:([ap])\.?m\b)?",
    re.IGNORECASE,
)

# Italian VAT number: 11 digits behind 'P.IVA', 'Partita IVA' or 'P.I:'.
_VAT_ID = re.compile(
    r"\bP(?:ARTITA|ART)?\W{0,2}I(?:VA)?\W{0,3}(?:IT)?\s?(\d{11})(?!\d)", re.IGNORECASE
)

# Where an Italian receipt's header ends: 'DOCUMENTO COMMERCIALE di vendita o
# prestazione'.
_BODY = re.compile(r"documento|commerciale|vendita|prestazione", re.IGNORECASE)
# Header lines that are not the shop's name.
_NOT_A_NAME = re.compile(
    r"non fiscale|scontrino|www\.|\.it\b|\bcopy\b"
    r"|^(?:via|viale|piazza|corso|tel|receipt|invoice)\b",
    re.IGNORECASE,
)
# A company's registration number behind its name: '99 SPEED MART S/B (519537-X)'.
_REGISTRATION = re.compile(r"\([^)]*\d[^)]*\)?\s*$")
# How many lines down the shop's name may be printed.
_NAME_REACH = 8


def _date(year: int, month: int, day: int) -> datetime.date | None:
    try:
        return datetime.date(year, month, day)
    except ValueError:
        return None


def date(lines: list[Line]) -> dict[str, str | None]:
    """Return the day the receipt was issued, as ISO, and the time if printed.

    The date with a time beside it is the one the till printed; without one,
    the first date. Where both orders are possible the day comes first, as
    most of the world writes it, unless another date on the receipt says
    otherwise.
    """
    # Each date found: its line, year, month, day and the time beside it. In
    # `loose` the last two numbers are as printed, day and month in either order.
    found: list[tuple[int, int, int, int, str | None]] = []
    loose: list[tuple[int, int, int, int, str | None]] = []
    for at, line in enumerate(lines):
        text = line.text
        for match in _YEAR_FIRST.finditer(text):
            year, _, month, day = match.groups()
            time = _time_after(text, match)
            found.append((at, int(year), int(month), int(day), time))
        for match in _DAY_MONTH.finditer(text):
            first, _, second, year = match.groups()
            time = _time_after(text, match)
            loose.append((at, _year(year), int(first), int(second), time))
        for pattern in (_DAY_NAME, _NAME_DAY):
            for match in pattern.finditer(text):
                prefix = match["month"][:3].lower()
                named = next(i for i, m in enumerate(_MONTHS) if m[:3] == prefix)
                time = _time_after(text, match)
                found.append(
                    (at, _year(match["year"]), named % 12 + 1, int(match["day"]), time)
                )
    # Only a date with its time can say the month comes first: '8/14/16' is
    # also a street number.
    witnesses = [seen for seen in loose if seen[4]] or loose
    if any(second > 12 for _at, _year_, _first, second, _time in witnesses):
        found += loose
    else:
        found += [(at, year, month, day, time) for at, year, day, month, time in loose]

    dates = [
        (day, time)
        for _at, year, month, number, time in sorted(found, key=lambda seen: seen[0])
        if (day := _date(year, month, number))
    ]
    if not dates:
        return {"value": None, "time": None}
    # The till's own date has the time beside it, and may be printed twice.
    pool = [(day, time) for day, time in dates if time] or dates[:1]
    day = Counter(day for day, _time in pool).most_common(1)[0][0]
    time = next((time for other, time in pool if other == day), None)
    return {"value": day.isoformat(), "time": time}


def _year(digits: str) -> int:
    """Return the year two or four digits spell: '24' is 2024."""
    return int(digits) + (2000 if len(digits) == 2 else 0)


def _time_after(text: str, date_match: re.Match[str]) -> str | None:
    """Return the time printed right after a date, as HH:MM on a 24-hour clock."""
    match = _TIME.match(text, date_match.end())
    if not match:
        return None
    hour, half = int(match.group(1)), match.group(3)
    if half and hour <= 12:  # '22:17PM' is already on a 24-hour clock
        hour = hour % 12 + (12 if half in "pP" else 0)
    return f"{hour:02d}:{match.group(2)}"


def _valid_vat_id(digits: str) -> bool:
    """Check an Italian VAT number's last digit, which guards the other ten."""
    total = 0
    for position, char in enumerate(digits):
        value = int(char)
        if position % 2:
            value = value * 2 - 9 if value > 4 else value * 2
        total += value
    return total % 10 == 0


def merchant(lines: list[Line], first_item: int | None) -> dict[str, str | None]:
    """Return the shop's name, from the top of the receipt, and its VAT number."""
    vat_id = next(
        (
            match.group(1)
            for line in lines
            for match in _VAT_ID.finditer(line.text)
            if _valid_vat_id(match.group(1))
        ),
        None,
    )
    name = None
    for line in lines[
        : min(_NAME_REACH, len(lines) if first_item is None else first_item)
    ]:
        cleaned = _REGISTRATION.sub("", line.text).strip(" *-=_,:;|'\"\N{BLACK STAR}")
        # Below the document's title or the column headings there is no name.
        if _BODY.search(cleaned) or is_heading(cleaned):
            break
        letters = sum(c.isalpha() for c in cleaned)
        digits = sum(c.isdigit() for c in cleaned)
        if (
            # An address, a phone number or a product has figures in it; a
            # name has few, as in '99 SPEED MART'.
            letters >= max(2, 4 * digits)
            and digits <= 2
            and not _NOT_A_NAME.search(cleaned)
            and not role(cleaned)
        ):
            name = cleaned
            break
    return {"name": name, "vat_id": vat_id}
