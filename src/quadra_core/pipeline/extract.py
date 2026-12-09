"""Turn lines of words into receipt items and footer amounts.

Nothing here knows a shop. Prices are found by their column, quantities by
arithmetic, and the footer by the words every receipt uses for its totals.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal
from typing import NamedTuple

from quadra_core.pipeline.lexicon import is_heading, role
from quadra_core.pipeline.lines import (
    Block,
    Line,
    Word,
    discover_price_column,
    median_glyph_height,
    text_block,
)
from quadra_core.pipeline.money import (
    CURRENCY,
    Format,
    detect_format,
    parse_amount,
    parse_quantity,
    times,
)


@dataclass(slots=True)
class LineItem:
    """One product line off the receipt."""

    description: str
    quantity: Decimal
    quantity_source: str  # "parsed" | "reconstructed" | "modifier" | "implicit"
    unit_price_minor: int
    line_total_minor: int
    vat_code: str | None
    confidence: float
    line_index: int
    bbox: tuple[int, int, int, int]
    flags: list[str] = field(default_factory=list)
    # Whether the name was printed on the line beside the price, not on it.
    borrowed_name: bool = False


@dataclass(slots=True)
class Adjustment:
    """A discount printed among the items."""

    label: str
    amount_minor: int
    line_index: int
    # Set when the amount was worked out from the total, which was read only once.
    unconfirmed: bool = False


@dataclass(slots=True)
class Charge:
    """An amount printed around the total: tax, service, a discount, rounding."""

    kind: str  # "tax" | "service" | "discount" | "rounding"
    label: str
    amount_minor: int
    line_index: int
    # Whether the total only adds up with this amount counted in. Tax printed on
    # a receipt whose prices already include it is not.
    applied: bool = False


@dataclass(slots=True)
class Payment:
    """One way the receipt was paid: 'Pagamento elettronico', 'CASH'."""

    label: str
    amount_minor: int
    line_index: int


@dataclass(slots=True)
class Extraction:
    """Everything pulled off one receipt."""

    fmt: Format = field(default_factory=Format)
    items: list[LineItem] = field(default_factory=list)
    adjustments: list[Adjustment] = field(default_factory=list)
    charges: list[Charge] = field(default_factory=list)
    # Tax printed below the total, which is already inside it.
    tax_breakdown_minor: int = 0
    subtotal_minor: int | None = None
    printed_total_minor: int | None = None
    # Set when a person typed the total in; nothing downstream may overrule it.
    printed_total_supplied: bool = False
    payments: list[Payment] = field(default_factory=list)
    change_minor: int = 0
    # 'Importo pagato': what was paid in all, change already taken off.
    paid_minor: int | None = None
    warnings: list[str] = field(default_factory=list)
    # Lines that looked like products but had no readable price.
    skipped_lines: list[int] = field(default_factory=list)
    # Where the tax letters sit, as a fraction of the text width, if found.
    vat_column: float | None = None

    @property
    def settled_minor(self) -> int | None:
        """What the payment lines say the receipt came to, or None without any."""
        if self.paid_minor is not None:
            return self.paid_minor
        if self.payments:
            return sum(p.amount_minor for p in self.payments) - self.change_minor
        return None


# OCR often splits a price at the separator ('0,' '48-S'). Join halves closer than
# this many glyph heights, or the wider ratio when the split is at the separator.
_JOIN_GAP_RATIO = 0.6
_SEPARATOR_JOIN_GAP_RATIO = 1.0
_AT_SEPARATOR = re.compile(r"\d[,.;:]$|^[,.;:]\d")

# How close to the price column an amount must sit: tight first, then loose enough
# for a curled roll but never far enough to reach the description.
_COLUMN_MARGINS = (0.03, 0.2)

# Creases and shadows come back as punctuation or stray letters around the name.
_EDGE_NOISE_CONF = 80.0
_TRAILING_NOISE_CONF = 40.0

# A total is printed taller than the items, even when its label is misread.
_TALL_LINE_RATIO = 1.9

# A tax letter beside the price, such as '*c' or 'B'. OCR mangles the asterisk.
_VAT_CODE = re.compile(r"\W{0,2}[A-Za-z]?([A-Da-d])\W{0,2}")
# How far from the tax-letter column a word may sit and still be read as one.
_VAT_MARGIN = 0.06

# A line that is only a quantity and a unit price: '8 x 2,99', '2 PZ X E. 1,59',
# '0,456 kg x 12,90 EUR/kg'. Only a barcode may come before it. Such a line is
# never an item, even when its unit price sits in the price column.
_MODIFIER = re.compile(
    r"\W*(?:\d{5,}\W+)?(\d+(?:[.,]\d+)?)\s*[^\W\d_]{0,3}\s*[xX\u00d7*@]\W*(?:E\.?|EUR)?\W*"
    r"(\d\S*\d|\d)\W*(?:\s\D{1,6})?"
)
# What a quantity line is made of: a barcode in front, two numbers (OCR reads
# the comma of '2,99' as ';' or ':' often enough) and short words between them.
_BARCODE = re.compile(r"^\W*\d{5,}\W")
_NUMBER = re.compile(r"\d+(?:[.,;:]+\d+)*")
_LETTERS = re.compile(r"[^\W\d_]+")
# A unit price printed to a tenth of a cent: '0,120'.
_FINE = re.compile(r"\d+[.,]\d{3}")

# A row's tax rate, printed between its name and its price: '10,00%'.
_RATE = re.compile(r"\d{1,2}(?:[.,]\d{1,2})?%")
# A count of things bought: '2', 'x2', '3x'. Not 'X3' in capitals, which
# Italian names end with for a pack of three: 'TONNO GR.80 X3'.
_COUNT = re.compile(r"[x*]?\d{1,3}[xX*]?")

_CURRENCY_MARK = re.compile(rf"(?:{CURRENCY})\.?:?", re.IGNORECASE)

# A date as receipts print it: 01/06/2022, 1.6.22, 2022-06-01.
_DATE = re.compile(r"\b\d{1,4}[/.-]\d{1,2}[/.-]\d{2,4}\b")

# The share of item lines that must show a quantity in one place for it to be a column.
_COLUMN_SHARE = 0.5
MAX_QUANTITY = 1000
# No country taxes a shop's goods at more rates than this.
_MAX_RATES = 4
# The share of items with a name above them that shows names run over two lines.
_WRAPPED_SHARE = 0.4
# A name has two letters in a row.
NAMED = re.compile(r"[^\W\d_]{2,}")
# An amount, however garbled: a digit, a separator, two digits.
_AMOUNT_LIKE = re.compile(r"\d[.,;:]\d\d")

# Footer lines that end the items. Payments only count once one of these is seen,
# since 'CARTA' and 'BAR' are also things people buy.
_FOOTER_START = frozenset({"subtotal", "total", "tax"})
_CHARGES = frozenset({"tax", "service", "discount", "rounding"})
# Labels that, with an amount, are only printed below the items.
_BELOW_ITEMS = frozenset({"subtotal", "total", "payment", "change", "paid"})


class Money(NamedTuple):
    """An amount on a line: the words it spans, and what it comes to."""

    first: int
    last: int
    minor: int


def _is_noise(word: Word) -> bool:
    """Whether a word at either end of a description is junk, not part of the name."""
    if not any(c.isalnum() for c in word.text):
        return True
    return (
        len(word.text) == 1 and not word.text.isdigit() and word.conf < _EDGE_NOISE_CONF
    )


def _is_trailing_noise(word: Word) -> bool:
    """Tell whether a short unsure word after a name is a speck, as in 'SHOPPER vi'."""
    return _is_noise(word) or (
        len(word.text) <= 2
        and not any(c.isdigit() for c in word.text)
        and word.conf < _TRAILING_NOISE_CONF
    )


def strip_noise(words: list[Word]) -> list[Word]:
    """Drop junk words from both ends of a description."""
    first, last = 0, len(words)
    while first < last and _is_noise(words[first]):
        first += 1
    while last > first + 1 and _is_trailing_noise(words[last - 1]):
        last -= 1
    return words[first:last] or words


def money_tokens(line: Line, fmt: Format) -> list[Money]:
    """Return every amount on the line, joining a number OCR split in two."""
    out: list[Money] = []
    glyph = median_glyph_height(line.words)
    i = 0
    while i < len(line.words):
        word = line.words[i]
        minor = parse_amount(word.text, fmt)
        if minor is None and i + 1 < len(line.words):
            nxt = line.words[i + 1]
            at_separator = _AT_SEPARATOR.search(word.text) or _AT_SEPARATOR.search(
                nxt.text
            )
            reach = _SEPARATOR_JOIN_GAP_RATIO if at_separator else _JOIN_GAP_RATIO
            if nxt.left - word.right <= glyph * reach and fmt.places:
                joined = parse_amount(word.text + nxt.text, fmt)
                if joined is not None:
                    out.append(Money(i, i + 1, joined))
                    i += 2
                    continue
        if minor is not None:
            out.append(Money(i, i, minor))
        i += 1
    return out


def price_of(
    line: Line, money: list[Money], block: Block, column: tuple[float, float] | None
) -> Money | None:
    """Return the line's price: its rightmost amount in the price column, or near it."""
    if column is None:
        return money[-1] if money else None
    low, high = column
    for margin in _COLUMN_MARGINS:
        near = [
            m
            for m in money
            if low - margin <= block.fraction(line.words[m.last].right) <= high + margin
        ]
        if near:
            # A second column of zeros (a discount, a deposit) is not the price.
            return next((m for m in reversed(near) if m.minor), near[-1])
    return None


def read_vat_code(text: str) -> str | None:
    """Return the tax letter a word spells, or None if it is not one."""
    marker = _VAT_CODE.fullmatch(text)
    return marker.group(1).lower() if marker else None


def name_words(words: list[Word], block: Block, vat_column: float | None) -> list[Word]:
    """Return the words that name a line: left of the tax letters, junk trimmed."""
    if vat_column is not None:
        words = [w for w in words if block.fraction(w.cx) < vat_column - _VAT_MARGIN]
    return strip_noise(words)


def description_confidence(words: list[Word]) -> float:
    """How sure the OCR is of a name: the mean over its words, 0 to 1.

    Not the minimum, since OCR scores correct abbreviations like 'ESSEL.X6' low.
    """
    return round(sum(w.conf for w in words) / len(words) / 100, 3)


@dataclass(slots=True)
class _Row:
    """One line of the item area that carries a price."""

    line: Line
    money: list[Money]
    price: Money


@dataclass(slots=True)
class _Layout:
    """Where this receipt prints quantities and tax letters, judged over its rows."""

    leading_quantity: bool = False
    trailing_quantity: bool = False
    vat_column: float | None = None
    # The number beside each price is its tax rate, '10,00', not a unit price.
    rate_column: bool = False


def _leading(row: _Row) -> Decimal | None:
    """Return the whole number a row starts with, if anything follows it."""
    first = row.line.words[0].text
    if row.price.first < 2 or not _COUNT.fullmatch(first):
        return None
    return parse_quantity(first)


def _trailing(row: _Row) -> Decimal | None:
    """Return the whole number printed just left of the price, after the name."""
    index = row.price.first - 1
    if index < 1 or not _COUNT.fullmatch(row.line.words[index].text):
        return None
    return parse_quantity(row.line.words[index].text)


def _beside(row: _Row) -> Money | None:
    """Return the amount printed just left of the row's price, if there is one."""
    return next((m for m in row.money if m.last == row.price.first - 1), None)


def _layout(rows: list[_Row], block: Block, fmt: Format) -> _Layout:
    if not rows:
        return _Layout()
    needed = max(1.0, len(rows) * _COLUMN_SHARE)
    beside = [m.minor for row in rows if (m := _beside(row))]
    spots = [
        block.fraction(word.cx)
        for row in rows
        if row.price.first
        and read_vat_code((word := row.line.words[row.price.first - 1]).text)
    ]
    return _Layout(
        leading_quantity=sum(_leading(r) is not None for r in rows) >= needed,
        trailing_quantity=sum(_trailing(r) is not None for r in rows) >= needed,
        # One letter-shaped word is not a column.
        vat_column=sorted(spots)[len(spots) // 2] if len(spots) >= 2 else None,
        # Tax rates are a few round numbers under a hundred, the same all down
        # the receipt.
        rate_column=len(beside) >= needed
        and len(set(beside)) <= _MAX_RATES
        and all(
            value % 10**fmt.places == 0 and 0 < value < 100 * 10**fmt.places
            for value in beside
        ),
    )


def _quantity(row: _Row, layout: _Layout) -> tuple[Decimal, int, str, set[int]]:
    """Work out (quantity, unit price, source, words used) for one row.

    A quantity and a unit price printed on the row prove themselves by
    multiplying to its price. A bare number counts only where the receipt has a
    quantity column and it divides the price.
    """
    words, price = row.line.words, row.price
    total = price.minor
    for unit in reversed([m for m in row.money if m.last < price.first]):
        if unit.minor <= 0:
            continue
        for index in range(price.first):
            quantity = parse_quantity(words[index].text)
            if (
                quantity is not None
                and not unit.first <= index <= unit.last
                and quantity <= MAX_QUANTITY
                and abs(times(quantity, unit.minor) - total) <= 1
            ):
                used = {index, *range(unit.first, unit.last + 1)}
                return quantity, unit.minor, "parsed", used

    beside = _beside(row)
    near = set(range(beside.first, beside.last + 1)) if beside else set()
    rate = near if layout.rate_column else set()
    # A unit price beside the total, its quantity unreadable: divide to get it.
    if beside and not rate and beside.minor > 0 and total > 0:
        quantity = (Decimal(total) / beside.minor).quantize(Decimal("0.001"))
        if quantity <= MAX_QUANTITY:
            return quantity, beside.minor, "reconstructed", near

    for wanted, read, index in (
        (layout.leading_quantity, _leading, 0),
        (layout.trailing_quantity, _trailing, price.first - 1),
    ):
        quantity = read(row)
        # '2' is a quantity only in a quantity column; 'x2' says so itself.
        marked = quantity is not None and not words[index].text.isdigit()
        if quantity is not None and (wanted or marked) and total % int(quantity) == 0:
            return quantity, total // int(quantity), "parsed", {index} | rate
    return Decimal(1), total, "implicit", rate


def _vat(row: _Row, block: Block, layout: _Layout) -> tuple[int, str | None]:
    """Return where the description ends, and the tax letter if one was read."""
    words, total_index = row.line.words, row.price.first
    if layout.vat_column is None:
        # No column to go by: only a marked letter such as '*a', left of the price.
        text = words[total_index - 1].text if total_index else ""
        code = None if text.isalnum() else read_vat_code(text)
        return (total_index - 1 if code else total_index), code
    # From the tax-letter column rightwards there is only the letter and crease noise.
    end = next(
        (
            i
            for i, word in enumerate(words[:total_index])
            if block.fraction(word.cx) >= layout.vat_column - _VAT_MARGIN
        ),
        total_index,
    )
    for word in words[end:total_index]:
        code = read_vat_code(word.text)
        if code and abs(block.fraction(word.cx) - layout.vat_column) <= _VAT_MARGIN:
            return end, code
    return end, None


def _item(
    row: _Row, block: Block, layout: _Layout, beside: Line | None
) -> LineItem | None:
    """Build the item for one priced row, named by the line beside it if nameless."""
    line = row.line
    quantity, unit, source, used = _quantity(row, layout)
    end, vat_code = _vat(row, block, layout)
    named = strip_noise(
        [
            w
            for i, w in enumerate(line.words[:end])
            # The 'x' and '@' of '2 x @ 12.000' go with the numbers.
            if i not in used
            and not (used and w.text in {"x", "X", "@", "*"})
            # '10,00%' is the row's tax rate.
            and not _RATE.fullmatch(w.text)
        ]
    )
    borrowed = (
        not any(c.isalpha() for w in named for c in w.text) and beside is not None
    )
    if borrowed:
        named = strip_noise(beside.words)
    if not named:
        return None
    return LineItem(
        description=" ".join(w.text for w in named),
        quantity=quantity,
        quantity_source=source,
        unit_price_minor=unit,
        line_total_minor=row.price.minor,
        vat_code=vat_code,
        confidence=description_confidence(named),
        line_index=line.index,
        bbox=line.bbox,
        borrowed_name=borrowed,
    )


def _modifier(line: Line, fmt: Format) -> list[tuple[Decimal, Decimal]]:
    """Read a line that is only a quantity and a unit price, whichever comes first.

    '8 x 2,99', '2 PZ X E. 1,59', '0,456 kg x 12,90 EUR/kg', 'Cad 0,30 Pz. 6',
    '2 x 0,120 EUR'. Returns the (quantity, unit price) readings the line
    allows, likeliest first: the price of the item beside it says which holds.
    """
    text = _BARCODE.sub("", line.text)
    numbers = _NUMBER.findall(text)
    if len(numbers) != 2 or any(len(word) > 4 for word in _LETTERS.findall(text)):
        return []
    orders = (numbers, numbers[::-1])
    # A unit price as money first, then one to a tenth of a cent, '0,120'.
    units = [(count, parse_amount(unit, fmt)) for count, unit in orders] + [
        (count, Decimal(unit.replace(",", ".")) * 100)
        for count, unit in orders
        if fmt.places == 2 and _FINE.fullmatch(unit)
    ]
    return [
        (quantity, Decimal(unit))
        for count, unit in units
        if (quantity := parse_quantity(count)) is not None and unit and unit > 0
    ]


def _attach(
    modifiers: list[tuple[int, list[tuple[Decimal, Decimal]]]],
    items: list[LineItem],
    warnings: list[str],
) -> None:
    """Give each quantity line to the neighbouring item its arithmetic fits.

    The item printed below is tried first, then the one above.
    """
    for line_index, readings in modifiers:
        below = next((i for i in items if i.line_index > line_index), None)
        above = next((i for i in reversed(items) if i.line_index < line_index), None)
        fit = next(
            (
                (item, quantity, unit)
                for quantity, unit in readings
                for item in (below, above)
                if item is not None
                and abs(times(quantity, unit) - item.line_total_minor) <= 1
            ),
            None,
        )
        if fit is None:
            warnings.append(f"modifier_unattached:line{line_index}")
            continue
        item, quantity, unit = fit
        item.quantity, item.unit_price_minor = quantity, times(Decimal(1), unit)
        item.quantity_source = "modifier"


def _unwrap(items: list[LineItem], unpriced: dict[int, Line], taken: set[int]) -> None:
    """Give items the first half of a name printed over two lines.

    'DECO'PISELLI MEDI LATTA G' above 'R.410 10,00% 1,90'. On a receipt that
    prints one line per item, a name with no price above an item is an item
    whose price was not read, so the receipt as a whole has to show the habit.
    It also has to print column headings, which say that what stands under
    them starts an item: without them such lines may be notes under the item
    above, 'No ice', as may any that follow the last item.
    """
    first = min((item.line_index for item in items), default=0)
    last = max((item.line_index for item in items), default=0)
    headed = any(i < first and is_heading(l.text) for i, l in unpriced.items())
    notes = any(
        i > last and i not in taken and NAMED.search(l.text)
        for i, l in unpriced.items()
    )
    if not headed or notes:
        return
    wrapped = [
        (item, above)
        for item in items
        if not item.borrowed_name
        and (above := unpriced.get(item.line_index - 1)) is not None
        and above.index not in taken
        and NAMED.search(above.text)
        # An amount, however garbled, makes it an item of its own.
        and not _AMOUNT_LIKE.search(above.text)
    ]
    if len(wrapped) < max(2.0, len(items) * _WRAPPED_SHARE):
        return
    for item, above in wrapped:
        words = strip_noise(above.words)
        item.description = " ".join([*(w.text for w in words), item.description])
        taken.add(above.index)


def _footer(lines: list[Line], fmt: Format, out: Extraction) -> None:
    """Read the subtotal, the charges, the total, the payments and the change."""
    labelled = [
        (kind, money[-1].minor, line)
        for line in lines
        if (kind := role(line.text)) and (money := money_tokens(line, fmt))
    ]
    # The total is the last one printed before the first payment.
    paying = next(
        (
            i
            for i, (kind, _a, _l) in enumerate(labelled)
            if kind in {"payment", "change", "paid"}
        ),
        len(labelled),
    )
    totals = [
        i for i, (kind, _a, _l) in enumerate(labelled[:paying]) if kind == "total"
    ]
    final = totals[-1] if totals else None

    late: list[Charge] = []  # tax and rounding printed under the total
    for index, (kind, amount, line) in enumerate(labelled):
        before_total = final is None or index < final
        if kind == "total" and index == final:
            out.printed_total_minor = abs(amount)
        elif (
            kind in {"subtotal", "total"}
            and before_total
            and out.subtotal_minor is None
        ):
            # 'TOTAL', then rounding, then 'TOTAL ROUNDED': the first is a subtotal.
            out.subtotal_minor = abs(amount)
        elif kind in _CHARGES and before_total:
            signed = -abs(amount) if kind == "discount" else amount
            out.charges.append(Charge(kind, line.text, signed, line.index))
        elif kind in {"tax", "rounding"}:
            # Tax printed under the total is a breakdown of it, as a rule.
            out.tax_breakdown_minor += abs(amount) if kind == "tax" else 0
            late.append(Charge(kind, line.text, amount, line.index))
        elif kind == "paid" and out.paid_minor is None:
            out.paid_minor = abs(amount)
        elif kind == "payment" and out.paid_minor is None:
            # Payments listed after the amount paid only break it down again.
            label = [w.text for w in line.words if parse_amount(w.text, fmt) is None]
            out.payments.append(Payment(" ".join(label), abs(amount), line.index))
        elif kind == "change":
            out.change_minor = abs(amount)
    _paid_on_top(out, late)


def _paid_on_top(out: Extraction, late: list[Charge]) -> None:
    """Add what is printed under the total, when that much more was paid.

    'TOTAL', the tax, then the sum of the two paid: the total was before tax.
    Or the total, then a line with the cents it is rounded by or with the
    rounded sum, which is what was paid.
    """
    printed, settled = out.printed_total_minor, out.settled_minor
    if None in {printed, settled} or printed == settled:
        return
    gap = settled - printed
    tax = [c for c in late if c.kind == "tax"]
    rounding = [
        c
        for c in late
        if c.kind == "rounding" and abs(c.amount_minor) in {abs(gap), settled}
    ]
    if tax and sum(abs(c.amount_minor) for c in tax) == gap:
        added = [
            Charge(c.kind, c.label, abs(c.amount_minor), c.line_index) for c in tax
        ]
        out.tax_breakdown_minor = 0
    elif rounding:
        first = rounding[0]
        added = [Charge(first.kind, first.label, gap, first.line_index)]
    else:
        return
    out.charges += added
    out.subtotal_minor = out.subtotal_minor or printed
    out.printed_total_minor = settled


def _without_currency(line: Line, fmt: Format) -> Line:
    """Drop a currency mark printed as its own word before an amount: 'Rp. 39.000'."""
    words = [
        word
        for word, after in zip(line.words, [*line.words[1:], None], strict=True)
        if not (
            after is not None
            and _CURRENCY_MARK.fullmatch(word.text)
            and parse_amount(after.text, fmt) is not None
        )
    ]
    return Line(words, line.index)


def _in_column(text: str, fmt: Format) -> bool:
    """Whether a word can mark the price column.

    Whole-number currencies print quantities that look like prices, so there
    only three digits or more count.
    """
    amount = parse_amount(text, fmt)
    return amount is not None and (fmt.places > 0 or abs(amount) >= 100)


def _headings(lines: list[Line], fmt: Format) -> int | None:
    """Return where the column headings over the items are, if they are printed.

    They stand above the totals and the payments; headings printed below
    those head something else, the tax table say.
    """
    found = None
    for position, line in enumerate(lines):
        kind = role(line.text)
        if kind in _BELOW_ITEMS and money_tokens(line, fmt):
            break
        if len(line.words) > 1 and kind in {None, "tax"} and is_heading(line.text):
            found = position
    return found


def _split(
    lines: list[Line], fmt: Format, block: Block, column: tuple[float, float] | None
) -> tuple[list[_Row], list[Line], int]:
    """Split the receipt into priced rows, the lines between them, and the footer.

    The items run up to the first footer label, or the first tall line: a total
    is printed taller than the items even when its label is misread.
    """
    glyph = median_glyph_height([w for line in lines for w in line.words])
    rows: list[_Row] = []
    # The items start below their column headings: nothing above is an item,
    # and no label up there, 'P.IVA' say, ends them.
    heading = _headings(lines, fmt)
    unpriced: list[Line] = [] if heading is None else [lines[heading]]
    start = 0 if heading is None else heading + 1
    for position, line in enumerate(lines[start:], start):
        # The time beside a date, '12:39', reads as a price with a misread comma.
        if _DATE.search(line.text):
            continue
        kind = role(line.text)
        money = money_tokens(line, fmt)
        price = price_of(line, money, block, column)
        tall = median_glyph_height(line.words) > glyph * _TALL_LINE_RATIO
        if (price and kind in _FOOTER_START) or (
            rows and (kind in _FOOTER_START or kind == "count" or (price and tall))
        ):
            return rows, unpriced, position
        if price is None or _MODIFIER.fullmatch(line.text):
            unpriced.append(line)
        else:
            rows.append(_Row(line, money, price))
    return rows, unpriced, len(lines)


def _read_rows(
    rows: list[_Row], unpriced: list[Line], block: Block, out: Extraction
) -> None:
    """Turn the priced rows into items and discounts, and note the lines left over."""
    layout = _layout(rows, block, out.fmt)
    out.vat_column = layout.vat_column
    first_row = rows[0].line.index if rows else 0
    by_index = {line.index: line for line in unpriced}
    modifiers = [
        (line.index, readings)
        for line in unpriced
        if line.index >= first_row - 1 and (readings := _modifier(line, out.fmt))
    ]
    taken = {index for index, _readings in modifiers}

    for row in rows:
        line, amount = row.line, row.price.minor
        if amount < 0 or role(line.text) == "discount":
            before = line.words[: row.money[0].first]
            label = name_words(before, block, layout.vat_column)
            # A discount whose minus sign was lost is still a discount.
            out.adjustments.append(
                Adjustment(" ".join(w.text for w in label), -abs(amount), line.index)
            )
            continue
        # 'Populaire Chocolate' on one line, '1 4,500 4,500' on the next, or the
        # other way round: a row with no name takes the free line beside it.
        beside = next(
            (
                by_index[i]
                for i in (line.index - 1, line.index + 1)
                if i in by_index and i not in taken
            ),
            None,
        )
        item = _item(row, block, layout, beside)
        if item is None:
            continue
        if item.borrowed_name:
            taken.add(beside.index)
        out.items.append(item)

    _attach(modifiers, out.items, out.warnings)
    _unwrap(out.items, by_index, taken)
    # A line of column headings says where the items start, even when the first
    # of them lost their prices.
    start = max(
        (l.index for l in unpriced if l.index < first_row and is_heading(l.text)),
        default=first_row,
    )
    # Lines with a name and no price are where a missing amount most likely is.
    out.skipped_lines = [
        line.index
        for line in unpriced
        if line.index > start and line.index not in taken and len(line.words) > 1
    ]


def extract(lines: list[Line]) -> Extraction:
    """Run extraction over a whole receipt."""
    fmt = detect_format(w.text for line in lines for w in line.words)
    out = Extraction(fmt)
    lines = [_without_currency(line, fmt) for line in lines]
    block = text_block(lines)
    column = discover_price_column(lines, lambda text: _in_column(text, fmt))

    rows, unpriced, end = _split(lines, fmt, block, column)
    _read_rows(rows, unpriced, block, out)
    _footer(lines[end:], fmt, out)

    if column is None:
        out.warnings.append("price_column_not_found")
    if not out.items:
        out.warnings.append("no_items_extracted")
    if out.printed_total_minor is None and out.settled_minor is None:
        out.warnings.append("printed_total_not_found")
    return out
