"""Esselunga receipt tests, over OCR of rendered and photographed receipts."""

from __future__ import annotations

import re
from decimal import Decimal

import pytest

from quadra_core.pipeline import recheck
from quadra_core.pipeline.extract import (
    LineItem,
    _attach,
    extract,
    strip_noise,
)
from quadra_core.pipeline.lexicon import role
from quadra_core.pipeline.lines import (
    Line,
    Word,
    drop_speckle,
    group_lines,
    load_tsv,
)
from quadra_core.pipeline.money import Format, parse_amount
from quadra_core.pipeline.review import reasons, status
from quadra_core.pipeline.validate import validate
from quadra_core.testdata import OCR as FIXTURES

# Esselunga loyalty numbers print as '040*******92'; OCR reads the zeros as letter O.
CARD_TOKEN = re.compile(r"\b[O0oQ]?4[O0oQ][A-Za-z0-9*]{5,}\b")

#   A: 0,99 + 0,61 + 0,01 + 2,98 + 0,65 + 0,01                    = 5,25
#   B: 1,19 + 0,99x4 + 1,29 + 1,79 + 1,49 + 23,92 - 7,20          = 26,44
RECEIPT_A_TOTAL = 525
RECEIPT_B_TOTAL = 2644
RECEIPT_B_ITEMS = [119, 99, 99, 99, 99, 129, 179, 149, 2392]


def run(name: str):
    lines = group_lines(drop_speckle(load_tsv((FIXTURES / f"{name}.tsv").read_text())))
    ex = extract(lines)
    return ex, validate(ex)


@pytest.mark.parametrize(
    "name,total",
    [
        ("esselunga_a", RECEIPT_A_TOTAL),
        ("esselunga_b", RECEIPT_B_TOTAL),
        ("esselunga_b_faded", RECEIPT_B_TOTAL),
    ],
)
def test_receipts_parse_and_balance(name, total):
    ex, v = run(name)
    found = reasons(ex, v)
    assert status(ex, found) == "ok", found
    assert v.balanced and v.delta_minor == 0
    assert v.printed_total_minor == total


def test_the_subtotal_is_gross_and_the_computed_total_is_net():
    """Adding the discounts to the subtotal would count them twice."""
    ex, v = run("esselunga_b")
    assert v.items_subtotal_minor == sum(i.line_total_minor for i in ex.items)
    assert v.computed_total_minor == v.items_subtotal_minor - 720
    assert v.computed_total_minor == RECEIPT_B_TOTAL


def test_item_prices_match_the_paper_receipt():
    ex, _ = run("esselunga_b")
    assert [i.line_total_minor for i in ex.items] == RECEIPT_B_ITEMS


def test_two_column_layout_yields_implicit_quantity_without_flagging():
    """Esselunga prints no quantity, so it is an unflagged implicit 1."""
    ex, _ = run("esselunga_a")
    assert len(ex.items) == 6
    assert all(i.quantity == Decimal(1) for i in ex.items)
    assert all(i.quantity_source == "implicit" for i in ex.items)
    assert not any(i.flags for i in ex.items)


@pytest.mark.parametrize("name", ["esselunga_b", "esselunga_b_faded"])
def test_preceding_quantity_modifier_is_attached_to_the_following_item(name):
    """'8 x 2,99' is printed above its item."""
    ex, _ = run(name)
    bondue = next(i for i in ex.items if "BONDUE" in i.description)
    assert bondue.quantity == Decimal(8)
    assert bondue.quantity_source == "modifier"
    assert bondue.unit_price_minor == 299
    assert bondue.line_total_minor == 2392
    # The modifier line itself must not also become an item.
    assert not any(i.line_total_minor == 299 for i in ex.items)


@pytest.mark.parametrize("name", ["esselunga_b", "esselunga_b_faded"])
def test_trailing_sign_discount_is_negative_and_kept_as_an_adjustment(name):
    """'SCONTO FIDATY 30%  7,20-S' is minus 7,20, kept as an adjustment."""
    ex, _ = run(name)
    assert len(ex.adjustments) == 1
    adjustment = ex.adjustments[0]
    assert adjustment.amount_minor == -720
    assert "SCONTO" in adjustment.label.upper()
    assert not any(i.line_total_minor == 720 for i in ex.items)


def test_loyalty_footer_never_reaches_the_totals():
    """Points are printed as '7.261' and must not be read as money."""
    ex, _ = run("esselunga_a")
    assert all(i.line_total_minor < 1000 for i in ex.items)
    assert not any("PUNTI" in i.description.upper() for i in ex.items)
    assert not any("FIDATY" in i.description.upper() for i in ex.items)


def test_payment_lines_are_not_items():
    ex, _ = run("esselunga_b")
    assert not any("PAGAMENTO" in i.description.upper() for i in ex.items)
    assert not any(i.line_total_minor == 1690 for i in ex.items)


def test_description_containing_a_decimal_is_not_split():
    """The '1,5' in 'CLEMENTINE IGP 1,5 KG' is not money."""
    ex, _ = run("esselunga_a")
    clementine = [i for i in ex.items if "IGP" in i.description]
    assert clementine, "item vanished"
    assert clementine[0].line_total_minor == 298
    assert "1,5" in clementine[0].description


# --- Real photograph -------------------------------------------------------------
# esselunga_photo: a low-resolution photo of receipt B, its total unreadable.


def test_real_photograph_parses_every_item():
    ex, _ = run("esselunga_photo")
    assert [i.line_total_minor for i in ex.items] == RECEIPT_B_ITEMS


def test_real_photograph_recovers_the_total_from_the_payment_lines():
    """The printed total is unreadable, but the payments add up to it."""
    ex, v = run("esselunga_photo")
    assert ex.printed_total_minor is None, "fixture no longer exercises the fallback"
    assert ex.payments_minor == [4, 950, 1690]
    assert v.total_source == "payments"
    assert v.printed_total_minor == RECEIPT_B_TOTAL
    assert v.balanced and v.delta_minor == 0


def test_a_total_taken_from_the_payments_is_recorded():
    """The items and the payments agree on their own, so no review is needed."""
    ex, v = run("esselunga_photo")
    assert "printed_total_unreadable_used_payments" in v.warnings
    assert status(ex, reasons(ex, v)) == "ok"


def test_change_is_subtracted_from_amounts_tendered():
    """On a cash sale the payments exceed the total by exactly the change given."""
    ex, _ = run("esselunga_photo")
    ex.change_minor = 500
    ex.payments_minor = [*ex.payments_minor, 500]
    v = validate(ex)
    assert v.printed_total_minor == RECEIPT_B_TOTAL, "change was not netted off"


def test_printed_total_wins_when_both_are_readable():
    """The payments are a fallback, not a replacement."""
    ex, _ = run("esselunga_b")
    assert ex.printed_total_minor == RECEIPT_B_TOTAL
    v = validate(ex)
    assert v.total_source == "printed"


def test_a_misread_payment_loses_to_the_items_and_the_printed_total():
    ex, _ = run("esselunga_b")
    ex.payments_minor = [9999]
    v = validate(ex)
    assert "payment_misread:9999" in v.warnings
    assert v.total_confirmed and v.balanced


def test_totals_that_nothing_can_reconcile_go_to_review():
    ex, _ = run("esselunga_b")
    ex.payments_minor = [9999]
    ex.items[0].line_total_minor += 1
    v = validate(ex)
    assert v.total_disputed
    [reason] = [r for r in reasons(ex, v) if r.field == "total"]
    assert reason.code == "total_disputed"
    assert reason.message == "The total reads 26,44 but the payment reads 99,99."


def test_loyalty_card_is_scrubbed_from_the_committed_fixture():
    """The committed photo fixture carries no loyalty card number."""
    raw = (FIXTURES / "esselunga_photo.tsv").read_text()
    assert not CARD_TOKEN.search(raw)


# --- Real photographs -------------------------------------------------------
# Two low-resolution photos whose printed totals are unreadable.

PHOTO_CASES = [
    ("esselunga_photo_payments", RECEIPT_A_TOTAL, 6),
    ("esselunga_photo_modifier", RECEIPT_B_TOTAL, 9),
]


@pytest.mark.parametrize("name,total,items", PHOTO_CASES)
def test_real_photographs_balance(name, total, items):
    ex, v = run(name)
    assert len(ex.items) == items
    assert v.balanced, f"delta {v.delta_minor}: {v.warnings}"
    assert v.printed_total_minor == total


def test_merged_rows_are_separated_by_centre_clustering():
    """'ARANCE 0,65' must not be swallowed by the row beneath it."""
    ex, _ = run("esselunga_photo_payments")
    arance = [i for i in ex.items if i.description.strip().startswith("ARANCE")]
    assert len(arance) == 1, f"got {[i.description for i in ex.items]}"
    assert arance[0].line_total_minor == 65
    # And the row it was merged with survives separately.
    assert sum(1 for i in ex.items if i.line_total_minor == 1) == 2


def test_discount_survives_a_misread_vat_letter():
    """Tesseract read the trailing 'S' of '7,20-S' as '$'."""
    ex, _ = run("esselunga_photo_modifier")
    assert [a.amount_minor for a in ex.adjustments] == [-720]


def test_photograph_prices_are_exact_even_where_descriptions_are_not():
    """Prices come out exact even where descriptions are misread."""
    ex, _ = run("esselunga_photo_payments")
    assert sorted(i.line_total_minor for i in ex.items) == [1, 1, 61, 65, 99, 298]


# --- a long, curled receipt -------------------------------------------------
# 33 items and 7 discounts, photographed with the roll curled.


def curled() -> tuple:
    lines = group_lines(
        drop_speckle(load_tsv((FIXTURES / "esselunga_photo_curled.tsv").read_text()))
    )
    return lines, extract(lines)


def test_a_wavy_receipt_keeps_each_price_with_its_own_description():
    """On a curled roll each price stays on its description's line."""
    lines, _ = curled()
    text = [l.text for l in lines]
    assert any(t.startswith("POMOIORO") and "2,38" in t for t in text)
    assert any("PATATE AL FORNO" in t and "2,62" in t for t in text)
    assert any("NATURAMA" in t and "2,61" in t for t in text)
    # No line may be a bare VAT code with a price and no product name.
    assert not [t for t in text if re.fullmatch(r"[a-z*«“]{1,3}\s+\d+,\d\d", t)]


def test_every_discount_on_the_receipt_is_read():
    """Discounts OCR split into '0,' and '48-S' are joined back together."""
    _, ex = curled()
    amounts = sorted(a.amount_minor for a in ex.adjustments)
    assert amounts == [-529, -78, -51, -51, -48, -48, -44]


def test_a_price_with_junk_in_front_is_still_a_price():
    """'(2,33' is still a price."""
    _, ex = curled()
    assert any(i.line_total_minor == 233 for i in ex.items)


def test_a_comma_printed_over_a_fold_is_still_a_comma():
    """'2/76' is still 2,76."""
    _, ex = curled()
    assert any(i.line_total_minor == 276 for i in ex.items)


def test_the_printed_total_is_read_rather_than_inferred():
    """A mangled 'TOTA.E EURO' still matches the total rule."""
    assert role("TOTA.E EURO 127,05 +") == "total"
    assert role("TOTALE EURO 26,44") == "total"


def test_the_whole_receipt_comes_out():
    _, ex = curled()
    assert len(ex.items) == 33
    assert len(ex.adjustments) == 7


# --- the IVA column ---------------------------------------------------------
# The VAT bracket, printed between the description and the price.


def test_the_vat_bracket_is_not_part_of_the_product_name():
    _, ex = curled()
    for item in ex.items:
        stray = re.search(r"[*«»#“x]\s*[a-z]\s*$", item.description)
        assert not stray, item.description


def test_nearly_every_bracket_on_this_receipt_is_read():
    _, ex = curled()
    assert sum(1 for i in ex.items if i.vat_code) >= len(ex.items) - 4


def test_a_bracket_that_reads_as_no_real_code_is_left_empty():
    """'*c' read as 'xe' is no bracket Esselunga prints, so no code, not 'e'."""
    _, ex = curled()
    assert {i.vat_code for i in ex.items} <= {"a", "b", "c", "d", None}
    patate = [i for i in ex.items if i.description == "PATATE AL FORNO"]
    assert [i.vat_code for i in patate] == [None, None]


def test_the_bracket_is_the_letter_not_whatever_the_asterisk_became():
    """OCR mangles the asterisk; only the letter counts."""
    _, ex = curled()
    codes = [i.vat_code for i in ex.items if i.vat_code]
    assert all(len(code) == 1 and code.islower() for code in codes)


def test_the_brackets_group_the_receipt_the_way_the_tax_does():
    """Staples share one bracket and non-food another, so the column was read."""
    _, ex = curled()
    by_name = {i.description: i.vat_code for i in ex.items}
    staples = [by_name[k] for k in by_name if k.startswith(("SFILATINO", "BANANE"))]
    nonfood = [by_name[k] for k in by_name if k.startswith(("DOVE", "POWERADE"))]
    assert len(set(staples)) == 1
    assert len(set(nonfood)) == 1
    assert set(staples) != set(nonfood)


def test_a_short_word_mid_description_is_not_mistaken_for_a_bracket():
    """In 'OLIVA FBERIO LT 0,75 *a 4,99' only '*a' is the bracket."""
    _, ex = curled()
    oliva = next(i for i in ex.items if i.description.startswith("OLIVA"))
    assert oliva.vat_code == "a"
    assert "LT" in oliva.description


# --- a receipt photographed on a wooden table -------------------------------
# 33 items, 8 discounts, 101,29, with desk grain in the crop and a tilted footer.


def table() -> tuple:
    lines = group_lines(
        drop_speckle(load_tsv((FIXTURES / "esselunga_photo_table.tsv").read_text()))
    )
    return lines, extract(lines)


def test_the_whole_table_receipt_is_read():
    _, ex = table()
    assert len(ex.items) == 33
    assert len(ex.adjustments) == 8


def test_it_finds_its_own_total():
    """The total comes from the payment line, the printed one being unreadable."""
    _lines, ex = table()
    validation = validate(ex)
    assert validation.printed_total_minor == 10129
    assert validation.delta_minor == 0


def test_a_payment_line_is_read_through_whatever_precedes_it():
    """OCR junk from the paper's edge before 'PAGAMENTO' doesn't hide the payment."""
    assert role("$ PAGAMENTO CARTA FIDATY ORO 101,29") == "payment"
    assert role("PAGAMENTO CARTA FIDATY ORO 101,29") == "payment"
    # The loyalty line itself is still noise: it carries no payment.
    assert role("N. CARTA FIDATY: 00XX*XX***00") != "total"


def test_a_discount_whose_sign_letter_was_read_as_a_digit():
    """'0,74-S' read as '0,74-8' is still minus 0,74."""
    assert parse_amount("0,74-8", Format()) == -74
    assert parse_amount("0,74-S", Format()) == -74


def test_the_footer_lines_hold_together():
    """The wide, large-type footer lines keep their amounts on the same line."""
    lines, _ = table()
    tail = " | ".join(l.text for l in lines[-8:])
    assert re.search(r"PAGAMENTO[^|]*101,29", tail), tail


# --- the receipt whose column header did not survive --------------------------


def test_items_are_found_when_the_column_header_is_unreadable():
    """Without the 'EURO' header, items must not start after 'TOTALE EURO'."""
    extraction, _ = run("esselunga_photo_no_header")
    assert [i.line_total_minor for i in extraction.items] == [
        469,
        99,
        186,
        359,
        65,
        499,
        499,
        368,
    ]


def test_that_receipt_still_finds_its_total_through_the_payments():
    """The total comes from the card payment line."""
    _, validation = run("esselunga_photo_no_header")
    assert validation.printed_total_minor == 2554
    assert validation.total_source == "payments"
    # Short by a bag whose price only the price-column re-read can recover.
    assert validation.delta_minor == -10


# --- descriptions -----------------------------------------------------------


def _line(index: int, words: list[str]):
    out, x = [], 0
    for text in words:
        out.append(Word(text, x, index * 30, len(text) * 10, 20, 95.0))
        x += len(text) * 10 + 15
    return Line(words=out, index=index)


def test_edge_noise_is_stripped_from_the_front_of_a_description():
    """A low-confidence one-letter word from the paper's edge is dropped."""
    line = Line(
        words=[
            Word("i", 0, 0, 10, 27, 12.5),
            Word("LOACKER", 30, 0, 90, 20, 92.2),
            Word("4,64", 200, 0, 45, 20, 95.3),
        ],
        index=1,
    )
    assert [w.text for w in strip_noise(line.words[:2])] == ["LOACKER"]


def test_a_description_is_never_stripped_away_entirely():
    """Stripping never removes the whole description."""
    words = [Word("i", 0, 0, 10, 27, 12.5), Word("s", 20, 0, 10, 20, 4.8)]
    assert strip_noise(words) == words


def test_a_confident_leading_word_is_kept():
    """'8 LOACKER CREAMKAKAO' really does start with an 8."""
    words = [Word("8", 0, 0, 10, 20, 87.0), Word("LOACKER", 30, 0, 90, 20, 92.2)]
    assert strip_noise(words) == words


def test_crease_junk_is_stripped_from_the_end_of_a_description():
    """'BAGNOVIDAL ALM KARITE | “' is really 'BAGNOVIDAL ALM KARITE'."""
    words = [
        Word("KARITE", 0, 0, 60, 20, 59.0),
        Word("|", 70, 0, 5, 40, 17.0),
        Word("“", 80, 0, 10, 20, 63.0),
        Word("vi", 90, 0, 10, 10, 32.0),
    ]
    assert [w.text for w in strip_noise(words)] == ["KARITE"]


# --- the same photograph, with its rows merged over the crease --------------
# The photo behind esselunga_photo_curled, read by Tesseract 5.3.4, which merges
# price rows over the crease. MERGED_ROWS_READINGS is what the column re-read saw.

MERGED_ROWS_READINGS = {
    7: [169, 169, 169],
    9: [-51, -51, -51],
    11: [213, 213, 213],
    13: [178, 178, 178],
    14: [169, 169, 169],
    15: [51, -51, -51],
    16: [89, 89, 89],
    17: [499, 499, 499],
    18: [74, 74, 74],
    19: [239, 7239, 7239],
    20: [-48, -48, -48],
    21: [299, 299, 299],
    22: [239, 239, 239],
    24: [529, 529, 529],
    25: [529, 529, 529],
    28: [518, 518, 518],
    32: [596, 596, 596],
    33: [233, 233, 233],
    34: [1996, 1996, 1996],
    35: [619, 619, 619],
    36: [1178, 1178, 1178],
    37: [399, 399, 399],
    38: [474, 474, 474],
    39: [269, 269, 269],
    40: [656, 555, 555],
    41: [488, 488, 488],
    42: [543, 643, 543],
    43: [238, 238, 238],
    44: [365, 365, 365],
    45: [82, 82, 82],
    46: [188, 188, 188],
    47: [276, 276],
    48: [262, 262, 262],
    49: [580, 580, 580],
    50: [208, 208, 208],
    51: [261, 261, 261],
}

CREASED_ITEMS = [
    169,
    213,
    178,
    169,
    89,
    499,
    74,
    239,
    299,
    239,
    529,
    529,
    518,
    596,
    233,
    1996,
    619,
    1178,
    399,
    474,
    269,
    555,
    488,
    543,
    238,
    365,
    82,
    188,
    276,
    262,
    580,
    208,
    261,
]
CREASED_DISCOUNTS = [-529, -78, -51, -51, -48, -48, -44]


def merged_rows() -> tuple:
    lines = group_lines(
        drop_speckle(
            load_tsv((FIXTURES / "esselunga_photo_merged_rows.tsv").read_text())
        )
    )
    return lines, extract(lines)


def test_an_amount_in_the_description_is_not_taken_for_the_price():
    """'OLIVA FBERIO LT 0,75' is not priced at 0,75."""
    lines, ex = merged_rows()
    assert not [i for i in ex.items if i.description.startswith("OLIVA")]
    assert [i for i in ex.skipped_lines if lines[i].text.startswith("OLIVA")]


def test_a_number_split_at_its_comma_is_joined_across_a_wider_gap():
    """'0,' and '48-S' are joined even 15px apart."""
    _, ex = merged_rows()
    assert -48 in [a.amount_minor for a in ex.adjustments]


def test_merged_rows_are_recovered_from_the_price_column(monkeypatch):
    lines, ex = merged_rows()
    first = validate(ex)
    assert not first.balanced, "fixture no longer exercises the recovery"

    readings = {int(k): v for k, v in MERGED_ROWS_READINGS.items()}
    monkeypatch.setattr(recheck, "second_opinion", lambda *a, **k: readings)
    result = recheck.repair(ex, first, object(), lines)
    assert result is not None
    recheck.apply(ex, result, lines)

    v = validate(ex)
    assert v.balanced, f"delta {v.delta_minor}"
    assert [i.line_total_minor for i in ex.items] == CREASED_ITEMS
    assert sorted(a.amount_minor for a in ex.adjustments) == CREASED_DISCOUNTS
    # Only the specks read off the crease are left without a price.
    assert [lines[i].text for i in ex.skipped_lines] == ["i sai"]


def test_recovered_lines_are_named_without_the_price_that_failed(monkeypatch):
    lines, ex = merged_rows()
    readings = {int(k): v for k, v in MERGED_ROWS_READINGS.items()}
    monkeypatch.setattr(recheck, "second_opinion", lambda *a, **k: readings)
    result = recheck.repair(ex, validate(ex), object(), lines)
    recheck.apply(ex, result, lines)

    recovered = [i for i in ex.items if "line_recovered" in i.flags]
    # The other three recovered lines are discounts.
    assert len(recovered) == 7
    assert "YOGA NETT.ALBICOCCAIL" in [i.description for i in recovered]
    assert "OLIVA FBERIO LT 0,75" in [i.description for i in recovered]
    assert all(i.vat_code for i in recovered)
    assert "SCONTO FIDATY 30%" in [a.label for a in ex.adjustments]


def _priced(line_index: int, total: int) -> LineItem:
    return LineItem(
        description="THING",
        quantity=Decimal(1),
        quantity_source="implicit",
        unit_price_minor=total,
        line_total_minor=total,
        vat_code=None,
        confidence=0.9,
        line_index=line_index,
        bbox=(0, 0, 10, 10),
    )


def test_a_modifier_reaches_past_a_discount_to_the_item_it_fits():
    """A discount line between a modifier and its item is not a wall."""
    items = [_priced(0, 199), _priced(3, 518)]
    warnings: list[str] = []
    _attach([(1, [(Decimal(2), Decimal(259))])], items, warnings)

    assert items[1].quantity == Decimal(2)
    assert items[1].quantity_source == "modifier"
    assert items[0].quantity_source == "implicit"
    assert not warnings


def test_a_modifier_that_fits_no_neighbour_is_reported_not_dropped():
    items = [_priced(0, 500)]
    warnings: list[str] = []
    _attach([(1, [(Decimal(3), Decimal(100))])], items, warnings)

    assert items[0].quantity_source == "implicit"
    assert warnings == ["modifier_unattached:line1"]
