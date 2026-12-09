"""Receipts from no particular shop: layouts, labels and sums the parser must take."""

from __future__ import annotations

import pytest

from quadra_core import parse_tsv
from quadra_core.pipeline.lexicon import is_heading, role

HEADER = "\t".join(
    [
        *("level", "page_num", "block_num", "par_num", "line_num", "word_num"),
        *("left", "top", "width", "height", "conf", "text"),
    ]
)


def receipt(*rows: str) -> dict:
    """Parse a receipt typed as 'left words | right-aligned amount' rows."""
    out = [HEADER]
    for number, row in enumerate(rows):
        left, _, right = row.partition("|")
        top = 40 * number
        x = 20
        for word in left.split():
            out.append(
                f"5\t1\t1\t1\t1\t1\t{x}\t{top}\t{14 * len(word)}\t24\t95\t{word}"
            )
            x += 14 * len(word) + 14
        right = right.strip()
        if right:
            width = 14 * len(right)
            out.append(
                f"5\t1\t1\t1\t1\t1\t{800 - width}\t{top}\t{width}\t24\t95\t{right}"
            )
    return parse_tsv("\n".join(out) + "\n").document


def items(document: dict) -> list[tuple[str, str, int]]:
    return [
        (i["description"], i["quantity"], i["line_total_minor"])
        for i in document["line_items"]
    ]


def test_tax_added_on_top_is_counted():
    document = receipt(
        "1 MINERAL 600 ML | 7,727",
        "1 BULGOGI RICE | 33,636",
        "Subtotal | 41,364",
        "Tax | 4,136",
        "Total | 45,500",
        "CASH | 50,000",
        "CHANGE | -4,500",
    )
    assert document["status"] == "ok"
    assert document["decimal_places"] == 0
    assert items(document) == [
        ("MINERAL 600 ML", "1", 7727),
        ("BULGOGI RICE", "1", 33636),
    ]
    assert document["totals"]["tax_minor"] == 4136
    assert [c["applied"] for c in document["charges"]] == [True]


def test_tax_already_in_the_prices_is_not_counted_twice():
    document = receipt(
        "*2 Cheese Tart | 58000.00",
        "Subtotal: | 58000.00",
        "Total Tax Included: | 5272.73",
        "Total: | 58000.00",
    )
    assert document["status"] == "ok"
    assert items(document) == [("Cheese Tart", "2", 5800000)]
    assert [c["applied"] for c in document["charges"]] == [False]


def test_service_charge_and_tax_are_both_added():
    document = receipt(
        "BLACK PEPPER MEATBALL | 76,500",
        "2 ORIGINAL BREWED TEA | 46,000",
        "SUBTTL | 122,500",
        "SVC CHG 6% | 7,350",
        "PB1 10% | 12,985",
        "TOTAL | 142,835",
    )
    assert document["status"] == "ok"
    assert [c["kind"] for c in document["charges"]] == ["service", "tax"]


def test_a_discount_printed_under_the_item_and_again_in_the_footer_counts_once():
    document = receipt(
        "4 Choco Devil | 63,636",
        "CP 360 Club Card | -9,545",
        "SubTotal: | 63,636",
        "Discount: | -9,545",
        "PB1: | 5,409",
        "Total: | 59,500",
    )
    assert document["status"] == "ok"
    assert [a["amount_minor"] for a in document["adjustments"]] == [-9545]
    assert [(c["kind"], c["applied"]) for c in document["charges"]] == [
        ("discount", False),
        ("tax", True),
    ]


def test_a_name_on_one_line_and_its_numbers_on_the_next():
    document = receipt(
        "Populaire Chocolate",
        "1 4,500 | 4,500",
        "Paddle Pop Choco Magma",
        "2 3,000 | 6,000",
        "Total | 10,500",
    )
    assert document["status"] == "ok"
    assert items(document) == [
        ("Populaire Chocolate", "1", 4500),
        ("Paddle Pop Choco Magma", "2", 6000),
    ]
    assert [i["unit_price_minor"] for i in document["line_items"]] == [4500, 3000]


def test_a_quantity_times_unit_price_row_is_an_item_not_a_quantity_line():
    document = receipt("Arem Arem", "2 x @ 12.000 | 24.000", "Total | 24.000")
    assert items(document) == [("Arem Arem", "2", 24000)]


def test_a_number_that_opens_a_name_is_not_a_quantity():
    document = receipt("7 UP | 1.50", "BREAD | 2.00", "COLA | 1.25", "TOTAL | 4.75")
    assert items(document)[0] == ("7 UP", "1", 150)


def test_a_footer_label_never_becomes_the_first_item():
    document = receipt("1x 52.000", "Subtotal | 52.000", "Total | 52.000")
    assert document["status"] == "failed"


@pytest.mark.parametrize(
    "text,expected",
    [
        ("TOTALE EURO", "total"),
        ("T0TALE EURO", "total"),
        ("TOTA.E EURO", "total"),
        ("Grand Total", "total"),
        ("Total Bayar", "total"),
        ("Sub Total", "subtotal"),
        ("SubTTL", "subtotal"),
        ("Zwischensumme", "subtotal"),
        ("Total Tax Included:", "tax"),
        ("Pajak Resto", "tax"),
        ("di cui IVA", "tax"),
        ("MwSt 19%", "tax"),
        ("Service charge", "service"),
        ("SCONTO FIDATY 30%", "discount"),
        ("Kembali", "change"),
        ("Cash CHANGE", "change"),
        ("RESTO", "change"),
        ("Uang Bayar", "payment"),
        ("Pagamento Carta di Cre", "payment"),
        ("IMPORTO PAGATO", "paid"),
        ("Totale Pagato", "paid"),
        ("Subtot", "subtotal"),
        ("SUB. TOTAL", "subtotal"),
        ("ITEMS: 13", "count"),
        ("T0TALE 12,00", "total"),
        # One letter from 'importe', but not where a label stands.
        ("GEORGE CHEN IMPORTS 24,99", None),
        ("POWERADE MOUNTAIN", None),
        ("VANILLA CHOCO HEART CAKE", None),
        ("SFILATINO MORBIDO", None),
    ],
)
def test_footer_labels(text, expected):
    assert role(text) == expected


def test_column_headings():
    assert is_heading("IVA EURO")
    assert is_heading("Qty Description Amount")
    assert is_heading("DESCRIZIONE PREZZO(E) IVA")
    # 'IVA%' read as 'IVAX', and a letter doubled.
    assert is_heading("DESCRIZZIONE IVAX PREZZO")
    assert not is_heading("PANE INTEGRALE")
    assert not is_heading("EURO 21,29")


def test_what_is_priced_above_the_column_headings_is_not_an_item():
    """A receipt shown in a shop's app: its total and shop name come first."""
    document = receipt(
        "2026-02-24 | 17.40",
        "Esselunga di Santa Viola",
        "IVA EURO",
        "PATATE | 2,75",
        "SCONTO 30% | 0,83-S",
        "SALMONE PQ RIUNIONE | 15,48",
        "TOTALE EURO | 17,40",
        "PAGAMENTO CARTA DI CREDITO | 17,40",
    )
    assert document["status"] == "ok"
    assert items(document) == [
        ("PATATE", "1", 275),
        ("SALMONE PQ RIUNIONE", "1", 1548),
    ]


def test_no_label_above_the_column_headings_ends_the_items():
    """A street number read as a price, then 'P.IVA', which is no tax line."""
    document = receipt(
        "DESPAR EPPAN",
        "VIA STAZIONE | 8/11",
        "MWST NR. - P.IVA 02732720210",
        "DESCRIZIONE PREZZO(€) IVA",
        "PASTA SEMOLA | 1,59",
        "FITNESS MIX GR 150 | 2,99",
        "TOTALE COMPLESSIVO | 4,58",
    )
    assert document["status"] == "ok"
    assert items(document) == [
        ("PASTA SEMOLA", "1", 159),
        ("FITNESS MIX GR 150", "1", 299),
    ]


def test_headings_printed_below_the_total_head_something_else():
    document = receipt(
        "PANE | 1,20", "TOTALE | 1,20", "IVA EURO", "4,00% | 0,05", "CARTA | 1,20"
    )
    assert document["status"] == "ok"
    assert items(document) == [("PANE", "1", 120)]


def test_a_pack_size_in_a_name_does_not_end_the_items():
    document = receipt(
        "PANE | 1,20",
        "UOVA FRESCHE 6 PEZZI | 2,49",
        "LATTE | 0,99",
        "TOTALE | 4,68",
        "CONTANTI | 4,68",
    )
    assert document["status"] == "ok"
    assert len(document["line_items"]) == 3
    assert role("TOT QTY: 9 106.10") == "count"


def test_headings_printed_below_the_payment_head_something_else():
    """The total's amount was not read: the payment says the items are over."""
    document = receipt(
        "PANE | 1,20",
        "LATTE | 0,99",
        "TOTALE",
        "CONTANTI | 2,19",
        "IVA EURO",
        "4,00% | 0,08",
    )
    assert items(document) == [("PANE", "1", 120), ("LATTE", "1", 99)]
    assert document["totals"]["total_minor"] == 219


def test_the_amount_paid_is_not_a_second_payment():
    """'Subtot' is no item, and 'Importo pagato' repeats the payment above it."""
    document = receipt(
        "DESCRIZIONE IVA PREZZO",
        "ARACHIDI/CIOCCOLATO 10,00 | 1,99",
        "CASTAGNE SGUSC MORBIDE 4,00 | 3,89",
        "Subtot | 5,88",
        "TOTALE | 5,88",
        "di cui IVA | 0,33",
        "Pagamento elettronico | 5,88",
        "RESTO | 0,00",
        "IMPORTO PAGATO | 5,88",
        "DETTAGLIO PAGAMENTI",
        "BANCOMAT | 5,88",
    )
    assert document["status"] == "ok"
    assert document["totals"]["total_minor"] == 588
    assert document["totals"]["subtotal_minor"] == 588
    assert document["totals"]["paid_minor"] == 588
    assert document["totals"]["total_confirmed"]
    assert [(p["label"], p["amount_minor"]) for p in document["payments"]] == [
        ("Pagamento elettronico", 588)
    ]
    assert not document["warnings"]


def test_a_column_of_tax_rates_is_not_a_column_of_unit_prices():
    document = receipt(
        "ARACHIDI/CIOCCOLATO 10,00 | 1,99",
        "CASTAGNE SGUSC MORBIDE 4,00 | 3,89",
        "6 VANILLINA 22,00 | 0,65",
        "TOTALE | 6,53",
    )
    assert document["status"] == "ok"
    assert items(document) == [
        ("ARACHIDI/CIOCCOLATO", "1", 199),
        ("CASTAGNE SGUSC MORBIDE", "1", 389),
        ("6 VANILLINA", "1", 65),
    ]


def test_an_italian_quantity_line_with_its_barcode_gives_the_quantity():
    """The Decò layout: '2 PZ X E. 1,59' behind a barcode, above the item."""
    document = receipt(
        "DESCRIZIONE IVA Prezzo(€)",
        "161780442 2 PZ \u00d7 E. 1,59",
        "ZYMIL YOG. FRAGOLA 10,00% | 3,18",
        "DECO'UOVA A.TERRA 10,00% | 1,99",
        "SUBTOTALE | 5,17",
        "TOTALE COMPLESSIVO | 5,17",
        "di cui IVA | 0,47",
    )
    assert document["status"] == "ok"
    first = document["line_items"][0]
    assert (first["quantity"], first["unit_price_minor"]) == ("2", 159)


@pytest.mark.parametrize(
    ("line", "quantity", "unit", "total"),
    [
        ("2 x 0,120 EUR", "2", 12, "0,24"),
        ("N 2,126 KG X EURO 1,29/KG", "2.126", 129, "2,74"),
        ("Cad 0,30 Pz. 6", "6", 30, "1,80"),
        ("0,594 kg x 3,49 EUR/kg", "0.594", 349, "2,07"),
    ],
)
def test_a_quantity_line_is_read_whichever_way_it_is_written(
    line, quantity, unit, total
):
    document = receipt(line, f"SHOPPER | {total}", "PANE | 1,00", "TOTALE | 9,99")
    first = document["line_items"][0]
    assert (first["quantity"], first["unit_price_minor"]) == (quantity, unit)
    assert "quantity_unverified" not in first["flags"]


def test_tax_printed_after_the_total_and_paid_on_top_is_added():
    document = receipt(
        "KUE PILUS ASIN | 16,800",
        "KACANG MEDAN | 28,690",
        "TOTAL : | 45,490",
        "PPN: | 4,549",
        "DEBIT BCA: | 50,039",
    )
    assert document["status"] == "ok"
    assert document["totals"]["total_minor"] == 50039
    assert document["totals"]["subtotal_minor"] == 45490
    assert document["totals"]["tax_minor"] == 4549


DECO = (
    "DESCRIZIONE IVA Prezzo(€)",
    "DECO'PISELLI MEDI LATTA G",
    "R.410 10,00% | 1,90",
    "158013181",
    "M.BIANCO PANGRI' INTEGR.",
    "G.250 4,00% | 1,99",
    "154271737",
    "CUCCHIARA RICOTTA GR500 4,00% | 3,50",
    "900067969",
    "TOTALE COMPLESSIVO | 7,39",
)


def test_a_name_printed_over_two_lines_is_put_together():
    """The Decò layout: the name, then its end with the tax rate and the price."""
    document = receipt(*DECO)
    assert document["status"] == "ok"
    assert [i["description"] for i in document["line_items"]] == [
        "DECO'PISELLI MEDI LATTA G R.410",
        "M.BIANCO PANGRI' INTEGR. G.250",
        "CUCCHIARA RICOTTA GR500",
    ]
    assert not document["warnings"]


def test_notes_under_the_items_are_not_the_start_of_the_next_name():
    rows = ["KOPI SUSU | 18,000", "+DINGIN", "NASI GORENG | 25,000", "+SPESIAL"]
    document = receipt("ITEM PRICE", *rows, "TOTAL | 43,000")
    assert [i["description"] for i in document["line_items"]] == [
        "KOPI SUSU",
        "NASI GORENG",
    ]


def test_without_column_headings_a_name_above_an_item_is_left_alone():
    document = receipt(*DECO[1:])
    assert document["line_items"][0]["description"] == "R.410"


HALF_READ = (
    "DOVE FLUIDA COCCO | 4,99",
    "SCONTO FIDATY 30% | 1,50-S",
    "BAGNOVIDAL ALM.KARITE | 2,99",
    "SCONTO FIDATY 40% | 20-S",
    "SFILATINO MORBIDO | 1,81",
)


def test_a_half_read_discount_is_completed_from_the_total():
    """The crease ate the '1,' of '1,20-S'; the total and the payment agree."""
    document = receipt(*HALF_READ, "TOTALE EURO | 7,09", "PAGAMENTO CARTA | 7,09")
    assert document["status"] == "ok"
    assert [a["amount_minor"] for a in document["adjustments"]] == [-150, -120]


def test_a_completed_amount_needs_checking_when_the_total_was_read_once():
    document = receipt(*HALF_READ, "TOTALE EURO | 7,09")
    assert document["status"] == "review"
    assert document["adjustments"][1]["needs_review"]
    assert document["totals"]["balanced"]


def test_digits_that_do_not_end_the_missing_amount_complete_nothing():
    document = receipt(*HALF_READ, "TOTALE EURO | 7,99", "PAGAMENTO CARTA | 7,99")
    assert document["status"] == "review"
    assert not document["totals"]["balanced"]


@pytest.mark.parametrize(
    ("rounding", "paid"),
    [
        ("Arrotondamento | -0,02", ("Pagamento contante | 10,00",)),
        ("ROUNDING | 0.02-", ("CASH | 20.00", "CHANGE | 10.00")),
        # The rounded sum itself on the rounding line.
        ("ROUNDING | 10.00", ("CASH | 20.00", "CHANGE | 10.00")),
    ],
)
def test_cash_rounding_printed_under_the_total_gives_what_was_paid(rounding, paid):
    document = receipt("PANE | 4,02", "LATTE | 6,00", "TOTALE | 10,02", rounding, *paid)
    assert document["status"] == "ok"
    assert document["totals"]["total_minor"] == 1000
    assert document["totals"]["subtotal_minor"] == 1002
    assert [(c["kind"], c["amount_minor"]) for c in document["charges"]] == [
        ("rounding", -2)
    ]


def test_the_time_beside_the_date_is_not_a_price():
    document = receipt(
        "01/06/2022 | 12:39",
        "APPLE | 12,99",
        "PANE | 0,99",
        "TOTALE | 13,98",
    )
    assert document["status"] == "ok"
    assert [i["line_total_minor"] for i in document["line_items"]] == [1299, 99]


def test_a_letter_misread_as_a_multiplication_sign_does_not_hide_an_item():
    document = receipt(
        "MAC. BOV/SUINO ATP 500 x | 6,19", "PANE | 1,00", "TOTALE | 7,19"
    )
    assert [i["line_total_minor"] for i in document["line_items"]] == [619, 100]
