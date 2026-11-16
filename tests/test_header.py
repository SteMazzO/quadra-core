"""Who issued the receipt and when: the name, the VAT number, the date."""

from __future__ import annotations

import pytest

from quadra_core.pipeline.header import date, merchant
from quadra_core.pipeline.lines import Line, Word


def lines(*texts: str) -> list[Line]:
    return [
        Line([Word(word, 0, 40 * i, 10, 20, 95.0) for word in text.split()], i)
        for i, text in enumerate(texts)
    ]


@pytest.mark.parametrize(
    ("printed", "day", "time"),
    [
        ("28/08/24 12:10 DOC.1477-0109", "2024-08-28", "12:10"),
        ("17-09-2026 16:29", "2026-09-17", "16:29"),
        ("05-12-2024 13.57", "2024-12-05", "13:57"),
        # The year glued to the time.
        ("24-02-202618:24", "2026-02-24", "18:24"),
        ("2026-02-24", "2026-02-24", None),
        ("1.6.22", "2022-06-01", None),
        ("25 MAR 2018 18:32", "2018-03-25", "18:32"),
        # Half days: the afternoon is told by the 'PM'.
        ("12/28/2017 10:17:32 PM", "2017-12-28", "22:17"),
        ("28/12/2017 12:05am", "2017-12-28", "00:05"),
        ("28/12/2017 12:05 P.M.", "2017-12-28", "12:05"),
        ("2017-12-28 22:17PM", "2017-12-28", "22:17"),
        ("28/12/2017 9:40 AMARO", "2017-12-28", "09:40"),
        ("Mar 25, 2018", "2018-03-25", None),
        ("26 Ago 2026", "2026-08-26", None),
        ("03-Dicembre-24", "2024-12-03", None),
    ],
)
def test_dates_as_receipts_print_them(printed, day, time):
    assert date(lines("ESSELUNGA", printed)) == {"value": day, "time": time}


def test_the_date_with_a_time_is_the_tills_own():
    found = date(lines("Offerta valida fino al 31/12/2026", "12/03/2026 09:41"))
    assert found["value"] == "2026-03-12"


def test_without_a_time_the_date_printed_first_is_taken():
    found = date(lines("12/03/2026", "Reso entro il 2026-04-11"))
    assert found["value"] == "2026-03-12"


def test_a_month_past_twelve_shows_the_month_is_printed_first():
    assert date(lines("03/25/2024 14:02"))["value"] == "2024-03-25"


def test_a_street_number_does_not_turn_the_date_round():
    found = date(lines("Via Cumiana, 8/14/16", "01/10/2026 19:17"))
    assert found["value"] == "2026-10-01"


def test_a_dish_is_not_a_month():
    assert date(lines("2 MARGHERITA 12,00", "1 MARE 18"))["value"] is None


def test_no_date_printed():
    assert date(lines("PANE 1,20", "TOTALE 1,20")) == {"value": None, "time": None}


def test_the_name_is_the_first_text_on_the_receipt():
    found = merchant(
        lines(
            "116223092613520160745700",
            "* ESSELUNGA S.p.A. *",
            "VIA FALCONE E BORSELLINO 6 - VIMERCATE",
            "P.I: 04916380159",
            "DOCUMENTO COMMERCIALE",
        ),
        first_item=7,
    )
    assert found == {"name": "ESSELUNGA S.p.A.", "vat_id": "04916380159"}


def test_a_photo_cut_below_the_header_has_no_name():
    found = merchant(lines("DOCUMENTO COMMERCIALE", "Scontrino servito da:"), None)
    assert found["name"] is None
    assert merchant(lines("PANE 1,20", "LATTE 0,99"), first_item=0)["name"] is None


@pytest.mark.parametrize(
    ("printed", "number"),
    [
        ("Partita IVA 00692730211", "00692730211"),
        ("P.IVA 02348690211", "02348690211"),
        ("PI02275030233 RAEE IT08020000001777", "02275030233"),
    ],
)
def test_vat_numbers_as_receipts_print_them(printed, number):
    assert merchant(lines("SHOP", printed), None)["vat_id"] == number


def test_a_vat_number_misread_by_a_digit_is_not_reported():
    assert merchant(lines("SHOP", "P.IVA 02348690212"), None)["vat_id"] is None
