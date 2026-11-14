"""The photo path end to end: RapidOCR, the words, the receipt.

Skipped where RapidOCR is not installed.
"""

from __future__ import annotations

import pytest

pytest.importorskip("rapidocr")

from PIL import Image, ImageDraw

from quadra_core import parse_image

# 2,30 + 1,49 - 0,45 = 3,34
RECEIPT = [
    ("* Esselunga S.p.A. *", ""),
    ("VIA ROMA 00 - CITTA", ""),
    ("P.I.: 04916380159", ""),
    ("", "EURO"),
    ("PANE INTEGRALE", "2,30"),
    ("LATTE INTERO 1L", "1,49"),
    ("SCONTO FIDATY 30%", "0,45-S"),
    ("TOTALE EURO", "3,34"),
    ("PAGAMENTO CARTA", "3,34"),
    ("17-09-2026 16:29", ""),
]


@pytest.fixture(scope="module")
def photo(tmp_path_factory):
    image = Image.new("RGB", (900, 60 * len(RECEIPT) + 80), "white")
    draw = ImageDraw.Draw(image)
    for row, (left, right) in enumerate(RECEIPT):
        draw.text((40, 40 + row * 60), left, fill="black", font_size=32)
        draw.text((700, 40 + row * 60), right, fill="black", font_size=32)
    path = tmp_path_factory.mktemp("photo") / "receipt.png"
    image.save(path)
    return path


def test_a_rendered_receipt_parses_and_balances(photo):
    result = parse_image(photo)
    document = result.document
    assert result.status == "ok", document["review"]
    assert [i["line_total_minor"] for i in document["line_items"]] == [230, 149]
    assert [a["amount_minor"] for a in document["adjustments"]] == [-45]
    assert document["totals"]["total_minor"] == 334
    assert document["totals"]["balanced"]
    assert document["merchant"] == {
        "name": "Esselunga S.p.A.",
        "vat_id": "04916380159",
    }
    assert document["date"] == {"value": "2026-09-17", "time": "16:29"}


def test_the_words_and_the_image_they_were_read_from_come_back(photo):
    result = parse_image(photo)
    document = result.document
    assert result.tsv.splitlines()[0].startswith("level")
    assert document["ocr"]["engine"] == "rapidocr"
    # Item boxes are in the photo's own pixels, so they must fit it.
    for item in document["line_items"]:
        left, top, width, height = item["bbox"]
        assert left >= 0 and left + width <= result.image.width
        assert top >= 0 and top + height <= result.image.height


def test_a_typed_in_total_is_taken_over_the_printed_one(photo):
    document = parse_image(photo, total=334).document
    assert document["totals"]["total_source"] == "supplied"
