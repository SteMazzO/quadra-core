"""The RapidOCR reader: opening the photo, sizing it, cutting lines into words."""

from __future__ import annotations

import pytest

pytest.importorskip("PIL")

from PIL import Image

from quadra_core import parse_image, parse_tsv
from quadra_core.pipeline.lines import load_tsv
from quadra_core.pipeline.rapid import (
    LONG_SIDE,
    OcrError,
    _engine,
    open_photo,
    readings,
    to_tsv,
)


def box(left, top, right, bottom, drop=0):
    """Corners of a line, its right end `drop` pixels lower than its left."""
    return [[left, top], [right, top + drop], [right, bottom + drop], [left, bottom]]


def test_a_line_is_cut_into_words_by_its_characters():
    words = load_tsv(to_tsv([("LATTE INTERO 1,29", 0.98, box(100, 50, 270, 70))]))
    assert [w.text for w in words] == ["LATTE", "INTERO", "1,29"]
    assert [(w.left, w.width) for w in words] == [(100, 50), (160, 60), (230, 40)]
    assert {(w.top, w.height, w.conf) for w in words} == {(50, 20, 98.0)}


def test_words_follow_a_tilted_line():
    words = load_tsv(to_tsv([("AAAA BBBB", 1.0, box(0, 0, 90, 20, drop=18))]))
    assert words[0].top < words[1].top
    assert {w.height for w in words} == {20}


def test_unsure_lines_are_dropped():
    lines = [("TOTALE 3,50", 0.99, box(0, 0, 110, 20)), ("~~", 0.2, box(0, 40, 20, 60))]
    assert [w.text for w in load_tsv(to_tsv(lines))] == ["TOTALE", "3,50"]
    assert len(load_tsv(to_tsv(lines, min_score=0.0))) == 3


def test_the_words_parse_as_a_receipt():
    rows = ["PANE 1,20", "LATTE 0,99", "TOTALE 2,19"]
    lines = [
        (text, 0.99, box(0, 40 * i, 12 * len(text), 40 * i + 20))
        for i, text in enumerate(rows)
    ]
    document = parse_tsv(to_tsv(lines)).document
    assert document["status"] == "ok"
    assert [i["line_total_minor"] for i in document["line_items"]] == [120, 99]


def test_a_missing_rapidocr_says_how_to_install_it(monkeypatch):
    monkeypatch.setitem(__import__("sys").modules, "rapidocr", None)
    _engine.cache_clear()
    with pytest.raises(OcrError, match="quadra-core\\[rapidocr\\]"):
        _engine("small", "small", -1)
    _engine.cache_clear()


# --- opening the photo ---------------------------------------------------------


def test_a_photo_is_turned_the_way_the_camera_was_held(tmp_path):
    exif = Image.Exif()
    exif[0x0112] = 6  # held upright: the sensor's rows run down the page
    Image.new("RGB", (400, 300), "white").save(tmp_path / "side.jpg", exif=exif)
    assert open_photo(tmp_path / "side.jpg").size == (300, 400)


def test_a_photo_without_orientation_is_left_as_it_is(tmp_path):
    Image.new("L", (400, 300), 255).save(tmp_path / "plain.png")
    image = open_photo(tmp_path / "plain.png")
    assert (image.size, image.mode) == ((400, 300), "RGB")


# --- sizing it -------------------------------------------------------------------


class Reader:
    """An OCR engine that reads one line, as tall as it is told, and keeps count."""

    def __init__(self, *heights: float):
        self.heights = list(heights)
        self.sizes: list[tuple[int, int]] = []

    def __call__(self, image):
        self.sizes.append(image.size)
        height = self.heights[len(self.sizes) - 1]
        return [("PANE 1,20", 0.99, box(10, 10, 200, 10 + height))]


def test_the_second_reading_is_only_made_when_asked_for():
    read = Reader(40, 56)
    again = readings(Image.new("RGB", (1000, 1500)), read)
    next(again)
    assert read.sizes == [(1000, 1500)]
    next(again)
    assert read.sizes == [(1000, 1500), (1400, 2100)]
    assert next(again, None) is None


def test_a_large_photo_is_shrunk_and_its_boxes_come_back_in_its_own_pixels():
    read = Reader(40)
    lines = next(readings(Image.new("RGB", (2000, 4000)), read))
    assert read.sizes == [(LONG_SIDE // 2, LONG_SIDE)]
    assert lines[0][2][2] == [400, 100]  # bottom right, twice what was read


def test_small_text_is_read_again_enlarged():
    """Lines 15 pixels tall are read again three times the size, to be 45."""
    read = Reader(15, 45)
    _first, second = readings(Image.new("RGB", (400, 1200)), read)
    assert read.sizes == [(400, 1200), (1200, 3600)]
    assert second[0][2][2] == [pytest.approx(200 / 3), pytest.approx(55 / 3)]


def test_large_text_is_read_again_shrunk():
    read = Reader(135, 45)
    list(readings(Image.new("RGB", (900, 1200)), read))
    assert read.sizes == [(900, 1200), (300, 400)]


def test_another_engine_can_read_the_photo(tmp_path):
    def my_engine(image):
        rows = ["PANE 1,20", "LATTE 0,99", "TOTALE 2,19"]
        return [
            (text, 0.99, box(0, 40 * i, 12 * len(text), 40 * i + 30))
            for i, text in enumerate(rows)
        ]

    Image.new("RGB", (400, 300), "white").save(tmp_path / "blank.png")
    result = parse_image(tmp_path / "blank.png", read=my_engine)
    assert result.status == "ok"
    assert result.document["ocr"]["engine"] == "my_engine"
    assert result.image.size == (400, 300)


def test_the_mean_confidence_weighs_every_word_alike(tmp_path):
    def read(image):
        rows = [
            ("PANE 1,20", 0.9),
            ("LATTE FRESCO INTERO 0,99", 0.6),
            ("TOTALE 2,19", 0.9),
        ]
        return [
            (text, score, box(0, 40 * i, 12 * len(text), 40 * i + 30))
            for i, (text, score) in enumerate(rows)
        ]

    Image.new("RGB", (400, 300), "white").save(tmp_path / "blank.png")
    document = parse_image(tmp_path / "blank.png", read=read).document
    assert document["ocr"]["mean_word_confidence"] == 75.0  # not 80, the lines' mean
