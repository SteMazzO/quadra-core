"""The RapidOCR reader: cutting its lines into the words the parser reads."""

from __future__ import annotations

import pytest

from quadra_core import parse_tsv
from quadra_core.pipeline.lines import load_tsv
from quadra_core.pipeline.ocr import OcrError
from quadra_core.pipeline.rapid import _engine, to_tsv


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
        _engine("small", "small", 2000, -1)
    _engine.cache_clear()
