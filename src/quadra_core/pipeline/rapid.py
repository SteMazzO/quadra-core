"""OCR with RapidOCR: PP-OCR models on ONNX Runtime, nothing else to install.

RapidOCR finds the lines of text on a photo and reads each one. Its own word
boxes are not used: it gives up on them for the whole photo when a single line
reads as nothing. Words are cut from each line here instead.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable, Iterator
from typing import Any

from quadra_core.pipeline.ocr import OcrError

# One line of text: what it says, how sure the reading is (0 to 1), and its four
# corners, clockwise from the top left.
TextLine = tuple[str, float, list[list[float]]]

TSV_HEADER = "\t".join(
    [
        *("level", "page_num", "block_num", "par_num", "line_num", "word_num"),
        *("left", "top", "width", "height", "conf", "text"),
    ]
)

# A reading less sure than this is dropped: wood grain and logos, mostly.
MIN_SCORE = 0.5


@functools.cache
def _engine(det: str, rec: str, side: int, threads: int) -> Any:
    try:
        from rapidocr import ModelType, RapidOCR  # noqa: PLC0415 - optional
    except ImportError as exc:
        raise OcrError(
            "rapidocr is not installed. Install it with: "
            "pip install 'quadra-core[rapidocr]'"
        ) from exc
    return RapidOCR(
        params={
            "Global.log_level": "error",
            "Global.max_side_len": side,
            "Det.model_type": ModelType[det.upper()],
            "Rec.model_type": ModelType[rec.upper()],
            "EngineConfig.onnxruntime.intra_op_num_threads": threads,
        }
    )


def read_lines(
    image: Any,
    *,
    det: str = "small",
    rec: str = "small",
    side: int = 2000,
    threads: int = -1,
) -> list[TextLine]:
    """Read every line of text on an image, sure or not.

    Lines are not turned the right way up one by one: that step reads '0,99'
    upside down as "66'0". The photo as a whole has to be upright.
    """
    result = _engine(det, rec, side, threads)(image, use_cls=False, text_score=0.0)
    if result.boxes is None or result.txts is None:
        return []
    return [
        (text, float(score), [[float(x), float(y)] for x, y in box])
        for text, score, box in zip(
            result.txts, result.scores, result.boxes, strict=True
        )
    ]


def _words(line: TextLine) -> Iterator[tuple[str, float, float, float, float]]:
    """Cut a line into words, sharing its length out by characters.

    Each word keeps its place along the line's own slope, so a tilted line
    still shows which way the page runs.
    """
    text, _score, ((x0, y0), (x1, y1), (x2, y2), (x3, y3)) = line
    left, right = (x0 + x3) / 2, (x1 + x2) / 2
    start = 0
    for part in text.split():
        start = text.index(part, start)
        begin, end = start / len(text), (start + len(part)) / len(text)
        middle = (begin + end) / 2
        top = y0 + (y1 - y0) * middle
        bottom = y3 + (y2 - y3) * middle
        yield (
            part,
            left + (right - left) * begin,
            top,
            (right - left) * (end - begin),
            bottom - top,
        )
        start += len(part)


def to_tsv(lines: Iterable[TextLine], *, min_score: float = MIN_SCORE) -> str:
    """Write the lines as Tesseract writes its words, which the parser reads."""
    rows = [
        f"5\t1\t1\t1\t{number}\t0\t{round(left)}\t{round(top)}"
        f"\t{round(width)}\t{round(height)}\t{line[1] * 100:.0f}\t{part}"
        for number, line in enumerate(lines, 1)
        if line[1] >= min_score
        for part, left, top, width, height in _words(line)
    ]
    return "\n".join([TSV_HEADER, *rows]) + "\n"


def run(image: Any) -> str:
    """OCR an image and return its words as TSV."""
    return to_tsv(read_lines(image))
