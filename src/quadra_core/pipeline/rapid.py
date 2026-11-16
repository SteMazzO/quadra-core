"""OCR with RapidOCR: PP-OCR models on ONNX Runtime, nothing else to install.

RapidOCR finds the lines of text on a photo and reads each one. Its own word
boxes are not used: it gives up on them for the whole photo when a single line
reads as nothing. Words are cut from each line here instead.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterable, Iterator
from typing import Any

# One line of text: what it says, how sure the reading is (0 to 1), and its four
# corners, clockwise from the top left.
TextLine = tuple[str, float, list[list[float]]]
# An OCR engine: an upright RGB image in, its lines of text out.
Reader = Callable[[Any], list[TextLine]]

TSV_HEADER = "\t".join(
    [
        *("level", "page_num", "block_num", "par_num", "line_num", "word_num"),
        *("left", "top", "width", "height", "conf", "text"),
    ]
)

# A reading less sure than this is dropped: wood grain and logos, mostly.
MIN_SCORE = 0.5

# A photo is read with its longer side shrunk to this many pixels.
LONG_SIDE = 2000
# Lines of text this tall, in pixels as read, come out best: outside the range
# a second reading is sized to bring them to the height aimed at, inside it the
# second reading is this much larger than the first.
TEXT_HEIGHT = (25, 80)
TEXT_HEIGHT_AIM = 45
SECOND_LOOK = 1.4
# How far a photo may be enlarged, and the largest side ever read.
MAX_ZOOM = 3.0
MAX_SIDE = 4000
# A second reading within a fifth of the first's size would say the same again.
SAME_SIZE = 0.2

# The EXIF tag that says how the camera was held, and the turn each value needs.
_ORIENTATION_TAG = 0x0112
_TURNS = {
    2: "FLIP_LEFT_RIGHT",
    3: "ROTATE_180",
    4: "FLIP_TOP_BOTTOM",
    5: "TRANSPOSE",
    6: "ROTATE_270",
    7: "TRANSVERSE",
    8: "ROTATE_90",
}


class OcrError(RuntimeError):
    """The OCR engine is not installed."""


def open_photo(path: Any) -> Any:
    """Open a photo upright, in colour.

    The camera's orientation is applied by hand: ImageOps.exif_transpose
    rewrites the EXIF block, and raises on the malformed tags some phones write.
    """
    from PIL import Image  # noqa: PLC0415 - the parsing core runs without Pillow

    image = Image.open(path)
    turn = _TURNS.get(image.getexif().get(_ORIENTATION_TAG))
    if turn is not None:
        image = image.transpose(Image.Transpose[turn])
    return image.convert("RGB")


@functools.cache
def _engine(det: str, rec: str, threads: int) -> Any:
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
            # The photo is sized here, not by RapidOCR.
            "Global.max_side_len": MAX_SIDE,
            "Det.model_type": ModelType[det.upper()],
            "Rec.model_type": ModelType[rec.upper()],
            "EngineConfig.onnxruntime.intra_op_num_threads": threads,
        }
    )


def read_lines(
    image: Any, *, det: str = "small", rec: str = "small", threads: int = -1
) -> list[TextLine]:
    """Read every line of text on an image, sure or not.

    Lines are not turned the right way up one by one: that step reads '0,99'
    upside down as "66'0". The photo as a whole has to be upright.
    """
    result = _engine(det, rec, threads)(image, use_cls=False, text_score=0.0)
    if result.boxes is None or result.txts is None:
        return []
    return [
        (text, float(score), [[float(x), float(y)] for x, y in box])
        for text, score, box in zip(
            result.txts, result.scores, result.boxes, strict=True
        )
    ]


def _read_at(image: Any, scale: float, read: Reader) -> list[TextLine]:
    """Read the image resized by `scale`; the corners come back in its own pixels."""
    if scale == 1.0:
        return read(image)
    from PIL import Image  # noqa: PLC0415 - the parsing core runs without Pillow

    size = (round(image.width * scale), round(image.height * scale))
    resized = image.resize(size, Image.Resampling.LANCZOS)
    return [
        (text, score, [[x / scale, y / scale] for x, y in corners])
        for text, score, corners in read(resized)
    ]


def readings(image: Any, read: Reader = read_lines) -> Iterator[list[TextLine]]:
    """Read a photo, then once more at another size for whoever asks again."""
    scale = min(1.0, LONG_SIDE / max(image.size))
    lines = _read_at(image, scale, read)
    yield lines

    heights = sorted(
        (quad[3][1] - quad[0][1] + quad[2][1] - quad[1][1]) / 2 * scale
        for _text, score, quad in lines
        if score >= MIN_SCORE
    )
    if not heights:
        return
    seen = heights[len(heights) // 2]
    low, high = TEXT_HEIGHT
    # Text of a good size is read again somewhat larger: the second reading
    # errs elsewhere, and now and then it is the one that adds up.
    zoom = SECOND_LOOK if low <= seen <= high else TEXT_HEIGHT_AIM / seen
    again = min(scale * zoom, MAX_ZOOM, MAX_SIDE / max(image.size))
    if abs(again / scale - 1) > SAME_SIZE:
        yield _read_at(image, again, read)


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
