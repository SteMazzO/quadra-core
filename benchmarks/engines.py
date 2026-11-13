"""OCR engines the benchmark compares, with their output cached on disk.

An engine is named with its options: 'tesseract', 'rapidocr',
'rapidocr:pre=full,det=medium,score=0.3'. Each image is read once per engine
and options; after that only the parsing runs, so the parser can be changed and
scored fast.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from quadra_core import Result, parse_image, parse_tsv
from quadra_core.pipeline import rapid

TSV_HEADER = "\t".join(
    [
        *("level", "page_num", "block_num", "par_num", "line_num", "word_num"),
        *("left", "top", "width", "height", "conf", "text"),
    ]
)

# Threads per OCR process: the benchmark runs several processes side by side.
THREADS = 2


def to_tsv(words) -> str:
    """Write (text, left, top, width, height[, conf]) boxes as Tesseract would."""
    rows = []
    for text, left, top, width, height, *conf in words:
        # A transcribed box can hold several words: share its width by length.
        step = width / max(1, len(text))
        start = 0
        for part in text.split():
            start = text.index(part, start)
            rows.append(
                f"5\t1\t1\t1\t1\t{len(rows) + 1}\t{round(left + start * step)}"
                f"\t{round(top)}\t{round(len(part) * step)}\t{round(height)}"
                f"\t{conf[0] if conf else 100:.0f}\t{part}"
            )
            start += len(part)
    return "\n".join([TSV_HEADER, *rows]) + "\n"


def cached(read, directory: Path):
    """Wrap an image -> text function so that each image is only read once."""

    def wrapper(image, **options) -> str:
        head = repr((image.mode, image.size, sorted(options.items()))).encode()
        key = hashlib.sha1(head + image.tobytes()).hexdigest()
        path = directory / f"{key}.tsv"
        if not path.exists():
            directory.mkdir(parents=True, exist_ok=True)
            path.write_text(read(image, **options), "utf-8")
        return path.read_text("utf-8")

    return wrapper


def rapidocr(image, *, det="small", rec="small", side="2000") -> str:
    """Read an image with RapidOCR: every line it finds, as JSON."""
    lines = rapid.read_lines(image, det=det, rec=rec, side=int(side), threads=THREADS)
    return json.dumps(lines, ensure_ascii=False)


def _photo(path: Path, pre: str):
    """Open a photo upright, or cleaned up the way the library does for Tesseract."""
    from PIL import Image  # noqa: PLC0415

    from quadra_core.pipeline.preprocess import preprocess, upright  # noqa: PLC0415

    if pre == "full":
        return preprocess(path)[0].convert("RGB")
    return upright(Image.open(path)).convert("RGB")


def _tesseract(path: Path, cache: Path) -> Result:
    """Run the library's own photo pipeline, with every Tesseract call cached."""
    from quadra_core.pipeline import ocr  # noqa: PLC0415

    if not hasattr(ocr.run, "uncached"):
        uncached = ocr.run
        version = ocr.engine_version()

        def read(image, **options) -> str:
            return uncached(image, **options).tsv

        memo = cached(read, cache / "ocr" / "tesseract")

        def run(image, *, psm=4, **options):
            tsv = memo(image, psm=psm, **options)
            return ocr.OcrResult(tsv, psm, 1, "ita", version)

        run.uncached = uncached
        ocr.run = run
    return parse_image(path)


def read(sample, engine: str, cache: Path) -> Result:
    """Parse one sample: its ground-truth words, or its photo with the named engine."""
    if engine == "truth":
        return parse_tsv(to_tsv(sample.words))
    # The photo exactly as the dataset has it, as a file like any user's photo.
    path = cache / "photos" / sample.id
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(sample.image)

    name, _, spec = engine.partition(":")
    options = dict(option.split("=") for option in spec.split(",") if option)
    if name == "tesseract":
        return _tesseract(path, cache)
    if name != "rapidocr":
        raise SystemExit(f"unknown engine: {engine}")
    image = _photo(path, options.pop("pre", "raw"))
    min_score = float(options.pop("score", rapid.MIN_SCORE))
    lines = json.loads(cached(rapidocr, cache / "ocr" / name)(image, **options))
    return parse_tsv(rapid.to_tsv(lines, min_score=min_score))
