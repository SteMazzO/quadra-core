"""Photo or OCR words in, receipt document out."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from quadra_core.pipeline import rapid
from quadra_core.pipeline.document import build
from quadra_core.pipeline.extract import extract
from quadra_core.pipeline.lines import drop_speckle, group_lines, load_tsv
from quadra_core.pipeline.mend import mend
from quadra_core.pipeline.validate import validate

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


@dataclass(frozen=True, slots=True)
class Result:
    """A parsed receipt, and the OCR and image it was read from."""

    document: dict[str, Any]
    tsv: str
    image: Any = None

    @property
    def status(self) -> str:
        """'ok', 'review' or 'failed'. With 'review', see document['review']."""
        return self.document["status"]


def parse_tsv(
    tsv: str, *, total: int | None = None, ocr: dict[str, Any] | None = None
) -> Result:
    """Turn OCR words into a receipt. Never raises on a hard-to-read receipt.

    The words come as TSV with the columns Tesseract writes: left, top, width,
    height, conf and text. `total` is the receipt total in minor units, for
    when a person has read it. `ocr` is copied into the document's 'ocr', to
    record what read the words.
    """
    if total is not None and total <= 0:
        raise ValueError(f"total must be positive minor units, got {total}")

    lines = group_lines(drop_speckle(load_tsv(tsv)))
    extraction = extract(lines)
    if total is not None:
        extraction.printed_total_minor = total
        extraction.printed_total_supplied = True
        if "printed_total_not_found" in extraction.warnings:
            extraction.warnings.remove("printed_total_not_found")
    validation = validate(extraction)
    if not validation.balanced and mend(extraction, validation, lines):
        validation = validate(extraction)

    document = build(
        lines=lines, extraction=extraction, validation=validation, ocr_meta=ocr or {}
    )
    return Result(document, tsv)


def _rank(document: dict[str, Any]) -> tuple:
    """Order readings of one photo: balanced, then clean, then closest, then fullest."""
    totals = document["totals"]
    delta = totals["delta_minor"]
    return (
        totals["balanced"],
        document["status"] == "ok",
        -abs(delta) if delta is not None else float("-inf"),
        -len(document["review"]),
        len(document["line_items"]),
    )


def _settled(document: dict[str, Any]) -> bool:
    """Whether the money is all certain, so reading again could not improve it."""
    return document["totals"]["balanced"] and not any(
        reason["field"] in {"total", "price", "discount", "items"}
        for reason in document["review"]
    )


def parse_image(
    path: str | Path, *, total: int | None = None, read: rapid.Reader | None = None
) -> Result:
    """Read a receipt photo. Never raises on a hard-to-read receipt.

    If the first reading does not add up, the photo is read once more at
    another size and the better reading is kept.

    `read` swaps the OCR engine: a function taking an upright RGB image and
    returning its lines of text as (text, score from 0 to 1, four corners
    clockwise from the top left). The default is RapidOCR.
    """
    image = rapid.open_photo(Path(path))
    meta = {"engine": getattr(read, "__name__", "custom") if read else "rapidocr"}
    best: Result | None = None
    for lines in rapid.readings(image, read or rapid.read_lines):
        result = parse_tsv(rapid.to_tsv(lines), total=total, ocr=meta)
        if best is None or _rank(result.document) > _rank(best.document):
            best = result
        if _settled(best.document):
            break
    assert best is not None  # the first reading always yields
    return Result(best.document, best.tsv, image)
