"""Turn OCR words into lines, and find the price column.

The words come as TSV in the columns Tesseract writes, whatever engine read them.
"""

from __future__ import annotations

import csv
import io
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

# Tesseract uses -1 for page/block/para/line rows, which carry no text.
_NO_TEXT_CONF = -1.0

# Below this slope the page counts as straight.
_SLOPE_IGNORED = 0.005


@dataclass(frozen=True, slots=True)
class Word:
    """One recognised word and where it sits."""

    text: str
    left: int
    top: int
    width: int
    height: int
    conf: float

    @property
    def right(self) -> int:
        """Right edge, in pixels."""
        return self.left + self.width

    @property
    def bottom(self) -> int:
        """Bottom edge, in pixels."""
        return self.top + self.height

    @property
    def cx(self) -> float:
        """Horizontal centre."""
        return self.left + self.width / 2

    @property
    def cy(self) -> float:
        """Vertical centre."""
        return self.top + self.height / 2


@dataclass(slots=True)
class Line:
    """Words on one line of the receipt, left to right."""

    words: list[Word]
    index: int = 0

    @property
    def text(self) -> str:
        """Concatenate the words into a single string, with spaces."""
        return " ".join(w.text for w in self.words)

    @property
    def left(self) -> int:
        """Left edge of the line's bounding box, in pixels."""
        return min(w.left for w in self.words)

    @property
    def right(self) -> int:
        """Right edge of the line's bounding box, in pixels."""
        return max(w.right for w in self.words)

    @property
    def top(self) -> int:
        """Top edge of the line's bounding box, in pixels."""
        return min(w.top for w in self.words)

    @property
    def bottom(self) -> int:
        """Bottom edge of the line's bounding box, in pixels."""
        return max(w.bottom for w in self.words)

    @property
    def bbox(self) -> tuple[int, int, int, int]:
        """The line's bounding box: left, top, width, height."""
        return (self.left, self.top, self.right - self.left, self.bottom - self.top)

    @property
    def conf(self) -> float:
        """Mean word confidence, 0 to 100."""
        return sum(w.conf for w in self.words) / len(self.words)


def load_tsv(tsv: str) -> list[Word]:
    """Parse TSV into words, skipping blank and structural rows."""
    words: list[Word] = []
    # QUOTE_NONE, or a stray quote in receipt text swallows the rest of the row.
    reader = csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE)
    for row in reader:
        text = (row.get("text") or "").strip()
        if not text:
            continue
        try:
            conf = float(row["conf"])
            if conf <= _NO_TEXT_CONF:
                continue
            words.append(
                Word(
                    text=text,
                    left=int(row["left"]),
                    top=int(row["top"]),
                    width=int(row["width"]),
                    height=int(row["height"]),
                    conf=conf,
                )
            )
        except (KeyError, ValueError):
            continue
    return words


def median_glyph_height(words: list[Word]) -> float:
    """Median word height. Other tolerances are a fraction of this."""
    if not words:
        return 0.0
    heights = sorted(w.height for w in words)
    return float(heights[len(heights) // 2])


def drop_speckle(words: list[Word], *, min_height_ratio: float = 0.4) -> list[Word]:
    """Drop specks of noise, judged by height since their confidence is unreliable."""
    if not words:
        return []
    threshold = median_glyph_height(words) * min_height_ratio
    kept = [w for w in words if w.height >= threshold]
    # Recompute once: the specks drag the median down.
    if kept and len(kept) < len(words):
        threshold = median_glyph_height(kept) * min_height_ratio
        kept = [w for w in kept if w.height >= threshold]
    return kept


# Low, so short footer rows like 'TOTALE EURO 26,44' still count towards the slope.
_SLOPE_MIN_WORDS = 2
_SLOPE_MIN_SPREAD = 0.10

# How many nearby rows vote on the slope at a given height.
_SLOPE_NEIGHBOURS = 5


def _fit_slope(line: Line) -> float | None:
    """Least-squares dy/dx through one line's word centres, or None if too short."""
    xs = [w.cx for w in line.words]
    ys = [w.cy for w in line.words]
    # Words stacked at one x say nothing of the slope, however many they are.
    if len(xs) < _SLOPE_MIN_WORDS or max(xs) == min(xs):
        return None
    mean_x = sum(xs) / len(xs)
    mean_y = sum(ys) / len(ys)
    variance = sum((x - mean_x) ** 2 for x in xs)
    covariance = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    return covariance / variance


def _slope_samples(
    lines: list[Line], page_width: float, spread: float = _SLOPE_MIN_SPREAD
) -> list[tuple[float, float]]:
    """(y, slope) for every row long enough to say which way it runs, sorted by y."""
    samples = []
    for line in lines:
        xs = [w.cx for w in line.words]
        if not xs or (max(xs) - min(xs)) < page_width * spread:
            continue
        slope = _fit_slope(line)
        if slope is not None:
            samples.append((sum(w.cy for w in line.words) / len(line.words), slope))
    samples.sort()
    return samples


def _median(values: list[float]) -> float:
    values = sorted(values)
    middle = len(values) // 2
    if len(values) % 2:
        return values[middle]
    return (values[middle - 1] + values[middle]) / 2


def local_slope(samples: list[tuple[float, float]], y: float) -> float:
    """Median slope of the rows nearest this height, so a curled page is followed."""
    if not samples:
        return 0.0
    nearest = sorted(samples, key=lambda s: abs(s[0] - y))[:_SLOPE_NEIGHBOURS]
    return _median([slope for _y, slope in nearest])


# Words side by side this close, in glyph heights, are one run of text: near
# enough that no slope can have moved the second off the first's row.
_RUN_GAP = 1.5
_RUN_STEP = 0.3
# A run has to cross this much of the page for its slope to mean anything.
_RUN_MIN_SPREAD = 0.25


def _runs(words: list[Word]) -> list[Line]:
    """Chain each word to the one just left of it. The runs show the page's slope."""
    runs: list[Line] = []
    for word in sorted(words, key=lambda w: w.left):
        best, best_step = None, 0.0
        for run in runs:
            last = run.words[-1]
            reach = min(word.height, last.height)
            step = abs(word.cy - last.cy)
            if (
                -0.5 * reach <= word.left - last.right <= _RUN_GAP * reach
                and step <= _RUN_STEP * reach
                and (best is None or step < best_step)
            ):
                best, best_step = run, step
        if best is None:
            runs.append(Line(words=[word]))
        else:
            best.words.append(word)
    return runs


def _stacked(a: Word, b: Word) -> bool:
    """Whether one word sits over the other, not beside it.

    Half of the wider word has to be covered: OCR now and then stretches a box
    over its neighbour on the same row.
    """
    return min(a.right, b.right) - max(a.left, b.left) > max(a.width, b.width) / 2


def _cluster(
    words: list[Word], limit: float, samples: list[tuple[float, float]]
) -> list[Line]:
    """Group words whose centres agree once the page's slope is taken out.

    Two words of one row never sit one above the other. Where two want the
    same place the nearer has it and the other looks again: a column heading
    must not take the first price's place and push every price down a row.
    """
    # Where each word's row would cross the left edge, following the local slope.
    level = [w.cy - local_slope(samples, w.cy) * w.cx for w in words]
    rows: list[list[int]] = []
    barred: set[tuple[int, int]] = set()

    def miss(word: int, row: int) -> float:
        return abs(level[word] - sum(level[i] for i in rows[row]) / len(rows[row]))

    queue = deque(sorted(range(len(words)), key=lambda i: (level[i], words[i].left)))
    while queue:
        word = queue.popleft()
        near = [
            row
            for row in range(len(rows))
            if (word, row) not in barred and miss(word, row) <= limit
        ]
        for row in sorted(near, key=lambda row: miss(word, row)):
            rivals = [i for i in rows[row] if _stacked(words[i], words[word])]
            if all(miss(i, row) > miss(word, row) for i in rivals):
                for rival in rivals:
                    rows[row].remove(rival)
                    barred.add((rival, row))
                    queue.append(rival)
                rows[row].append(word)
                break
        else:
            rows.append([word])

    rows.sort(key=lambda row: sum(level[i] for i in row) / len(row))
    return [
        Line(sorted((words[i] for i in row), key=lambda w: w.left), index)
        for index, row in enumerate(rows)
    ]


def group_lines(words: list[Word], *, tolerance: float = 0.6) -> list[Line]:
    """Group words into lines by vertical centre, following the page's slope."""
    if not words:
        return []

    limit = median_glyph_height(words) * tolerance
    page_width = max(w.right for w in words) - min(w.left for w in words)
    # Long runs give a first idea of the slope without guessing at the rows;
    # the rows found with it, name to price, then show it exactly.
    rough = _slope_samples(_runs(words), page_width, _RUN_MIN_SPREAD)
    first = _cluster(words, limit, rough)
    samples = _slope_samples(first, page_width)
    if not samples or max(abs(s) for _y, s in samples) < _SLOPE_IGNORED:
        return first
    return _cluster(words, limit, samples)


@dataclass(slots=True)
class Block:
    """Horizontal extent of the text, so x positions can be scale independent."""

    left: int
    right: int

    @property
    def width(self) -> int:
        """Width in pixels, at least 1 to avoid divide-by-zero."""
        return max(1, self.right - self.left)

    def fraction(self, x: float) -> float:
        """Pixel x as a fraction of the block width, clamped to 0..1."""
        return min(1.0, max(0.0, (x - self.left) / self.width))


def text_block(lines: list[Line]) -> Block:
    """Horizontal extent of the text on the page."""
    if not lines:
        return Block(0, 1)
    return Block(min(l.left for l in lines), max(l.right for l in lines))


def cluster_1d(values: list[float], *, gap: float) -> list[list[float]]:
    """Split sorted values wherever the step between them exceeds `gap`."""
    if not values:
        return []
    ordered = sorted(values)
    clusters: list[list[float]] = [[ordered[0]]]
    for value in ordered[1:]:
        if value - clusters[-1][-1] > gap:
            clusters.append([])
        clusters[-1].append(value)
    return clusters


def discover_price_column(
    lines: list[Line],
    is_price: Callable[[str], bool],
    *,
    gap: float = 0.08,
) -> tuple[float, float] | None:
    """Find the price column from the right edges of price-like tokens.

    Returns (min, max) as a fraction of block width, or None if not found.
    """
    block = text_block(lines)
    edges: list[float] = []
    for line in lines:
        matches = [w for w in line.words if is_price(w.text)]
        if matches:
            edges.append(block.fraction(matches[-1].right))

    if not edges:
        return None

    clusters = cluster_1d(edges, gap=gap)
    largest = max(clusters, key=len)
    # One stray price-shaped token does not make a column.
    if len(largest) < 2:
        return None
    return (min(largest), max(largest))
