"""Mend a receipt that is off by exactly one line whose amount was half read.

'SCONTO FIDATY 40%  20-S' on a receipt that is 1,20 over its total: the crease
ate the '1,'. The total says what is missing, the line says where, and the
digits that were read have to be the end of the missing amount.
"""

from __future__ import annotations

import re
from decimal import Decimal

from quadra_core.pipeline.extract import (
    Adjustment,
    Extraction,
    LineItem,
    description_confidence,
    name_words,
)
from quadra_core.pipeline.lexicon import role
from quadra_core.pipeline.lines import Line, text_block
from quadra_core.pipeline.validate import Validation

# A trailing minus marks a discount: '0,26-S'.
_MINUS = re.compile(r"\d\s*-\S?$")
# Fewer digits than this could end any amount.
_MIN_DIGITS = 2


def mend(extraction: Extraction, validation: Validation, lines: list[Line]) -> bool:
    """Give the one half-read line the amount the total is missing; say if done."""
    if validation.printed_total_minor is None or validation.total_disputed:
        return False
    need = -(validation.delta_minor or 0)
    wanted = str(abs(need))
    by_index = {line.index: line for line in lines}
    found = []
    for index in extraction.skipped_lines:
        line = by_index.get(index)
        if line is None or len(line.words) < 2:
            continue
        discount = role(line.text) == "discount" or bool(_MINUS.search(line.text))
        digits = "".join(c for c in line.words[-1].text if c.isdigit())
        # The line has to be of the kind that is missing, and to end as it does.
        if (
            need
            and discount == (need < 0)
            and len(digits) >= _MIN_DIGITS
            and wanted.endswith(digits)
            and wanted != digits
        ):
            found.append(line)
    if len(found) != 1:
        return False

    line = found[0]
    sure = validation.total_confirmed
    words = name_words(line.words[:-1], text_block(lines), extraction.vat_column)
    label = " ".join(w.text for w in words)
    if need < 0:
        extraction.adjustments.append(
            Adjustment(label, need, line.index, unconfirmed=not sure)
        )
        extraction.adjustments.sort(key=lambda a: a.line_index)
    else:
        extraction.items.append(
            LineItem(
                description=label,
                quantity=Decimal(1),
                quantity_source="implicit",
                unit_price_minor=need,
                line_total_minor=need,
                vat_code=None,
                confidence=description_confidence(words) if words else 0.0,
                line_index=line.index,
                bbox=(
                    line.left,
                    line.top,
                    line.right - line.left,
                    line.bottom - line.top,
                ),
                flags=["line_recovered"] + ([] if sure else ["price_unconfirmed"]),
            )
        )
        extraction.items.sort(key=lambda i: i.line_index)
    extraction.skipped_lines.remove(line.index)
    return True
