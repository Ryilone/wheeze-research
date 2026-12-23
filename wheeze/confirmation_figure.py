"""Self-contained README figure comparing wheeze calls on a common sample set."""

from html import escape


_INK = "#102d3d"
_MUTED = "#42566a"
_TEAL = "#006c68"
_RUST = "#b54c18"
_LINE = "#d6e1e5"
_ROW = 84
_TOP = 144
_BAR = 238


def _percent(count: int, total: int) -> str:
    """Reserve the endpoints for genuinely empty or complete fractions."""
    if not total:
        return "Undefined"
    if not count or count == total:
        return "0%" if not count else "100%"
    if 1000 * count < total:
        return "<0.1%"
    if 1000 * (total - count) < total:
        return ">99.9%"
    return f"{count / total:.1%}"


def _advance(c: str) -> float:
    """Conservative glyph widths in em for the Arial/Helvetica font stack."""
    if c in "MWwm@%" or not c.isascii():
        return 1.0
    if c in " iIljtfr.,'":
        return 0.4
    return 0.8 if c.isupper() or not c.isalnum() else 0.64


def _text(x, y, value, size=20, *, color=_INK, bold=False, anchor="start", limit=None):
    # Constrain unusually long labels or counts without clipping their contents.
    value = str(value)
    fit = ""
    if limit and sum(_advance(c) for c in value) * size > limit:
        fit = f' textLength="{limit}" lengthAdjust="spacingAndGlyphs"'
    return (
        f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{700 if bold else 400}" '
        f'fill="{color}" text-anchor="{anchor}"{fit}>{escape(value)}</text>'
    )


def _class_totals(rows: dict[str, dict[str, int]]) -> tuple[int, int]:
    if not rows:
        raise ValueError("Expected at least one model")
    totals = set()
    for label, counts in rows.items():
        if not isinstance(label, str) or not label.strip() or not label.isprintable():
            raise ValueError("Expected a printable model name")
        if set(counts) != {"tn", "fp", "fn", "tp"} or any(
            type(n) is not int or n < 0 for n in counts.values()
        ):
            raise ValueError("Expected nonnegative integer tn, fp, fn and tp counts")
        totals.add((counts["tp"] + counts["fn"], counts["tn"] + counts["fp"]))
    if len(totals) != 1:
        raise ValueError("Models must share the same positive and negative totals")
    return totals.pop()


def figure(rows: dict[str, dict[str, int]]) -> str:
    """Return a static SVG in input order. Counts must share both class totals."""
    positive, negative = _class_totals(rows)
    height = _TOP + len(rows) * _ROW + 10
    total = positive + negative
    unit = "breathing cycle" if total == 1 else "breathing cycles"
    summary = f"{total:,} {unit} · {positive:,} with wheeze · {negative:,} without"
    description = [f"Research only. {summary}."]
    body = [
        f'<rect x="1" y="1" width="1022" height="{height - 2}" rx="16" '
        f'fill="#ffffff" stroke="{_LINE}"/>',
        _text(26, 44, "Wheeze detection on ICBHI", 30, bold=True),
        _text(998, 42, "RESEARCH ONLY", 16, bold=True, color=_MUTED, anchor="end"),
        _text(26, 76, summary, 19, color=_MUTED, limit=972),
        '<rect x="2" y="96" width="1020" height="48" fill="#edf4f5"/>',
        _text(26, 127, "Model", 18, bold=True),
        _text(310, 127, "Correct calls", 18, bold=True),
        _text(556, 127, "False calls", 18, anchor="middle", bold=True),
        _text(680, 127, "Missed", 18, anchor="middle", bold=True),
        _text(760, 127, "Recall", 18, bold=True),
    ]
    for index, (label, counts) in enumerate(rows.items()):
        y = _TOP + index * _ROW
        tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
        calls = tp + fp
        precision = _percent(tp, calls)
        recall = _percent(tp, positive)
        correct = f"{tp} of {calls}" if calls else "0 calls"
        detail = f"{precision} precision" if calls else "Precision undefined"
        found = f"{tp} of {positive}" if positive else "No wheezes"
        description.append(
            f"{label}. {calls} {'call' if calls == 1 else 'calls'}. "
            f"True positives {tp}. False positives {fp}. Missed wheezes {fn}. "
            f"Precision {precision.lower()}. Recall {recall.lower()}."
        )
        if index:
            body.append(f'<path d="M26 {y}H998" stroke="{_LINE}"/>')
        body.extend([
            _text(26, y + 49, label, 21, bold=True, limit=258),
            _text(310, y + 36, correct, 21, bold=True, limit=174),
            _text(310, y + 61, detail, 17, color=_MUTED),
            _text(556, y + 49, fp, 22, anchor="middle", color=_RUST, bold=True, limit=104),
            _text(680, y + 49, fn, 22, anchor="middle", bold=True, limit=104),
            _text(760, y + 36, found, 20, limit=146),
            _text(998, y + 36, recall, 20, color=_TEAL if positive else _MUTED,
                  bold=True, anchor="end"),
        ])
        # A bar for recall alone keeps low coverage visible even at 1 of 1 calls.
        if positive:
            bar = f'<rect x="760" y="{y + 51}" height="10"'
            body.append(f'{bar} width="{_BAR}" fill="#dbe5e8"/>')
            if tp:
                width = _BAR * tp / positive
                body.append(f'{bar} width="{width}" fill="{_TEAL}"/>')

    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="1024" height="{height}" '
        f'viewBox="0 0 1024 {height}" role="img" aria-labelledby="title" '
        'aria-describedby="description" xml:lang="en" font-family="Arial, Helvetica, sans-serif">',
        '<title id="title">Wheeze detection on ICBHI</title>',
        f'<desc id="description">{escape(" ".join(description))}</desc>',
        '<g aria-hidden="true">',
        *body,
        "</g>",
        "</svg>",
        "",
    ])
