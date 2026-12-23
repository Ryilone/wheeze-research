"""Make an accessible SVG of paired changes and strict coverage from the checked reports."""

import argparse
from html import escape
from math import ceil, isfinite
from pathlib import Path
import sys

from examples.verify_replication import verify_files
from replication import record
from wheeze.confirmation_figure import _text, _TEAL, _RUST, _MUTED, _LINE

METRICS = ("sensitivity", "accuracy")
WIDTH, HEIGHT = 1040, 638
HALF = 124
CENTERS = (332, 649)
LEFT, RIGHT = 28, 1012


def _points(value):
    if not isfinite(value) or not -1 <= value <= 1:
        raise ValueError("Expected a difference between two proportions")
    if value == 0:
        return "0"
    return ("+" if value > 0 else "−") + (f"{abs(100 * value):.1f}" if abs(value) >= .001 else "<0.1")


def _change(part, key):
    row = part["decisions"]["challenger"]["primary"]
    lo, hi = row["bootstrap"]["paired_change_95"][key]
    return lo, row["change_from_reference"][key], hi


def figure(report):
    """Show separate scales and numerical intervals for both paired changes."""
    rows = [("Combined", report["combined"]), *report["years"].items()]
    limits = []
    for metric in METRICS:
        extent = max(abs(x) for _, year in rows for x in _change(year, metric))
        step = 1 if extent <= .05 else 5
        limits.append(max(step, ceil(100 * extent / step) * step))
    overall = report["combined"]["test"]
    summary = (f'{overall["events"]:,} events · {overall["patients_with_events"]} children · '
               f'{overall["positive_events"]:,} annotated wheezes')
    title = "SPRSound 2023–2025"
    desc = [title + ". " + summary + ". Ordinary rule changes are challenger minus reference "
            "in percentage points, with paired 95% intervals from resampling children within years."]
    body = [
        f'<rect x="1" y="1" width="{WIDTH-2}" height="{HEIGHT-2}" rx="16" fill="white" stroke="{_LINE}"/>',
        _text(LEFT, 44, title, 30, bold=True),
        _text(RIGHT, 42, "RESEARCH ONLY", 16, color=_MUTED, bold=True, anchor="end"),
        _text(LEFT, 74, summary, 19, color=_MUTED),
        '<rect x="2" y="94" width="1036" height="57" fill="#edf4f5"/>',
        _text(LEFT, 119, "Release", 18, bold=True),
        _text(LEFT, 141, "Wheezes", 16, color=_MUTED),
        _text(920, 119, "New strict rule", 18, bold=True, anchor="middle"),
        _text(920, 141, "Correct / calls", 16, color=_MUTED, anchor="middle"),
    ]
    for key, center, limit in zip(("Recall", "Accuracy"), CENTERS, limits, strict=True):
        body.append(_text(center, 119, key + " change", 18, bold=True, anchor="middle"))
        for x, label in [(center-HALF, f"−{limit}"), (center, "0"), (center+HALF, f"+{limit}")]:
            body.append(_text(x, 141, label, 15, color=_MUTED, anchor="middle"))
    for i, (name, part) in enumerate(rows):
        y = 151 + i * 92
        if i == 0:
            body.append(f'<rect x="2" y="{y}" width="1036" height="92" fill="#f3f9fa"/>')
        positive = part["test"]["positive_events"]
        body.extend([
            _text(LEFT, y + 40, name, 21, bold=True),
            _text(LEFT, y + 67, f"{positive:,}", 18, color=_MUTED),
            f'<path d="M{LEFT} {y+92}H{RIGHT}" stroke="{_LINE}"/>',
        ])
        desc.append(f"{name}, {positive:,} wheezes.")
        for key, center, limit in zip(METRICS, CENTERS, limits, strict=True):
            lo, point, hi = _change(part, key)
            a, x, b = [center + value * 100 * HALF / limit for value in (lo, point, hi)]
            color = _TEAL if point >= 0 else _RUST
            axis = y + 32
            label = f"{_points(point)}  [{_points(lo)}, {_points(hi)}]"
            desc.append(f'{"Recall" if key == "sensitivity" else "Accuracy"} {label}.')
            body.extend([
                f'<path d="M{center-HALF} {axis}h{2*HALF}" stroke="{_LINE}" stroke-width="2"/>',
                f'<path d="M{center} {axis-23}v46" stroke="#839aa7" stroke-dasharray="4 3"/>',
                f'<path d="M{a:.2f} {axis}H{b:.2f}" stroke="{color}" stroke-width="4"/>',
                f'<path d="M{a:.2f} {axis-7}v14M{b:.2f} {axis-7}v14" stroke="{color}" stroke-width="2"/>',
                f'<circle cx="{x:.2f}" cy="{axis}" r="7" fill="{color}" stroke="white" stroke-width="1.5"/>',
                _text(center, y+74, label, 18, bold=i == 0, anchor="middle", limit=285),
            ])
        c = part["decisions"]["challenger"]["strict"]["confusion"]
        n = c["tp"] + c["fp"]
        calls = f'{c["tp"]:,} / {n:,}' if n else "No calls"
        missed = f'{c["fn"]:,} missed'
        body.extend([_text(920, y+40, calls, 21, bold=True, anchor="middle", limit=185),
                     _text(920, y+67, missed, 17, color=_MUTED, anchor="middle", limit=185)])
        detail = f'{c["tp"]} of {n} calls correct' if n else "No calls, precision undefined"
        desc.append(f'New strict rule. {detail}, {missed}.')
    body.extend([
        _text(LEFT, 553, "Dots show the new ordinary rule minus the 2022 rule in percentage points.", 19, bold=True),
        _text(LEFT, 581, "Lines show paired 95% intervals from resampling children within each year. Scales differ.", 18, color=_MUTED),
        _text(LEFT, 609, "The last column counts calls from a separate strict cutoff. Every missed wheeze still counts.", 18, color=_MUTED),
    ])
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" role="img" '
        'aria-labelledby="title description" font-family="Arial, Helvetica, sans-serif">',
        f'<title id="title">{title}</title>',
        '<desc id="description">' + escape(" ".join(desc)) + '</desc>',
        *body, '</svg>', '',
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, default=record.ROOT / "reports")
    parser.add_argument("--reference-dir", type=Path, default=record.ROOT / "reports")
    args = parser.parse_args()
    try:
        report = verify_files(args.report_dir, args.reference_dir)
        sys.stdout.buffer.write(figure(report).encode())
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ArithmeticError) as exc:
        parser.exit(1, f"Cannot draw the replication figure. {exc}\n")


if __name__ == "__main__":
    main()
