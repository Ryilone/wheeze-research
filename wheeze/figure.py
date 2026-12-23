"""Generate a self-contained SVG from aggregate evaluation results."""

from html import escape

import numpy as np
from sklearn.metrics import precision_recall_curve


def _curve_path(y, scores, x, y_pos):
    # Omit sklearn's artificial (recall=0, precision=1) endpoint. Quantize to
    # tenths of a pixel only after computing the full empirical step curve.
    p, r, _ = precision_recall_curve(y, scores)
    points = zip(x(r[:-1]), y_pos(p[:-1]))
    prev_x, prev_y = next(points)
    path = [f"M{prev_x:.1f},{prev_y:.1f}"]
    for px, py in points:
        if px != prev_x:
            path.append(f"H{px:.1f}")
        if py != prev_y:
            path.append(f"V{py:.1f}")
        prev_x, prev_y = px, py
    return "".join(path)


def figure(report, y, scores, reference, *, transfer=False):
    """Compare two fixed rankings and their primary decisions on the same cycles."""
    if transfer:
        primary, base = report["primary"], report["previous"]
        third, third_label = report["high_precision"], "99% rule"
        current_label, base_label = "Transfer", "ICBHI only"
    else:
        primary, base = report, report["logistic_baseline"]
        third, third_label = report["conservative"], "Conservative"
        current_label, base_label = "New model", "Logistic"
    ink, teal, slate, rust = "#102d3d", "#006c68", "#687a91", "#b54c18"
    parts = ['''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 480"
    role="img" aria-labelledby="title description">
<title id="title">Wheeze detection on held-out patients</title>
<desc id="description">Precision–recall curves for two models. Markers show the new
model's cutoffs chosen on training patients. Paired bars compare the fraction of negative
cycles falsely flagged on each recorder, using the primary cutoff for the new model.</desc>
<style>
text {font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      font-variant-numeric: tabular-nums}
</style>
<rect width="1120" height="480" fill="white"/>
<path d="M564 26V454" stroke="#d6e1e5"/>
''']

    def label(x, y, text, size=17, color="#42566a", anchor="start", weight=400):
        parts.append(f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
                     f'font-size="{size}" fill="{color}" font-weight="{weight}">'
                     f'{escape(text)}</text>')

    def box(x, y, width, height, color):
        parts.append(f'<rect x="{x}" y="{y}" width="{width:.2f}" height="{height}" '
                     f'fill="{color}"/>')

    def x(recall):
        return np.round(87 + 425 * recall, 1)

    def y_pos(precision):
        return np.round(359 - 234 * precision, 1)

    label(32, 43, "Precision and recall", 25, ink, weight=700)
    label(32, 76, f"{current_label}   AP {primary['metrics']['average_precision']:.3f}",
          18, teal, weight=600)
    label(290, 76, f"{base_label}   AP {base['metrics']['average_precision']:.3f}",
          18, slate, weight=600)
    label(87, 108, "Precision", 16, ink, weight=600)
    for value in np.linspace(0, 1, 6):
        yy = y_pos(value)
        label(73, yy + 6, f"{value:.0%}", anchor="end")
        parts.append(f'<path d="M87 {yy}H512" stroke="#dbe5e8"/>')
        label(x(value), 386, f"{value:.0%}", anchor="middle")
    label(300, 415, "Recall", 17, ink, "middle", 600)
    for predictions, color in ((reference, slate), (scores, teal)):
        path = _curve_path(y, predictions, x, y_pos)
        parts.append(f'<path d="{path}" stroke="{color}" fill="none" '
                     'stroke-width="2.6" stroke-linejoin="round"/>')

    def marker(px, py, color, kind):
        if kind == "diamond":
            shape = f'path d="M{px} {py - 9}l9 9-9 9-9-9z"'
        elif kind == "square":
            shape = f'rect x="{px - 7}" y="{py - 7}" width="14" height="14"'
        else:
            shape = f'circle cx="{px}" cy="{py}" r="7"'
        parts.append(f'<{shape} fill="{color}" stroke="white" stroke-width="2"/>')

    for result, color, shape, left, title in (
        (primary, teal, "circle", 75, "Primary"),
        (report["strict"], rust, "diamond", 226, "Strict"),
        (third, "#614094", "square", 349, third_label),
    ):
        if result and result["metrics"]["precision"] is not None:
            stats = result["metrics"]
            marker(x(stats["sensitivity"]), y_pos(stats["precision"]), color, shape)
            marker(left, 448, color, shape)
            label(left + 15, 454, title, 17, color, weight=600)

    label(595, 43, "False positive rate by recorder", 25, ink, weight=700)
    label(595, 76, "False alarms among cycles without a wheeze")
    for left, color, title in [(595, teal, "Primary"), (749, slate, base_label)]:
        box(left, 98, 24, 9, color)
        label(left + 33, 109, title, 16, color, weight=600)
    groups = primary["diagnostics"]["by_device"]
    old_groups = base["diagnostics"]["by_device"]
    rates = []
    for device, group in groups.items():
        counts = group["confusion"]
        total = counts["fp"] + counts["tn"]
        if total:
            old_fp = old_groups[device]["confusion"]["fp"]
            rates.append((old_fp / total, device, total, counts["fp"], old_fp))
    for i, (_, device, total, fp, old_fp) in enumerate(sorted(rates, reverse=True)):
        top = 155 + i * (294 / len(rates))
        label(595, top, device, 19, ink, weight=600)
        label(1083, top, f"{total:,} negative cycles", 16, anchor="end")
        for offset, count, color in [(10, fp, teal), (32, old_fp, slate)]:
            rate = count / total
            box(595, top + offset, 326, 12, "#ebeff1")
            box(595, top + offset, 326 * rate, 12, color)
            label(980, top + offset + 12, f"{count:,}", 16, color, "end")
            label(1083, top + offset + 12, f"{rate:.1%}", 17, color, "end", 600)
    label(595, 454, "Bar scale runs from 0% to 100%", 16)
    parts.append("</svg>")
    return "\n".join(parts) + "\n"
