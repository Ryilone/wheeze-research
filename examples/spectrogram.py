"""Generate an educational illustration using synthetic samples and no patient data."""

from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from wheeze.data import RATE
from wheeze.spectrogram import magnitude

COLORS = ("#092339", "#10384f", "#104c60", "#146274", "#178080",
          "#35a193", "#78be93", "#bedb8f", "#fae894", "#fffae0")


def example():
    """The same filtered noise with and without a gently falling tone."""
    t = np.arange(3 * RATE) / RATE
    filtered = butter(3, [90, 900], btype="bandpass", fs=RATE, output="sos")
    noise = sosfilt(filtered, np.random.default_rng(2026).normal(size=t.size))
    envelope = 0.15 + np.sin(np.pi * t / 3) ** 2
    background = noise * envelope
    taper = np.sin(np.pi * np.clip((t - 0.9) / 1.2, 0, 1)) ** 2
    tone = np.sin(2 * np.pi * (570 * t - 55 * t**2)) * taper
    return background, background + 0.85 * tone


def panel(amplitude, left):
    db = 20 * np.log10(amplitude + 1e-6)
    bins = np.clip((db + 45) / 45 * len(COLORS), 0, len(COLORS) - 1).astype(int)
    paths = [[] for _ in COLORS]
    for row, values in enumerate(bins.T[::-1]):
        edges = np.r_[0, np.flatnonzero(np.diff(values)) + 1, len(values)]
        for a, b in zip(edges, edges[1:]):
            paths[values[a]].append(f"M{a} {row + 0.5}h{b-a}")
    lines = [f'<g transform="translate({left} 66) scale({440/len(db)} 2)" '
             'shape-rendering="crispEdges">']
    for color, path in zip(COLORS, paths):
        lines.append(f'<path stroke="{color}" d="{"".join(path)}"/>')
    lines.append('</g>')
    for sec in range(4):
        x = left + sec * 440 / 3
        lines.append(f'<text x="{x:g}" y="282" text-anchor="middle">{sec} s</text>')
    for hz in (250, 500, 750, 1000):
        y = 66 + 192 - 2 * (hz / 12.5 - 5 + 0.5)
        lines.append(f'<text x="{left - 10}" y="{y+6:g}" text-anchor="end">{hz}</text>')
    return "\n".join(lines)


def illustration():
    # Use the contrast model's time-frequency grid and one shared display scale.
    base, with_tone = (magnitude(x, hop=80) for x in example())
    peak = max(base.max(), with_tone.max())
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 334"
 role="img" aria-labelledby="title description">
<title id="title">How a sustained tone appears in a spectrogram</title>
<desc id="description">Two synthetic signals show the same filtered noise. The second
adds a descending tone that forms a bright ridge from about one to two seconds.</desc>
<rect width="1120" height="334" fill="white"/>
<g font-family="system-ui, sans-serif" font-size="17" fill="#42566a">
<g font-size="23" font-weight="600" fill="#102d3d">
<text x="87" y="38">Synthetic background</text>
<text x="645" y="38">Same background with a falling tone</text>
</g>
{panel(base / peak, 87)}
{panel(with_tone / peak, 645)}
<text x="560" y="318" text-anchor="middle">Frequency in Hz · Both panels use the same scale · Brighter colors show more energy</text>
</g>
</svg>
"""


if __name__ == "__main__":
    Path("assets/spectrogram.svg").write_text(illustration(), encoding="utf-8")
