"""Measure call rates on matched synthetic inputs, without assigning wheeze labels."""

import numpy as np
from scipy.signal import butter, sosfilt

from .data import RATE

SECONDS = 3
TAU = 2 * np.pi
SEED = 21122026
SESSIONS = 6
CYCLES = 5
KINDS = ("clean", "breath", "fan", "voice", "drift")
LEVELS = (-6, 0)
SITES = ("L_mc_S", "R_mc_S", "L_sc_S")


def rms(x):
    return float(np.sqrt(np.mean(np.square(x), dtype=np.float64)))


def _band(rng, n, lo, hi):
    sos = butter(2, (lo, hi), btype="bandpass", fs=RATE, output="sos")
    x = sosfilt(sos, rng.standard_normal(n))
    return x / rms(x)


def _gate(u, ramp):
    """Raised-sine gate that vanishes outside [0, 1]."""
    return np.sin(np.clip(np.minimum(u, 1 - u) / ramp, 0, 1) * np.pi / 2) ** 2


def _phase(f):
    return TAU * np.cumsum(f) / RATE


def _breath_envelope(rng, t):
    rate = rng.uniform(0.3, 0.8)  # 1-2.5 inspiration/expiration swells per cycle
    return 0.2 + 0.8 * np.sin(np.pi * rate * t + rng.uniform(0, TAU)) ** 2


def background(rng, n=SECONDS * RATE, shared=(0.3, 0.6)):
    """Two breath-like coloured-noise sites with a partly shared component."""
    t = np.arange(n) / RATE
    frac = rng.uniform(*shared)
    common = _band(rng, n, 80, 900)
    env = _breath_envelope(rng, t)
    sites = []
    for _ in range(2):
        local = _band(rng, n, rng.uniform(50, 110), rng.uniform(500, 1000))
        x = (np.sqrt(frac) * common + np.sqrt(1 - frac) * local) * env
        x += 0.15 * _band(rng, n, 25, 120) + 0.03 * rng.standard_normal(n)
        sites.append(x / rms(x))
    return sites


def source(rng, kind, n=SECONDS * RATE):
    """One interferer and its active-support mask, before per-site reception."""
    t = np.arange(n) / RATE
    if kind == "breath":
        # Match the level using broadband noise with no added tone.
        env = _breath_envelope(rng, t)
        return _band(rng, n, rng.uniform(60, 110), rng.uniform(600, 1000)) * env, env > 0.3
    span = rng.uniform(0.8, 1.8)
    start = rng.uniform(0.1, SECONDS - span - 0.1)
    u = (t - start) / span
    if kind == "fan":
        # A fixed-speed blade tone with a phase-locked second harmonic.
        f = rng.uniform(180, 480)
        lock = rng.uniform(0, TAU)
        a = TAU * f * t
        src = np.sin(a) + rng.uniform(0.3, 0.7) * np.sin(2 * a + lock)
        env = _gate(u, 0.05)
    elif kind == "voice":
        # Harmonic stack with gliding pitch and moving formants over 2-3 syllables.
        f0 = rng.uniform(100, 230) * (1 + rng.uniform(-0.15, 0.15) * (np.clip(u, 0, 1) - 0.5)
                                      + 0.04 * np.sin(TAU * 1.7 * u))
        a = _phase(f0)
        f1 = rng.uniform(400, 750) + 120 * np.sin(TAU * u)
        f2 = rng.uniform(1000, 1700) + 150 * np.sin(TAU * u + 1.5)
        src = np.zeros(n)
        for k in range(1, int(1800 / f0.max()) + 1):
            g = 0.05 + 1 / (1 + ((k * f0 - f1) / 80) ** 2) + 0.8 / (1 + ((k * f0 - f2) / 120) ** 2)
            src += g / k * np.sin(k * a + 0.3 * k)
        env = _gate(u, 0.1) * (0.05 + 0.95 * np.sin(np.pi * rng.integers(2, 4) * np.clip(u, 0, 1)) ** 2)
    elif kind == "drift":
        # A near-single tone with a slow monotonic drift tests sensitivity.
        f = rng.uniform(220, 600) * (1 + rng.choice([-1, 1]) * rng.uniform(0.05, 0.2)
                                      * (np.clip(u, 0, 1) - 0.5))
        src = np.sin(_phase(f)) + 0.05 * np.sin(2 * _phase(f))
        env = _gate(u, 0.15)
    else:
        raise ValueError(f"Unknown interferer {kind!r}")
    return src * env, env > 0.1


def receive(rng, x):
    """Per-site sensor bandpass and a fractional-sample delay."""
    sos = butter(2, (rng.uniform(40, 120), rng.uniform(1200, 1800)), btype="bandpass",
                 fs=RATE, output="sos")
    y = sosfilt(sos, x)
    n = np.arange(len(y))
    return np.interp(n - rng.uniform(0, 4), n, y, left=0)


def cycle(kind, snr_db, session, index, *, seed=SEED):
    """One matched site pair. SNR is interferer vs background RMS over its support."""
    bed = background(np.random.default_rng([seed, 0, session, index]))
    if kind == "clean":
        return bed
    # Hold the source and channel constant when changing its level.
    rng = np.random.default_rng([seed, 1 + KINDS.index(kind), session, index])
    src, active = source(rng, kind)
    out = []
    for i, x in enumerate(bed):
        rx = receive(rng, src)
        db = snr_db + (0 if i == 0 else rng.uniform(-6, 3))
        out.append(x + rms(x[active]) * 10 ** (db / 20) / max(rms(rx[active]), 1e-12) * rx)
    return out


def cases():
    """An L/R pair and a separate copy of L at each simulated breath."""
    for kind in KINDS:
        for db in ((None,) if kind == "clean" else LEVELS):
            signals, stems, bounds = [], [], []
            for session in range(SESSIONS):
                for i in range(CYCLES):
                    left, right = cycle(kind, db, session, i)
                    for site, wave in zip(SITES, (left, right, left)):
                        signals.append((0.03 * wave).astype(np.float32))
                        stems.append(f"{session + 1}_1_{site}")
                        bounds.append((SECONDS * i, SECONDS * (i + 1)))
            yield kind, db, signals, np.array(stems), np.array(bounds, dtype=float)


def evaluate(classify):
    """Apply the frozen cycle rules. Each condition has its own session context."""
    rows = []
    for kind, db, signals, stems, bounds in cases():
        calls = classify(signals, stems, bounds)
        single = np.char.find(stems, "_sc_") >= 0
        row = {"condition": kind, "level_db": db}
        for name, mask in (("single", single), ("paired", ~single)):
            row[name] = {
                "inputs": int(mask.sum()),
                "calls": {key: int(positive[mask].sum()) for key, positive in calls.items()},
            }
        rows.append(row)
    return {"seed": SEED, "sessions": SESSIONS, "cycles_per_session": CYCLES, "conditions": rows}
