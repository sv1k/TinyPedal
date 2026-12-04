"""
Fit the rear radar cockpit motion model against recorded MARK screenshots.

Each MARK / auto_motion PNG in a rear_radar_logs session shows the real in-game monitor
and is logged together with the overlay quad that was drawn at that moment. This tool
finds the monitor's top bezel edge in every PNG, turns it into the true dash shift, and
fits it to the chassis pitch and roll lag recorded in telemetry.

Usage:
    python tools/fit_dash_motion.py <session_dir> [<session_dir> ...]

PNG decoding needs Pillow, or macOS `sips` (used when Pillow is missing).
"""

from __future__ import annotations

import bisect
import math
import os
import statistics
import struct
import subprocess
import sys
import tempfile
from typing import Callable, Sequence

sys.path.append(".")
sys.path.append("thirdparty")

from tinypedal.process.rear_radar import extract_pitch_roll
from tinypedal.userfile.rear_radar_log import load_rear_radar_log

TAUS = (0.06, 0.08, 0.1, 0.12, 0.15, 0.2, 0.25, 0.35, 0.45, 0.6, 0.8, 1.0, 1.3)
EDGE_COLUMNS = (0.12, 0.2, 0.28, 0.36, 0.62, 0.7, 0.78, 0.86)  # skips the REC pill at centre
Lum = Callable[[int, int], float]


def load_luminance(png_path: str, tmp_dir: str) -> Lum:
    """Return lum(x, y) for a PNG (0..255, 0 outside the image)."""
    try:
        from PIL import Image  # type: ignore

        img = Image.open(png_path).convert("L")
        w, h = img.size
        px = img.load()
        return lambda x, y: float(px[x, y]) if 0 <= x < w and 0 <= y < h else 0.0
    except ImportError:
        pass
    bmp = os.path.join(tmp_dir, f"{abs(hash(png_path))}.bmp")
    subprocess.run(
        ["sips", "-s", "format", "bmp", png_path, "--out", bmp],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    with open(bmp, "rb") as fp:
        data = fp.read()
    os.remove(bmp)
    (offset,) = struct.unpack_from("<I", data, 10)
    w, h = struct.unpack_from("<ii", data, 18)
    (bpp,) = struct.unpack_from("<H", data, 28)
    step = bpp // 8
    row_size = ((bpp * w + 31) // 32) * 4
    top_down, h = h < 0, abs(h)

    def lum(x: int, y: int) -> float:
        if not (0 <= x < w and 0 <= y < h):
            return 0.0
        i = offset + (y if top_down else h - 1 - y) * row_size + x * step
        return (data[i] + data[i + 1] + data[i + 2]) / 3.0

    return lum


def bezel_edge_offset(lum: Lum, x: int, expect_y: float, span: int = 48, level: float = 50.0) -> float | None:
    """Sub-pixel dark bezel -> bright screen crossing in one column, relative to the expected y."""
    y0 = int(expect_y) - span
    col = [lum(x, y0 + k) for k in range(2 * span)]
    for k in range(3, 2 * span):
        if col[k] > level >= col[k - 1] and max(col[k - 3:k - 1]) < 40.0:
            return y0 + k - 1 + (level - col[k - 1]) / max(col[k] - col[k - 1], 1e-6) - expect_y
    return None


def high_pass(ts: Sequence[float], series: Sequence[float], tau: float) -> list[float]:
    """series - EMA(series), same recursion as CockpitMotionCompensator."""
    out = [0.0] * len(series)
    ema = series[0]
    for i in range(1, len(series)):
        dt = ts[i] - ts[i - 1]
        if dt <= 0.0 or dt > 1.0:
            ema = series[i]
        else:
            ema += (1.0 - math.exp(-min(dt, 0.2) / tau)) * (series[i] - ema)
        out[i] = series[i] - ema
    return out


def measure_session(path: str, tmp_dir: str) -> list[dict]:
    """One row per screenshot: true vertical dash shift (px) + pitch/roll lag for every tau."""
    header, frames, marks = load_rear_radar_log(path)
    sg = header.get("screen_geom") or [0, 0, 1920, 1080]
    vfov = float((header.get("wcfg") or {}).get("cockpit_vertical_fov", 50.0))
    focal = (sg[3] * 0.5) / math.tan(math.radians(vfov * 0.5))
    ts = [f["mt"] for f in frames]
    angles = [extract_pitch_roll(tuple(tuple(r) for r in f["plr"]["ori"])) for f in frames]
    hp_pitch = {tau: high_pass(ts, [a[0] for a in angles], tau) for tau in TAUS}
    hp_roll = {tau: high_pass(ts, [a[1] for a in angles], tau) for tau in TAUS}

    rows = []
    for mark in marks:
        png = os.path.join(path, mark["img"])
        if not os.path.isfile(png):
            continue
        lum = load_luminance(png, tmp_dir)
        (tlx, tly), (trx, try_), _br, _bl = mark["quad_crop"]
        offsets = []
        for frac in EDGE_COLUMNS:
            off = bezel_edge_offset(lum, int(round(tlx + frac * (trx - tlx))), tly + frac * (try_ - tly))
            if off is not None:
                offsets.append(off)
        if len(offsets) < 5:
            continue
        i = max(min(bisect.bisect_left(ts, mark["mt"]), len(frames) - 1) - 1, 0)
        motion = frames[i]["motion"]
        # Monitor distance right of the screen centre: roll about the centre moves it vertically
        lever = mark["crop"][0] + (tlx + trx) * 0.5 - (sg[0] + sg[2] * 0.5)
        overlay_error = statistics.median(offsets)
        rows.append({
            "img": mark["img"],
            "overlay_error": overlay_error,
            "shift": overlay_error + motion["dy"] + lever * math.radians(motion["roll"]),
            "pitch": {tau: -hp_pitch[tau][i] * focal for tau in TAUS},
            "roll": {tau: -hp_roll[tau][i] * lever for tau in TAUS},
        })
    return rows


def least_squares(features: Sequence[Sequence[float]], ys: Sequence[float]) -> tuple[list[float], list[float]]:
    """Solve small normal equations; returns (coefficients, residuals)."""
    n = len(features[0])
    m = [[sum(f[i] * f[j] for f in features) for j in range(n)] + [sum(f[i] * y for f, y in zip(features, ys))]
         for i in range(n)]
    for i in range(n):
        p = max(range(i, n), key=lambda k: abs(m[k][i]))
        m[i], m[p] = m[p], m[i]
        for k in range(i + 1, n):
            factor = m[k][i] / m[i][i]
            for j in range(i, n + 1):
                m[k][j] -= factor * m[i][j]
    coef = [0.0] * n
    for i in range(n - 1, -1, -1):
        coef[i] = (m[i][n] - sum(m[i][j] * coef[j] for j in range(i + 1, n))) / m[i][i]
    return coef, [y - sum(c * f for c, f in zip(coef, feat)) for feat, y in zip(features, ys)]


def rms(values: Sequence[float]) -> float:
    return math.sqrt(sum(v * v for v in values) / max(len(values), 1))


def main(argv: Sequence[str] | None = None) -> int:
    paths = list(sys.argv[1:] if argv is None else argv)
    if not paths:
        print(__doc__)
        return 1
    rows: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for path in paths:
            rows.extend(measure_session(path, tmp_dir))
    if len(rows) < 10:
        print(f"Only {len(rows)} usable screenshots; need at least 10.")
        return 1

    err_base = statistics.median(r["overlay_error"] for r in rows)
    errors = [r["overlay_error"] - err_base for r in rows]
    shift_base = statistics.median(r["shift"] for r in rows)
    shifts = [r["shift"] - shift_base for r in rows]
    print(f"screenshots: {len(rows)}")
    print(f"overlay error as recorded: rms={rms(errors):.2f}px  max={max(abs(e) for e in errors):.1f}px")
    print(f"true dash shift:           rms={rms(shifts):.2f}px  max={max(abs(s) for s in shifts):.1f}px")
    print("fit: shift = pitch_gain * pitch_lag(tau) + roll_gain * roll_lag(tau)")
    best = None
    for tau in TAUS:
        coef, resid = least_squares([[r["pitch"][tau], r["roll"][tau], 1.0] for r in rows], shifts)
        print(f"  filter_time={tau:4.2f}s  pitch_gain={coef[0]:5.2f}  roll_gain={coef[1]:5.2f}  "
              f"left-over error rms={rms(resid):.2f}px  max={max(abs(e) for e in resid):.1f}px")
        if best is None or rms(resid) < best[0]:
            best = (rms(resid), tau, coef[0], coef[1])
    print(f"best: motion_filter_time={best[1]}  motion_pitch_gain={best[2]:.2f}  motion_roll_gain={best[3]:.2f}  "
          f"(rms {best[0]:.2f}px)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
