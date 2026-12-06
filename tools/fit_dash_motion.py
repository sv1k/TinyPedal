"""
Fit the rear radar cockpit motion model against recorded MARK screenshots.

Each MARK / auto_motion PNG in a rear_radar_logs session shows the real in-game monitor next to
the overlay quad that was drawn at that moment (`quad_crop`). The tool finds the monitor's top,
left and right bezel edges in every PNG, turns them into the true dash shift (edge position
relative to the uncompensated base quad) and fits the model used by CockpitMotionCompensator:

    f   = (screen_h / 2) / tan(fov / 2)
    lag = pitch - EMA_tau(pitch)
    V   = -lag * f * gain                               (px, +down)
    H   = V * sin(roll) * side_trim + V * X * Y / f^2   (px, +right; X, Y = monitor centre
                                                          right / below the screen centre)

Edge search: dark bezel -> bright picture crossing, scanned from outside in, median over many
scan lines. The magenta debug border (dashed: 2 px, 8 px dash, 16 px gap) is excluded: scan lines
without magenta are used when there are enough of them; old solid-border logs fall back to lines
through the border, where an edge hidden under it reads as ~0 (+-1.5 px).

Telemetry is taken at the frame with the mark's monotonic time; marks in the first 2 s of a log
or right after a logging gap are skipped (lag filter not settled). Errors are reported with the
per-session median removed (calibration offset).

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

CODE_FOV, CODE_GAIN, CODE_TAU = 32.3, 0.8, 0.20  # constants in CockpitMotionCompensator
TAUS = (0.1, 0.12, 0.15, 0.18, 0.2, 0.22, 0.25, 0.3, 0.4, 0.6)
OUT_SPAN, IN_SPAN = 36, 40  # px scanned outside / inside the overlay edge (crop margin is 40)
MIN_LINES = 8
Rgb = Callable[[int, int], tuple]


def load_rgb(png_path: str, tmp_dir: str) -> tuple[Rgb, int, int]:
    """Return (rgb(x, y), width, height) for a PNG; (0, 0, 0) outside the image."""
    try:
        from PIL import Image  # type: ignore

        img = Image.open(png_path).convert("RGB")
        w, h = img.size
        px = img.load()
        return (lambda x, y: px[x, y] if 0 <= x < w and 0 <= y < h else (0, 0, 0)), w, h
    except ImportError:
        pass
    bmp = os.path.join(tmp_dir, "mark.bmp")
    subprocess.run(["sips", "-s", "format", "bmp", png_path, "--out", bmp],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    with open(bmp, "rb") as fp:
        data = fp.read()
    (offset,) = struct.unpack_from("<I", data, 10)
    w, h = struct.unpack_from("<ii", data, 18)
    (bpp,) = struct.unpack_from("<H", data, 28)
    step, row = bpp // 8, ((bpp * w + 31) // 32) * 4
    top_down, h = h < 0, abs(h)

    def rgb(x: int, y: int) -> tuple:
        if not (0 <= x < w and 0 <= y < h):
            return (0, 0, 0)
        i = offset + (y if top_down else h - 1 - y) * row + x * step
        return data[i + 2], data[i + 1], data[i]

    return rgb, w, h


def is_magenta(c: tuple) -> bool:
    """#FF00FF debug border, also antialiased over the dark bezel or the picture."""
    r, g, b = c
    return min(r, b) - g > 25 and abs(r - b) < 0.25 * max(r, b) + 8


def scan_line(pixels: list[tuple]) -> float | None:
    """Boundary index (outside -> inside) of the bezel -> picture crossing, or None."""
    vals = [None if is_magenta(c) else sum(c) / 3.0 for c in pixels]
    ref = [v for v in vals[:8] if v is not None]
    if len(ref) < 5 or max(ref) > 30.0:
        return None  # outer pixels are not bezel
    bezel = statistics.median(ref)
    last = -1
    for k, v in enumerate(vals):
        if v is None:
            continue
        if v <= bezel + 10.0:
            last = k
            continue
        gap = k - last - 1  # magenta pixels between bezel and picture
        nxt = [u for u in vals[k:k + 8] if u is not None][:4]
        if gap > 4 or len(nxt) < 3:
            return None
        bright = statistics.median(nxt)
        if bright < bezel + 25.0:
            return None  # dark scenery at the picture edge
        if gap:
            return (last + 1 + k) / 2.0
        return k + 1.0 - max(min((v - bezel) / max(bright - bezel, 1.0), 1.0), 0.0)
    return None


def measure_edge(rgb: Rgb, quad: Sequence[Sequence[float]], edge: str) -> tuple[float | None, int]:
    """Median offset (px) of the real monitor edge from the overlay quad edge, and lines used."""
    tl, tr, br, _bl = quad
    if edge == "top":
        a, b, horiz, sign = tl, tr, False, 1
        fracs = [i / 50 for i in range(4, 47) if not 0.38 <= i / 50 <= 0.62]  # skip REC pill
    else:
        a, b, horiz, sign = (tl, quad[3], True, 1) if edge == "left" else (tr, br, True, -1)
        fracs = [i / 40 for i in range(3, 38)]
    clean, dirty = [], []
    for t in fracs:
        px, py = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
        q = px if horiz else py
        start = int(round(q)) - sign * OUT_SPAN
        steps = [start + sign * k for k in range(OUT_SPAN + IN_SPAN)]
        pixels = [rgb(s, int(py)) if horiz else rgb(int(px), s) for s in steps]
        k = scan_line(pixels)
        if k is None:
            continue
        pos = start + k if sign > 0 else start + 1 - k
        (dirty if any(is_magenta(c) for c in pixels) else clean).append(pos - q)
    offs = clean if len(clean) >= MIN_LINES else clean + dirty
    if len(offs) < MIN_LINES:
        return None, len(offs)
    med = statistics.median(offs)
    mad = statistics.median(abs(v - med) for v in offs)
    keep = [v for v in offs if abs(v - med) <= max(3.0 * 1.4826 * mad, 1.5)]
    return statistics.median(keep), len(keep)


def lag_series(ts: Sequence[float], xs: Sequence[float], tau: float) -> list[float]:
    """x - EMA(x), same recursion as CockpitMotionCompensator."""
    out, ema = [0.0] * len(xs), xs[0]
    for i in range(1, len(xs)):
        dt = ts[i] - ts[i - 1]
        if dt < 0.0 or dt > 1.0:
            ema = xs[i]
        else:
            ema += (1.0 - math.exp(-min(max(dt, 1e-4), 0.2) / tau)) * (xs[i] - ema)
        out[i] = xs[i] - ema
    return out


def measure_session(path: str, tmp_dir: str) -> list[dict]:
    """One row per usable screenshot: edge errors, true shifts and telemetry regressors."""
    header, frames, marks = load_rear_radar_log(path)
    sx, sy, sw, sh = header.get("screen_geom") or [0, 0, 1920, 1080]
    wcfg = header.get("wcfg") or {}
    fov = float(wcfg.get("motion_cockpit_fov", wcfg.get("cockpit_vertical_fov", CODE_FOV)))
    base = [(sx + u * sw, sy + v * sh) for u, v in header["profile"]["quad"]]
    mon_x = sum(p[0] for p in base) / 4 - (sx + sw / 2)
    mon_y = sum(p[1] for p in base) / 4 - (sy + sh / 2)
    ts = [f["mt"] for f in frames]
    angles = [extract_pitch_roll(tuple(tuple(r) for r in f["plr"]["ori"])) for f in frames]
    lags = {tau: lag_series(ts, [a[0] for a in angles], tau) for tau in TAUS}
    session = os.path.basename(os.path.normpath(path))
    rows = []
    for mark in marks:
        png = os.path.join(path, mark["img"])
        i = bisect.bisect_right(ts, mark["mt"]) - 1
        if not os.path.isfile(png) or i < 0 or ts[i] - ts[0] < 2.0:
            continue
        if any(ts[k + 1] - ts[k] > 0.1 for k in range(max(i - 200, 0), i) if ts[i] - ts[k + 1] < 3.0):
            continue
        rgb, _w, _h = load_rgb(png, tmp_dir)
        quad = mark["quad_crop"]
        cx, cy = mark["crop"][0], mark["crop"][1]
        applied = [(quad[k][0] - (base[k][0] - cx), quad[k][1] - (base[k][1] - cy)) for k in range(4)]
        row = {"session": session, "fov": fov, "screen_h": sh, "X": mon_x, "Y": mon_y,
               "roll": angles[i][1], "lag": {tau: lags[tau][i] for tau in TAUS},
               "app_dx": sum(a[0] for a in applied) / 4, "app_dy": (applied[0][1] + applied[1][1]) / 2}
        for edge in ("top", "left", "right"):
            row[edge], row[edge + "_n"] = measure_edge(rgb, quad, edge)
        rows.append(row)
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


def fit(rows: list[dict], ys: Sequence[float], feats: Sequence[Callable[[dict], float]]) -> tuple[list[float], list[float]]:
    """Least squares with one intercept per session (calibration offset)."""
    sessions = sorted({r["session"] for r in rows})
    x = [[f(r) for f in feats] + [1.0 if r["session"] == s else 0.0 for s in sessions] for r in rows]
    coef, resid = least_squares(x, ys)
    return coef[:len(feats)], resid


def rms(values: Sequence[float]) -> float:
    return math.sqrt(sum(v * v for v in values) / max(len(values), 1))


def stats(values: Sequence[float]) -> str:
    return f"rms={rms(values):5.2f} max={max((abs(v) for v in values), default=0.0):5.1f}"


def focal(screen_h: float, fov: float) -> float:
    return (screen_h * 0.5) / math.tan(math.radians(fov * 0.5))


def centre(rows: list[dict], key: str) -> None:
    """Remove the per-session median of row[key] (None stays None) into row[key + '_c']."""
    for s in {r["session"] for r in rows}:
        vals = [r[key] for r in rows if r["session"] == s and r[key] is not None]
        med = statistics.median(vals) if vals else 0.0
        for r in rows:
            if r["session"] == s:
                r[key + "_c"] = None if r[key] is None else r[key] - med


def main(argv: Sequence[str] | None = None) -> int:
    paths = list(sys.argv[1:] if argv is None else argv)
    if not paths:
        print(__doc__)
        return 1
    rows: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp_dir:
        for path in paths:
            rows.extend(measure_session(path, tmp_dir))
    for key in ("top", "left", "right"):
        centre(rows, key)
    vrows = [r for r in rows if r["top"] is not None]
    hrows = [r for r in vrows if r["left"] is not None and r["right"] is not None]
    for r in hrows:
        r["h_err"] = (r["left_c"] + r["right_c"]) / 2
    if len(vrows) < 10:
        print(f"Only {len(vrows)} usable screenshots; need at least 10.")
        return 1
    print(f"screenshots: {len(rows)}  usable edges: top={len(vrows)} left={sum(r['left'] is not None for r in rows)} "
          f"right={sum(r['right'] is not None for r in rows)}  V+H={len(hrows)}")
    print("as-recorded overlay error (real edge - overlay edge, px):")
    for s in sorted({r["session"] for r in rows}) + [None]:
        v = [r["top_c"] for r in vrows if s in (None, r["session"])]
        h = [r["h_err"] for r in hrows if s in (None, r["session"])]
        print(f"  {(s or 'pooled')[:40]:40s} V {stats(v)}  H {stats(h)}")

    # Vertical: true shift = real top edge relative to the base quad; fit px per radian of lag
    v_true = [r["top"] + r["app_dy"] for r in vrows]
    v_fits = {tau: fit(vrows, v_true, [lambda r, t=tau: -r["lag"][t]]) for tau in TAUS}
    print("vertical: V = k * -lag(tau)   [k px/rad]")
    print("  " + "  ".join(f"{tau:.2f}s:k={c[0]:.0f},rms={rms(res):.2f}" for tau, (c, res) in v_fits.items()))
    tau = min(TAUS, key=lambda t: rms(v_fits[t][1]))
    k, v_res = v_fits[tau][0][0], v_fits[tau][1]
    sh = statistics.median(r["screen_h"] for r in rows)
    f_code, f_session = focal(sh, CODE_FOV), focal(sh, statistics.median(r["fov"] for r in rows))
    pitch_trim = k / (f_code * CODE_GAIN)
    print(f"  best tau={tau:.2f}s  k={k:.0f} px/rad  gain at session fov={k / f_session:.3f}  "
          f"vertical trim vs code (fov {CODE_FOV}, gain {CODE_GAIN})={pitch_trim:.3f}  leftover V {stats(v_res)}")

    # Horizontal: H = c_roll * V * sin(roll) + c_persp * V, V from the vertical fit at the best tau
    if len(hrows) < 10:
        print(f"horizontal: only {len(hrows)} screenshots with both side edges; skipped")
        return 0
    h_true = [(r["left"] + r["right"]) / 2 + r["app_dx"] for r in hrows]
    vm = [k * -r["lag"][tau] for r in hrows]
    (c_roll, c_persp), h_res = fit(hrows, h_true, [
        lambda r: k * -r["lag"][tau] * math.sin(r["roll"]), lambda r: k * -r["lag"][tau]])
    xy = statistics.median(r["X"] * r["Y"] for r in hrows)
    f_persp = math.sqrt(xy / c_persp) if c_persp > 0 else float("nan")
    fov_persp = math.degrees(2 * math.atan(sh * 0.5 / f_persp)) if c_persp > 0 else float("nan")
    print("horizontal: H = c_roll * V * sin(roll) + c_persp * V   (monitor centre X*Y=%.0f px^2)" % xy)
    print(f"  c_roll={c_roll:.3f} (sideways trim)  c_persp={c_persp:.4f} (code {xy / f_code ** 2:.4f})  "
          f"implied fov={fov_persp:.1f} deg (f={f_persp:.0f} px)  leftover H {stats(h_res)}  V range {stats(vm)}")
    ok_v, ok_h = abs(pitch_trim - 1.0) <= 0.05, abs(c_roll - 1.0) <= 0.1
    print(f"recommended: fov={fov_persp:.1f} gain={k / f_persp:.2f} tau={tau:.2f}  "
          f"(at code fov {CODE_FOV}: gain={k / f_code:.2f})  pitch trim 1.0 {'holds' if ok_v else 'does NOT hold'} "
          f"({pitch_trim:.2f}), side trim 1.0 {'holds' if ok_h else 'does NOT hold'} ({c_roll:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
