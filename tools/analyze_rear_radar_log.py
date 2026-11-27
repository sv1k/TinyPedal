#!/usr/bin/env python3
"""
Offline analyzer & A/B re-simulator for Rear-View Monitor Radar session logs.

Usage:
    python3 tools/analyze_rear_radar_log.py path/to/session_dir_or_jsonl_gz
    python3 tools/analyze_rear_radar_log.py path/to/session/ --replay --coriolis-sign -1
    python3 tools/analyze_rear_radar_log.py path/to/session/ --replay --lat-source "Camera Finite-Diff"
"""

from __future__ import annotations

import argparse
import bisect
import math
import os
import sys
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, Tuple

# Ensure repository root is importable when invoked as a script
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tinypedal.process.rear_radar import (
    OVERTAKE_LEFT,
    OVERTAKE_NONE,
    OVERTAKE_RIGHT,
    THREAT_CAUTION,
    THREAT_CRITICAL,
    RearCameraParams,
    RearRadarConfig,
    RearRadarTracker,
    compute_monitor_aspect,
    compute_quad_homography,
    mat3_t_mul_vec,
)
from tinypedal.userfile.rear_radar_log import (
    frame_record_to_samples,
    load_rear_radar_log,
    resolve_log_path,
)


@dataclass
class VelocityBenchmark:
    count_all: int = 0
    count_corner: int = 0
    rmse_raw: float = 0.0
    rmse_cor_pos: float = 0.0
    rmse_cor_neg: float = 0.0
    rmse_fd: float = 0.0
    corner_rmse_raw: float = 0.0
    corner_rmse_cor_pos: float = 0.0
    corner_rmse_cor_neg: float = 0.0
    corner_rmse_fd: float = 0.0


@dataclass
class ArrowEpisode:
    slot_id: int
    vehicle_class: str
    direction: int
    start_idx: int
    end_idx: int
    start_t: float
    duration: float
    start_dist: float
    start_x: float
    start_vc: float
    start_ttc: float
    start_vl_raw: float
    start_vl_cor: float
    start_vl_fd: float
    start_xp: float
    start_wy: float
    reason: str
    future_min_dist: float
    future_passed: bool
    future_same_side: bool
    verdict: str  # "TRUE_POS" | "FALSE_POS" | "WRONG_SIDE"


@dataclass
class ActualPassEvent:
    slot_id: int
    vehicle_class: str
    pass_idx: int
    pass_t: float
    pass_side: int  # -1 left, +1 right
    caution_lead_s: float
    critical_lead_s: float
    arrow_lead_s: float
    arrow_correct_side: bool
    blind_spot_triggered: bool


@dataclass
class AnalysisReport:
    track_name: str
    car_model: str
    frame_count: int
    duration_s: float
    avg_fps: float
    mark_count: int
    velocity_bench: VelocityBenchmark
    arrow_episodes: list[ArrowEpisode]
    actual_passes: list[ActualPassEvent]
    threat_flips: int
    arrow_flips: int
    marks: list[dict[str, Any]]


def _frame_time(rec: Mapping[str, Any]) -> float:
    return float(rec.get("mt") if rec.get("mt") is not None else (rec.get("st") or 0.0))


def _opponent_cg_rel(frame: Mapping[str, Any], slot_id: int, mirror: bool = True) -> Tuple[float, float] | None:
    """Return (x_screen, z_rear) of opponent CG in player's local frame, or None if not in frame."""
    plr = frame["plr"]
    ppos = plr["pos"]
    pori = plr["ori"]
    ori_m = (
        (float(pori[0][0]), float(pori[0][1]), float(pori[0][2])),
        (float(pori[1][0]), float(pori[1][1]), float(pori[1][2])),
        (float(pori[2][0]), float(pori[2][1]), float(pori[2][2])),
    )
    for opp in frame.get("opps", ()):
        if int(opp["id"]) != slot_id:
            continue
        opos = opp["pos"]
        dp = (float(opos[0]) - float(ppos[0]), float(opos[1]) - float(ppos[1]), float(opos[2]) - float(ppos[2]))
        x_left, _y_up, z_rear = mat3_t_mul_vec(ori_m, dp)
        x_screen = -x_left if mirror else x_left
        return x_screen, z_rear
    return None


def replay_frames(
    header: Mapping[str, Any],
    frames: Sequence[dict[str, Any]],
    radar_cfg: RearRadarConfig | None = None,
    camera: RearCameraParams | None = None,
) -> list[dict[str, Any]]:
    """Re-run RearRadarTracker offline on recorded frames and return synthetic frames with updated radar output."""
    wcfg = header.get("wcfg") or {}
    profile = header.get("profile") or {}
    rcfg = radar_cfg if radar_cfg is not None else RearRadarConfig.from_wcfg(wcfg)
    cam = camera if camera is not None else RearCameraParams.from_profile(profile, mirror_horizontal=rcfg.mirror_horizontal)

    sg = header.get("screen_geom") or [0, 0, 1920, 1080]
    quad_norm = profile.get("quad")
    if quad_norm and len(quad_norm) == 4:
        quad_px = [(pt[0] * sg[2], pt[1] * sg[3]) for pt in quad_norm]
        aspect = compute_monitor_aspect(quad_px)
    else:
        aspect = 16.0 / 9.0

    tracker = RearRadarTracker(rcfg)
    replayed: list[dict[str, Any]] = []

    for rec in frames:
        player, opponents, track_len, mono_t = frame_record_to_samples(rec)
        out = tracker.update(
            player=player,
            opponents=opponents,
            camera=cam,
            monitor_aspect=aspect,
            track_length=track_len,
            now_time=mono_t,
        )
        new_rec = dict(rec)
        bs = out.blind_spot
        new_rec["radar"] = {
            "targets": [
                {
                    "rk": t.rank,
                    "id": t.slot_id,
                    "cls": t.vehicle_class,
                    "fast": t.is_faster_class,
                    "d": round(t.distance, 3),
                    "x": round(t.lateral_offset, 3),
                    "vc": round(t.closing_speed, 3),
                    "vl": round(t.lateral_speed, 3),
                    "vl_raw": round(t.raw_lateral_speed, 3),
                    "vl_cor": round(t.corr_lateral_speed, 3),
                    "vl_fd": round(t.fd_lateral_speed, 3),
                    "xp": round(t.predicted_lateral, 3),
                    "ttc": round(t.ttc, 3) if math.isfinite(t.ttc) else None,
                    "u": round(t.u, 4),
                    "v": round(t.v, 4),
                    "dv": round(t.display_v, 4),
                    "th": t.threat_level,
                    "ar": t.overtake_dir,
                    "tr": t.threat_reason,
                    "or": t.overtake_reason,
                }
                for t in out.debug_targets
            ],
            "arrow": out.primary_overtake_dir,
            "blind": [bs.left_level, round(bs.left_distance, 2), bs.right_level, round(bs.right_distance, 2)],
            "wy": round(out.player_yaw_rate, 4),
        }
        replayed.append(new_rec)

    return replayed


def analyze_session(
    header: Mapping[str, Any],
    frames: Sequence[dict[str, Any]],
    marks: Sequence[dict[str, Any]],
    lookahead_s: float = 2.5,
) -> AnalysisReport:
    """Evaluate lateral velocity accuracy, overtake precision/recall, warning lead time & flicker."""
    track_name = str(header.get("track_name") or "<unknown>")
    car_model = str(header.get("car_model") or "<unknown>")
    mirror = bool((header.get("wcfg") or {}).get("enable_mirror_horizontal", True))

    n = len(frames)
    if n == 0:
        return AnalysisReport(
            track_name=track_name,
            car_model=car_model,
            frame_count=0,
            duration_s=0.0,
            avg_fps=0.0,
            mark_count=len([m for m in marks if m.get("burst_idx", 0) == 0]),
            velocity_bench=VelocityBenchmark(),
            arrow_episodes=[],
            actual_passes=[],
            threat_flips=0,
            arrow_flips=0,
            marks=list(marks),
        )

    times = [_frame_time(f) for f in frames]
    duration = max(times[-1] - times[0], 0.0)
    avg_fps = (n - 1) / duration if duration > 0.05 else 0.0

    # Index radar targets per frame by slot_id for O(1) lookups
    targets_by_frame: list[dict[int, dict[str, Any]]] = [
        {int(t["id"]): t for t in (f.get("radar") or {}).get("targets", ())}
        for f in frames
    ]

    # 1. Ground-truth lateral velocity benchmark (compare estimator vs actual future Δx / Δt at +0.5s)
    se_raw = se_cp = se_cn = se_fd = 0.0
    cse_raw = cse_cp = cse_cn = cse_fd = 0.0
    cnt_all = cnt_corner = 0

    for i, f in enumerate(frames):
        t0 = times[i]
        j = bisect.bisect_left(times, t0 + 0.50, lo=i + 1)
        if j >= n:
            continue
        dt = times[j] - t0
        if not (0.35 <= dt <= 0.75):
            continue
        wy = abs(float((f.get("radar") or {}).get("wy") or 0.0))
        is_corner = wy >= 0.05
        tmap_now = targets_by_frame[i]
        tmap_fut = targets_by_frame[j]
        for sid, tn in tmap_now.items():
            tf = tmap_fut.get(sid)
            if tf is None:
                continue
            true_vlat = (float(tf["x"]) - float(tn["x"])) / dt
            if abs(true_vlat) > 15.0:
                continue
            vl_raw = float(tn.get("vl_raw") or 0.0)
            vl_cor = float(tn.get("vl_cor") or 0.0)
            vl_fd = float(tn.get("vl_fd") or 0.0)
            # Invert Coriolis correction term to benchmark opposite sign (-1)
            cor_delta = vl_cor - vl_raw
            vl_cor_neg = vl_raw - cor_delta

            e_raw = (vl_raw - true_vlat) ** 2
            e_cp = (vl_cor - true_vlat) ** 2
            e_cn = (vl_cor_neg - true_vlat) ** 2
            e_fd = (vl_fd - true_vlat) ** 2

            se_raw += e_raw
            se_cp += e_cp
            se_cn += e_cn
            se_fd += e_fd
            cnt_all += 1
            if is_corner:
                cse_raw += e_raw
                cse_cp += e_cp
                cse_cn += e_cn
                cse_fd += e_fd
                cnt_corner += 1

    vbench = VelocityBenchmark(
        count_all=cnt_all,
        count_corner=cnt_corner,
        rmse_raw=math.sqrt(se_raw / cnt_all) if cnt_all else 0.0,
        rmse_cor_pos=math.sqrt(se_cp / cnt_all) if cnt_all else 0.0,
        rmse_cor_neg=math.sqrt(se_cn / cnt_all) if cnt_all else 0.0,
        rmse_fd=math.sqrt(se_fd / cnt_all) if cnt_all else 0.0,
        corner_rmse_raw=math.sqrt(cse_raw / cnt_corner) if cnt_corner else 0.0,
        corner_rmse_cor_pos=math.sqrt(cse_cp / cnt_corner) if cnt_corner else 0.0,
        corner_rmse_cor_neg=math.sqrt(cse_cn / cnt_corner) if cnt_corner else 0.0,
        corner_rmse_fd=math.sqrt(cse_fd / cnt_corner) if cnt_corner else 0.0,
    )

    # 2. Extract overtake arrow episodes & count threat/arrow state flips
    threat_flips = 0
    arrow_flips = 0
    prev_th: dict[int, int] = {}
    prev_ar: dict[int, int] = {}
    open_episodes: dict[int, Tuple[int, int, dict[str, Any]]] = {}  # slot -> (start_idx, dir, first_target)
    raw_episodes: list[Tuple[int, int, int, int, dict[str, Any]]] = []  # (slot, dir, start_idx, end_idx, first_t)

    for i, tmap in enumerate(targets_by_frame):
        for sid, t in tmap.items():
            th = int(t["th"])
            ar = int(t["ar"])
            if sid in prev_th and prev_th[sid] != th:
                threat_flips += 1
            if sid in prev_ar and prev_ar[sid] != ar:
                arrow_flips += 1
            prev_th[sid] = th
            prev_ar[sid] = ar

            if ar != OVERTAKE_NONE:
                if sid not in open_episodes:
                    open_episodes[sid] = (i, ar, t)
                elif open_episodes[sid][1] != ar:
                    s_idx, s_dir, s_t = open_episodes[sid]
                    raw_episodes.append((sid, s_dir, s_idx, i - 1, s_t))
                    open_episodes[sid] = (i, ar, t)
            elif sid in open_episodes:
                s_idx, s_dir, s_t = open_episodes.pop(sid)
                raw_episodes.append((sid, s_dir, s_idx, i - 1, s_t))

        for sid in tuple(open_episodes):
            if sid not in tmap:
                s_idx, s_dir, s_t = open_episodes.pop(sid)
                raw_episodes.append((sid, s_dir, s_idx, max(i - 1, s_idx), s_t))

    for sid, (s_idx, s_dir, s_t) in open_episodes.items():
        raw_episodes.append((sid, s_dir, s_idx, n - 1, s_t))

    arrow_episodes: list[ArrowEpisode] = []
    for sid, direction, s_idx, e_idx, s_t in raw_episodes:
        t_start = times[s_idx]
        t_end = times[e_idx]
        horizon_idx = bisect.bisect_right(times, t_start + lookahead_s, lo=s_idx)
        min_z = float(s_t["d"])
        passed = False
        same_side = False
        for k in range(s_idx, min(horizon_idx, n)):
            rel = _opponent_cg_rel(frames[k], sid, mirror=mirror)
            if rel is None:
                continue
            xk, zk = rel
            if zk < min_z:
                min_z = zk
            if zk <= 4.5 and abs(xk) <= 5.5:
                passed = True
                if (direction == OVERTAKE_LEFT and xk < -0.3) or (direction == OVERTAKE_RIGHT and xk > 0.3):
                    same_side = True
            elif zk <= float(s_t["d"]) - 4.0 and (
                (direction == OVERTAKE_LEFT and xk <= -0.9) or (direction == OVERTAKE_RIGHT and xk >= 0.9)
            ):
                # Committed deep dive alongside even if player braked/yielded
                same_side = True

        if passed and same_side:
            verdict = "TRUE_POS"
        elif passed and not same_side:
            verdict = "WRONG_SIDE"
        elif same_side and min_z <= 6.5:
            verdict = "TRUE_POS"
        else:
            verdict = "FALSE_POS"

        ttc_val = float(s_t["ttc"]) if s_t.get("ttc") is not None else float("inf")
        wy_val = float((frames[s_idx].get("radar") or {}).get("wy") or 0.0)
        arrow_episodes.append(
            ArrowEpisode(
                slot_id=sid,
                vehicle_class=str(s_t.get("cls", "")),
                direction=direction,
                start_idx=s_idx,
                end_idx=e_idx,
                start_t=t_start,
                duration=max(t_end - t_start, 0.0),
                start_dist=float(s_t["d"]),
                start_x=float(s_t["x"]),
                start_vc=float(s_t["vc"]),
                start_ttc=ttc_val,
                start_vl_raw=float(s_t.get("vl_raw") or 0.0),
                start_vl_cor=float(s_t.get("vl_cor") or 0.0),
                start_vl_fd=float(s_t.get("vl_fd") or 0.0),
                start_xp=float(s_t.get("xp") or 0.0),
                start_wy=wy_val,
                reason=str(s_t.get("or") or ""),
                future_min_dist=min_z,
                future_passed=passed,
                future_same_side=same_side,
                verdict=verdict,
            )
        )

    # 3. Detect actual ground-truth passes (opponent moves from z_rear > 2.5m to z_rear <= 1.0m within |x|<=5.5m)
    actual_passes: list[ActualPassEvent] = []
    was_behind: dict[int, float] = {}  # slot -> last time seen clearly behind (z > 2.5m)
    last_pass_t: dict[int, float] = {}
    for i, f in enumerate(frames):
        ti = times[i]
        for opp in f.get("opps", ()):
            sid = int(opp["id"])
            if int(opp.get("pit", 0)) != 0:
                continue
            rel = _opponent_cg_rel(f, sid, mirror=mirror)
            if rel is None:
                continue
            x_scr, z_rear = rel
            if z_rear > 2.5 and abs(x_scr) <= 8.0:
                was_behind[sid] = ti
            elif (
                z_rear <= 1.0
                and abs(x_scr) <= 5.5
                and sid in was_behind
                and (ti - was_behind[sid]) <= 3.5
                and (ti - last_pass_t.get(sid, -999.0)) > 5.0
            ):
                last_pass_t[sid] = ti
                pass_side = OVERTAKE_LEFT if x_scr < 0.0 else OVERTAKE_RIGHT
                # Measure warning lead times looking back 4.0s
                back_idx = bisect.bisect_left(times, ti - 4.0, hi=i)
                first_caut = first_crit = first_arr = None
                arr_correct = False
                bs_ok = False
                for k in range(back_idx, min(i + 5, n)):
                    tk = targets_by_frame[k].get(sid)
                    if tk is not None:
                        if first_caut is None and int(tk["th"]) >= THREAT_CAUTION:
                            first_caut = times[k]
                        if first_crit is None and int(tk["th"]) >= THREAT_CRITICAL:
                            first_crit = times[k]
                        if int(tk["ar"]) != OVERTAKE_NONE:
                            if first_arr is None:
                                first_arr = times[k]
                            if int(tk["ar"]) == pass_side:
                                arr_correct = True
                    bs = (frames[k].get("radar") or {}).get("blind") or [0, 0, 0, 0]
                    if (pass_side == OVERTAKE_LEFT and bs[0] > 0) or (pass_side == OVERTAKE_RIGHT and bs[2] > 0):
                        bs_ok = True

                actual_passes.append(
                    ActualPassEvent(
                        slot_id=sid,
                        vehicle_class=str(opp.get("cls", "")),
                        pass_idx=i,
                        pass_t=ti,
                        pass_side=pass_side,
                        caution_lead_s=max(ti - first_caut, 0.0) if first_caut is not None else 0.0,
                        critical_lead_s=max(ti - first_crit, 0.0) if first_crit is not None else 0.0,
                        arrow_lead_s=max(ti - first_arr, 0.0) if first_arr is not None else 0.0,
                        arrow_correct_side=arr_correct,
                        blind_spot_triggered=bs_ok,
                    )
                )

    return AnalysisReport(
        track_name=track_name,
        car_model=car_model,
        frame_count=n,
        duration_s=duration,
        avg_fps=avg_fps,
        mark_count=len([m for m in marks if m.get("burst_idx", 0) == 0]),
        velocity_bench=vbench,
        arrow_episodes=arrow_episodes,
        actual_passes=actual_passes,
        threat_flips=threat_flips,
        arrow_flips=arrow_flips,
        marks=list(marks),
    )


def print_report(report: AnalysisReport, frames: Sequence[dict[str, Any]], label: str = "RECORDED") -> None:
    """Pretty-print complete diagnostic & benchmark report to stdout."""
    sep = "=" * 96
    print(sep)
    print(f"REAR RADAR LOG ANALYSIS [{label}]")
    print(
        f"Track: {report.track_name}  |  Car: {report.car_model}  |  "
        f"Frames: {report.frame_count} ({report.duration_s:.1f}s @ {report.avg_fps:.1f} Hz)  |  "
        f"Marks: {report.mark_count}"
    )
    print(sep)

    vb = report.velocity_bench
    print(f"\n[1] LATERAL VELOCITY GROUND-TRUTH BENCHMARK (0.5s lookahead, n={vb.count_all}, corners={vb.count_corner})")
    if vb.count_all == 0:
        print("  (not enough continuous rear target tracks for velocity benchmark)")
    else:
        print(
            f"  ALL     RMSE (m/s): Raw={vb.rmse_raw:.3f}  |  Coriolis(+1)={vb.rmse_cor_pos:.3f}  |  "
            f"Coriolis(-1)={vb.rmse_cor_neg:.3f}  |  Finite-Diff={vb.rmse_fd:.3f}"
        )
        if vb.count_corner:
            print(
                f"  CORNERS RMSE (m/s): Raw={vb.corner_rmse_raw:.3f}  |  Coriolis(+1)={vb.corner_rmse_cor_pos:.3f}  |  "
                f"Coriolis(-1)={vb.corner_rmse_cor_neg:.3f}  |  Finite-Diff={vb.corner_rmse_fd:.3f}"
            )
            best_c = min(
                (vb.corner_rmse_raw, "Raw"),
                (vb.corner_rmse_cor_pos, "Coriolis(+1)"),
                (vb.corner_rmse_cor_neg, "Coriolis(-1)"),
                (vb.corner_rmse_fd, "Camera Finite-Diff"),
            )
            print(f"  -> Most accurate in corners: {best_c[1]} (RMSE {best_c[0]:.3f} m/s)")

    tp = sum(1 for e in report.arrow_episodes if e.verdict == "TRUE_POS")
    fp = sum(1 for e in report.arrow_episodes if e.verdict == "FALSE_POS")
    ws = sum(1 for e in report.arrow_episodes if e.verdict == "WRONG_SIDE")
    tot = len(report.arrow_episodes)
    prec = (100.0 * tp / tot) if tot else 100.0
    print(
        f"\n[2] OVERTAKE ARROW PRECISION: {tp}/{tot} TRUE_POS ({prec:.1f}%)  |  "
        f"FALSE_POS={fp}  |  WRONG_SIDE={ws}  |  "
        f"Stability: threat_flips={report.threat_flips}, arrow_flips={report.arrow_flips}"
    )
    for ep in report.arrow_episodes:
        side = "LEFT" if ep.direction == OVERTAKE_LEFT else "RGHT"
        ttc_s = f"{ep.start_ttc:.2f}s" if math.isfinite(ep.start_ttc) else "inf"
        print(
            f"  [{ep.verdict:<10}] t={ep.start_t:7.2f}s dur={ep.duration:4.2f}s slot={ep.slot_id:<2} "
            f"{ep.vehicle_class[:4]:<4} {side} d={ep.start_dist:5.1f}m->min {ep.future_min_dist:4.1f}m "
            f"x={ep.start_x:+5.2f} vc={ep.start_vc:+5.1f} ttc={ttc_s} "
            f"vl(r={ep.start_vl_raw:+4.2f} c={ep.start_vl_cor:+4.2f} f={ep.start_vl_fd:+4.2f}) "
            f"xp={ep.start_xp:+5.2f} wy={ep.start_wy:+.3f} ({ep.reason})"
        )

    print(f"\n[3] ACTUAL GROUND-TRUTH PASSES RECALL (detected={len(report.actual_passes)})")
    if not report.actual_passes:
        print("  (no completed passes detected in this recording)")
    else:
        for p in report.actual_passes:
            side = "LEFT" if p.pass_side == OVERTAKE_LEFT else "RGHT"
            print(
                f"  t={p.pass_t:7.2f}s slot={p.slot_id:<2} {p.vehicle_class[:4]:<4} passed {side}  |  "
                f"lead: Yellow={p.caution_lead_s:.2f}s Red={p.critical_lead_s:.2f}s "
                f"Arrow={p.arrow_lead_s:.2f}s(ok={p.arrow_correct_side}) BlindSpot={p.blind_spot_triggered}"
            )

    if report.marks:
        seq_to_frame = {int(f["seq"]): f for f in frames if "seq" in f}
        print(f"\n[4] BOOKMARKED MARK SNAPSHOTS & CROPPED MONITOR PNGS ({len(report.marks)} entries)")
        for m in report.marks:
            seq = int(m.get("seq", -1))
            f = seq_to_frame.get(seq)
            crop = m.get("crop", [0, 0, 0, 0])
            quad_c = m.get("quad_crop") or []
            H = compute_quad_homography([(p[0], p[1]) for p in quad_c]) if len(quad_c) == 4 else None
            print(
                f"  MARK #{int(m.get('mark_id', 0)):03d}.{int(m.get('burst_idx', 0))}  "
                f"seq={seq} st={m.get('st')}s  img={m.get('img') or '<none>'}  crop={crop}"
            )
            if f is not None:
                mot = f.get("motion") or {}
                print(
                    f"    motion: dx={mot.get('dx')}px dy={mot.get('dy')}px roll={mot.get('roll')}deg "
                    f"wy={(f.get('radar') or {}).get('wy')}"
                )
                for t in (f.get("radar") or {}).get("targets", ()):
                    px_str = ""
                    if H is not None:
                        px, py = H.map_point(float(t["u"]), float(t["v"]))
                        px_str = f" crop_px=({px:.1f},{py:.1f})"
                    print(
                        f"    target #{t['rk']} slot={t['id']} {t['cls']} d={t['d']}m x={t['x']} "
                        f"vc={t['vc']} ttc={t['ttc']} uv=({t['u']},{t['v']}){px_str} "
                        f"th={t['th']}({t['tr']}) ar={t['ar']}({t['or']})"
                    )
    print(sep)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze & A/B replay TinyPedal Rear Radar session logs.")
    parser.add_argument("log_path", help="Session directory or telemetry.jsonl.gz path")
    parser.add_argument("--replay", action="store_true", help="Re-simulate recorded telemetry through current tracker")
    parser.add_argument("--coriolis-sign", type=float, default=None, help="Override coriolis_compensation_sign (+1, -1, 0)")
    parser.add_argument("--lat-source", type=str, default=None, help="Override rear_radar_lateral_velocity_source")
    parser.add_argument("--overtake-min-vc", type=float, default=None, help="Override overtake_minimum_closing_speed")
    parser.add_argument("--lookahead", type=float, default=2.5, help="Ground-truth lookahead seconds (default 2.5)")
    args = parser.parse_args(argv)

    resolved = resolve_log_path(args.log_path)
    header, frames, marks = load_rear_radar_log(resolved)

    base_report = analyze_session(header, frames, marks, lookahead_s=args.lookahead)
    print_report(base_report, frames, label="RECORDED")

    if args.replay:
        wcfg = dict(header.get("wcfg") or {})
        if args.coriolis_sign is not None:
            wcfg["coriolis_compensation_sign"] = args.coriolis_sign
        if args.lat_source is not None:
            wcfg["rear_radar_lateral_velocity_source"] = args.lat_source
        if args.overtake_min_vc is not None:
            wcfg["overtake_minimum_closing_speed"] = args.overtake_min_vc

        rcfg = RearRadarConfig.from_wcfg(wcfg)
        replayed = replay_frames(header, frames, radar_cfg=rcfg)
        rep_report = analyze_session(header, replayed, marks, lookahead_s=args.lookahead)
        print_report(rep_report, replayed, label="REPLAYED (A/B)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
