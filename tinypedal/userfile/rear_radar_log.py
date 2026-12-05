#  TinyPedal is an open-source overlay application for racing simulation.
#  Copyright (C) 2022-2026 TinyPedal developers, see contributors.md file
#
#  This file is part of TinyPedal.
#
#  This program is free software: you can redistribute it and/or modify
#  it under the terms of the GNU General Public License as published by
#  the Free Software Foundation, either version 3 of the License, or
#  (at your option) any later version.
#
#  This program is distributed in the hope that it will be useful,
#  but WITHOUT ANY WARRANTY; without even the implied warranty of
#  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#  GNU General Public License for more details.
#
#  You should have received a copy of the GNU General Public License
#  along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""
Async telemetry & cropped-screenshot session recorder + offline loader
for rear-view monitor radar (Bosch CAS-M) real-data validation.
"""

from __future__ import annotations

import gzip
import json
import logging
import os
import queue
import re
import threading
from math import isfinite
from time import localtime, strftime
from typing import Any, Mapping, Sequence, Tuple

from ..process.rear_radar import (
    MotionCompensationState,
    RearRadarFrame,
    VehicleSample,
)

logger = logging.getLogger(__name__)

LOG_SCHEMA_VERSION = 1
_REX_INVALID_CHAR = re.compile(r'[\\/:*?"<>|\0]')


def _r(val: float, digits: int = 4) -> float | None:
    """Round finite float for compact JSONL; non-finite becomes None (JSON null)."""
    if not isfinite(val):
        return None
    return round(float(val), digits)


def _r3(vec: Sequence[float], digits: int = 4) -> list[float]:
    return [round(float(vec[0]), digits), round(float(vec[1]), digits), round(float(vec[2]), digits)]


def _rmat3(m: Sequence[Sequence[float]], digits: int = 5) -> list[list[float]]:
    return [
        [round(float(m[0][0]), digits), round(float(m[0][1]), digits), round(float(m[0][2]), digits)],
        [round(float(m[1][0]), digits), round(float(m[1][1]), digits), round(float(m[1][2]), digits)],
        [round(float(m[2][0]), digits), round(float(m[2][1]), digits), round(float(m[2][2]), digits)],
    ]


def _safe_slug(text: str, fallback: str = "unknown") -> str:
    cleaned = _REX_INVALID_CHAR.sub("", text or "").strip().replace(" ", "_")
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned[:48] if cleaned else fallback


def serialize_frame_record(
    seq: int,
    mono_t: float,
    sim_t: float,
    track_length: float,
    player: VehicleSample,
    opponents: Sequence[VehicleSample],
    frame: RearRadarFrame,
    motion: MotionCompensationState,
    inputs: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    max_opp_dist: float = 140.0,
) -> dict[str, Any]:
    """Build a compact JSON-serializable telemetry + radar decision record."""
    px, py, pz = player.pos_xyz
    max_d2 = max_opp_dist * max_opp_dist

    opp_rows: list[dict[str, Any]] = []
    for opp in opponents:
        ox, oy, oz = opp.pos_xyz
        dx, dy, dz = ox - px, oy - py, oz - pz
        if (dx * dx + dy * dy + dz * dz) > max_d2:
            continue
        opp_rows.append({
            "id": opp.slot_id,
            "drv": opp.driver_name,
            "cls": opp.vehicle_class,
            "pit": opp.in_pit,
            "t": _r(opp.elapsed_time, 4),
            "pos": _r3(opp.pos_xyz, 3),
            "ori": _rmat3(opp.ori_matrix, 5),
            "lvel": _r3(opp.local_vel, 3),
            "spd": _r(opp.speed, 3),
            "lapd": _r(opp.lap_distance, 2),
            "elt": _r(opp.estimated_laptime, 2),
            "yel": opp.is_yellow,
            "hlv": opp.has_local_vel,
            "rtg": _r(opp.time_gap_behind, 3),
        })

    target_rows = [
        {
            "rk": t.rank,
            "id": t.slot_id,
            "cls": t.vehicle_class,
            "fast": t.is_faster_class,
            "d": _r(t.distance, 3),
            "x": _r(t.lateral_offset, 3),
            "vc": _r(t.closing_speed, 3),
            "vl": _r(t.lateral_speed, 3),
            "vl_raw": _r(t.raw_lateral_speed, 3),
            "vl_cor": _r(t.corr_lateral_speed, 3),
            "vl_fd": _r(t.fd_lateral_speed, 3),
            "xp": _r(t.predicted_lateral, 3),
            "ttc": _r(t.ttc, 3),
            "rtg": _r(t.time_gap, 3),
            "u": _r(t.u, 4),
            "v": _r(t.v, 4),
            "dv": _r(t.display_v, 4),
            "th": t.threat_level,
            "ar": t.overtake_dir,
            "tr": t.threat_reason,
            "or": t.overtake_reason,
        }
        for t in frame.debug_targets
    ]

    bs = frame.blind_spot
    sa = frame.side_arrows
    return {
        "type": "frame",
        "seq": seq,
        "mt": _r(mono_t, 4),
        "st": _r(sim_t, 4),
        "tlen": _r(track_length, 1),
        "plr": {
            "id": player.slot_id,
            "drv": player.driver_name,
            "cls": player.vehicle_class,
            "pit": player.in_pit,
            "t": _r(player.elapsed_time, 4),
            "pos": _r3(player.pos_xyz, 3),
            "ori": _rmat3(player.ori_matrix, 5),
            "lvel": _r3(player.local_vel, 3),
            "lrot": _r3(player.local_rot, 4),
            "lacc": _r3(player.local_accel, 3),
            "spd": _r(player.speed, 3),
            "lapd": _r(player.lap_distance, 2),
            "elt": _r(player.estimated_laptime, 2),
            "hlv": player.has_local_vel,
            "inp": _r3(inputs, 3),
        },
        "opps": opp_rows,
        "radar": {
            "targets": target_rows,
            "arrow": frame.primary_overtake_dir,
            "side_arrows": [sa.left_mode, sa.right_mode],
            "blind": [bs.left_level, _r(bs.left_distance, 2), bs.right_level, _r(bs.right_distance, 2)],
            "wy": _r(frame.player_yaw_rate, 4),
        },
        "motion": {
            "dx": _r(motion.dx_px, 2),
            "dy": _r(motion.dy_px, 2),
            "roll": _r(motion.roll_deg, 3),
            "zoom": _r(motion.zoom_scale, 4),
            "dp": _r(motion.dpitch_deg, 3),
            "dr": _r(motion.droll_deg, 3),
            "g": [_r(motion.lat_g, 3), _r(motion.lgt_g, 3), _r(motion.vert_g, 3)],
        },
    }


class RearRadarSessionRecorder:
    """Non-blocking background gzip-JSONL + async PNG recorder for live LMU sessions."""

    def __init__(self, base_dir: str) -> None:
        self._base_dir = base_dir
        self._queue: queue.Queue = queue.Queue(maxsize=2048)
        self._thread: threading.Thread | None = None
        self._recording = False
        self._session_dir = ""
        self._log_path = ""
        self._frame_count = 0
        self._mark_count = 0
        self._dropped_count = 0

    @property
    def is_recording(self) -> bool:
        return self._recording

    @property
    def session_dir(self) -> str:
        return self._session_dir

    @property
    def log_path(self) -> str:
        return self._log_path

    @property
    def frame_count(self) -> int:
        return self._frame_count

    @property
    def mark_count(self) -> int:
        return self._mark_count

    @property
    def dropped_count(self) -> int:
        return self._dropped_count

    def start(
        self,
        track_name: str,
        car_model: str,
        api_name: str,
        profile: Mapping[str, Any] | None,
        wcfg: Mapping[str, Any],
        screen_geom: Tuple[int, int, int, int],
    ) -> str:
        """Start a new recording session directory & background writer thread."""
        if self._recording:
            return self._session_dir

        stamp = strftime("%Y%m%d_%H%M%S", localtime())
        folder_name = f"{stamp}_{_safe_slug(track_name, 'track')}_{_safe_slug(car_model, 'car')}"
        session_dir = os.path.join(self._base_dir, folder_name)
        os.makedirs(session_dir, exist_ok=True)
        log_path = os.path.join(session_dir, "telemetry.jsonl.gz")

        self._session_dir = session_dir
        self._log_path = log_path
        self._frame_count = 0
        self._mark_count = 0
        self._dropped_count = 0
        self._queue = queue.Queue(maxsize=2048)
        self._recording = True

        header = {
            "type": "header",
            "schema": LOG_SCHEMA_VERSION,
            "started_at": stamp,
            "api_name": api_name,
            "track_name": track_name,
            "car_model": car_model,
            "screen_geom": list(screen_geom),
            "profile": dict(profile) if profile is not None else None,
            "wcfg": dict(wcfg),
        }
        self._queue.put(("json", header))

        self._thread = threading.Thread(
            target=self._writer_loop,
            args=(log_path,),
            name="RearRadarRecorder",
            daemon=True,
        )
        self._thread.start()
        logger.info("REAR RADAR REC: started session at %s", session_dir)
        return session_dir

    def enqueue_frame(self, record: dict[str, Any]) -> None:
        """Non-blocking frame enqueue from the overlay timer thread."""
        if not self._recording:
            return
        try:
            self._queue.put_nowait(("json", record))
            self._frame_count += 1
        except queue.Full:
            self._dropped_count += 1

    def enqueue_mark(
        self,
        mark_id: int,
        burst_index: int,
        seq: int,
        mono_t: float,
        sim_t: float,
        crop_rect: Tuple[int, int, int, int],
        quad_in_crop: Sequence[Tuple[float, float]],
        qimage: Any = None,
        note: str = "hotkey",
    ) -> str:
        """Enqueue a MARK event and optional cropped QImage for async PNG saving."""
        if not self._recording:
            return ""
        image_name = ""
        if qimage is not None:
            image_name = f"mark_{mark_id:03d}_{burst_index}_t{sim_t:.2f}s.png"
            image_path = os.path.join(self._session_dir, image_name)
            try:
                self._queue.put_nowait(("image", image_path, qimage))
            except queue.Full:
                self._dropped_count += 1
                image_name = ""

        mark_record = {
            "type": "mark",
            "mark_id": mark_id,
            "burst_idx": burst_index,
            "seq": seq,
            "mt": _r(mono_t, 4),
            "st": _r(sim_t, 4),
            "img": image_name,
            "crop": list(crop_rect),
            "quad_crop": [[round(float(x), 2), round(float(y), 2)] for x, y in quad_in_crop],
            "note": note,
        }
        try:
            self._queue.put_nowait(("json", mark_record))
            if burst_index == 0:
                self._mark_count += 1
        except queue.Full:
            self._dropped_count += 1
        return image_name

    def stop(self, wait_timeout: float = 5.0) -> str:
        """Flush pending frames/images, close gzip file cleanly, and return session directory."""
        if not self._recording:
            return self._session_dir
        self._recording = False
        try:
            self._queue.put(("stop",), timeout=1.0)
        except queue.Full:
            pass
        if self._thread is not None:
            self._thread.join(timeout=wait_timeout)
            self._thread = None
        logger.info(
            "REAR RADAR REC: stopped (%d frames, %d marks, %d dropped) -> %s",
            self._frame_count,
            self._mark_count,
            self._dropped_count,
            self._session_dir,
        )
        return self._session_dir

    def _writer_loop(self, log_path: str) -> None:
        """Background worker serializing gzip JSONL and saving cropped PNG snapshots."""
        try:
            with gzip.open(log_path, "wt", encoding="utf-8", compresslevel=4) as gz:
                while True:
                    item = self._queue.get()
                    kind = item[0]
                    if kind == "stop":
                        break
                    if kind == "json":
                        gz.write(json.dumps(item[1], separators=(",", ":")) + "\n")
                    elif kind == "image":
                        image_path, qimage = item[1], item[2]
                        try:
                            qimage.save(image_path, "PNG")
                        except Exception as exc:
                            logger.error("REAR RADAR REC: failed saving %s: %s", image_path, exc)
        except Exception as exc:
            logger.error("REAR RADAR REC: writer thread error: %s", exc)


# ---------------------------------------------------------------------------
# Offline log reader & sample reconstruction (for analysis & A/B replay)
# ---------------------------------------------------------------------------

def resolve_log_path(path: str) -> str:
    """Accept either a session directory or a direct telemetry.jsonl(.gz) path."""
    if os.path.isdir(path):
        gz_path = os.path.join(path, "telemetry.jsonl.gz")
        if os.path.exists(gz_path):
            return gz_path
        plain_path = os.path.join(path, "telemetry.jsonl")
        if os.path.exists(plain_path):
            return plain_path
    return path


def load_rear_radar_log(path: str) -> Tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Load recorded session returning (header, frames, marks)."""
    log_path = resolve_log_path(path)
    opener = gzip.open if log_path.endswith(".gz") else open

    header: dict[str, Any] = {}
    frames: list[dict[str, Any]] = []
    marks: list[dict[str, Any]] = []

    with opener(log_path, "rt", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            rec_type = obj.get("type")
            if rec_type == "header":
                header = obj
            elif rec_type == "frame":
                frames.append(obj)
            elif rec_type == "mark":
                marks.append(obj)

    return header, frames, marks


def frame_record_to_samples(
    record: Mapping[str, Any]
) -> Tuple[VehicleSample, list[VehicleSample], float, float]:
    """Reconstruct (player, opponents, track_length, mono_t) from a recorded JSONL frame."""
    p = record["plr"]
    p_ori = p["ori"]
    player = VehicleSample(
        slot_id=int(p["id"]),
        driver_name=str(p.get("drv", "Player")),
        vehicle_class=str(p.get("cls", "")),
        is_player=True,
        in_pit=int(p.get("pit", 0)),
        elapsed_time=float(p.get("t", record.get("st", 0.0))),
        pos_xyz=(float(p["pos"][0]), float(p["pos"][1]), float(p["pos"][2])),
        ori_matrix=(
            (float(p_ori[0][0]), float(p_ori[0][1]), float(p_ori[0][2])),
            (float(p_ori[1][0]), float(p_ori[1][1]), float(p_ori[1][2])),
            (float(p_ori[2][0]), float(p_ori[2][1]), float(p_ori[2][2])),
        ),
        local_vel=(float(p["lvel"][0]), float(p["lvel"][1]), float(p["lvel"][2])),
        speed=float(p.get("spd", 0.0)),
        lap_distance=float(p.get("lapd", 0.0)),
        estimated_laptime=float(p.get("elt", 120.0)),
        is_yellow=False,
        has_local_vel=bool(p.get("hlv", True)),
        local_rot=(float(p["lrot"][0]), float(p["lrot"][1]), float(p["lrot"][2])),
        local_accel=(float(p["lacc"][0]), float(p["lacc"][1]), float(p["lacc"][2])),
    )

    opponents: list[VehicleSample] = []
    for o in record.get("opps", ()):
        o_ori = o["ori"]
        opponents.append(
            VehicleSample(
                slot_id=int(o["id"]),
                driver_name=str(o.get("drv", "")),
                vehicle_class=str(o.get("cls", "")),
                is_player=False,
                in_pit=int(o.get("pit", 0)),
                elapsed_time=float(o.get("t", record.get("st", 0.0))),
                pos_xyz=(float(o["pos"][0]), float(o["pos"][1]), float(o["pos"][2])),
                ori_matrix=(
                    (float(o_ori[0][0]), float(o_ori[0][1]), float(o_ori[0][2])),
                    (float(o_ori[1][0]), float(o_ori[1][1]), float(o_ori[1][2])),
                    (float(o_ori[2][0]), float(o_ori[2][1]), float(o_ori[2][2])),
                ),
                local_vel=(float(o["lvel"][0]), float(o["lvel"][1]), float(o["lvel"][2])),
                speed=float(o.get("spd", 0.0)),
                lap_distance=float(o.get("lapd", 0.0)),
                estimated_laptime=float(o.get("elt", 120.0)),
                is_yellow=bool(o.get("yel", False)),
                has_local_vel=bool(o.get("hlv", True)),
                time_gap_behind=float("inf") if o.get("rtg") is None else float(o["rtg"]),
            )
        )

    track_length = float(record.get("tlen") or 0.0)
    mono_t = float(record.get("mt") or record.get("st") or 0.0)
    return player, opponents, track_length, mono_t
