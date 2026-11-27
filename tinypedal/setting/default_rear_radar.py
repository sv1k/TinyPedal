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
Default per-car rear-view monitor radar profile setting
"""

from __future__ import annotations

from math import isfinite
from types import MappingProxyType
from typing import Any, Mapping

# Default normalized 4-corner quad (TL, TR, BR, BL) on the target display
DEFAULT_QUAD: tuple[tuple[float, float], ...] = (
    (0.62, 0.65),
    (0.86, 0.65),
    (0.86, 0.87),
    (0.62, 0.87),
)

REAR_RADAR_PROFILE_DEFAULT: Mapping[str, Any] = MappingProxyType({
    "enabled": True,
    "screen_name": "",
    "quad": [[x, y] for x, y in DEFAULT_QUAD],
    "cam_hfov": 78.0,
    "cam_vfov": 0.0,
    "cam_pitch": -2.0,
    "cam_yaw": 4.0,
    "cam_offset_x": 0.25,
    "cam_offset_y": 1.0,
    "cam_offset_z": 0.50,
    "horizon_offset": 0.07,
    "target_height_offset": 0.55,
    "opponent_half_length": 0.0,
    "bumper_distance_offset": 4.45,
    "corner_radius": 0.0,
})

# Empty by default so cars without a calibrated rear-view camera screen (mirror-only cars)
# stay automatically hidden until the user creates/calibrates a profile for that car model.
REAR_RADAR_PROFILES_DEFAULT: dict[str, dict[str, Any]] = {}

_FLOAT_KEYS = (
    "cam_hfov",
    "cam_vfov",
    "cam_pitch",
    "cam_yaw",
    "cam_offset_x",
    "cam_offset_y",
    "cam_offset_z",
    "horizon_offset",
    "target_height_offset",
    "opponent_half_length",
    "bumper_distance_offset",
    "corner_radius",
)


def new_rear_radar_profile(
    screen_name: str = "",
    source: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a fresh deep-copied car rear-radar profile dict."""
    base = source if source is not None else REAR_RADAR_PROFILE_DEFAULT
    raw_quad = base.get("quad", DEFAULT_QUAD)
    if _is_valid_quad(raw_quad):
        quad = [[float(pt[0]), float(pt[1])] for pt in raw_quad]
    else:
        quad = [[x, y] for x, y in DEFAULT_QUAD]

    profile: dict[str, Any] = {
        "enabled": bool(base.get("enabled", True)),
        "screen_name": str(screen_name if screen_name else base.get("screen_name", "")),
        "quad": quad,
    }
    for key in _FLOAT_KEYS:
        val = base.get(key, REAR_RADAR_PROFILE_DEFAULT[key])
        if isinstance(val, (int, float)) and not isinstance(val, bool) and isfinite(val):
            profile[key] = float(val)
        else:
            profile[key] = float(REAR_RADAR_PROFILE_DEFAULT[key])
    return profile


def _is_valid_quad(quad: Any) -> bool:
    """Return True if quad is a sequence of 4 finite [x, y] coordinate pairs."""
    if not isinstance(quad, (list, tuple)) or len(quad) != 4:
        return False
    for pt in quad:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            return False
        x, y = pt[0], pt[1]
        if (
            not isinstance(x, (int, float))
            or isinstance(x, bool)
            or not isinstance(y, (int, float))
            or isinstance(y, bool)
            or not isfinite(x)
            or not isfinite(y)
        ):
            return False
        if not (-2.0 <= x <= 3.0 and -2.0 <= y <= 3.0):
            return False
    return True


def validate_rear_radar_profiles(dict_user: dict[str, Any]) -> bool:
    """Validate & repair per-car rear radar profile dict in-place. Returns True if modified."""
    save_change = False
    for model_name in tuple(dict_user):
        data = dict_user[model_name]
        if not isinstance(data, dict):
            dict_user[model_name] = new_rear_radar_profile()
            save_change = True
            continue

        if "enabled" not in data or not isinstance(data["enabled"], bool):
            data["enabled"] = bool(REAR_RADAR_PROFILE_DEFAULT["enabled"])
            save_change = True

        if "screen_name" not in data or not isinstance(data["screen_name"], str):
            data["screen_name"] = ""
            save_change = True

        if "quad" not in data or not _is_valid_quad(data["quad"]):
            data["quad"] = [[x, y] for x, y in DEFAULT_QUAD]
            save_change = True
        else:
            normalized = [[float(pt[0]), float(pt[1])] for pt in data["quad"]]
            if data["quad"] != normalized:
                data["quad"] = normalized
                save_change = True

        for key in _FLOAT_KEYS:
            val = data.get(key)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not isfinite(val):
                data[key] = float(REAR_RADAR_PROFILE_DEFAULT[key])
                save_change = True
            elif isinstance(val, int):
                data[key] = float(val)
                save_change = True

    return save_change
