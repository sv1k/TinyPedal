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
Bosch CAS-M style rear-view monitor 3D projection, kinematics, and threat tracking.

Pure-Python module (no Qt dependency) so all math, projection, filtering,
hysteresis, and multi-car threat logic can be unit-tested deterministically.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from math import asin, atan, atan2, cos, degrees, exp, hypot, isfinite, radians, sin, tan
import os
from typing import Iterable, Mapping, Sequence, Tuple

from ..calculation import circular_position_relative

Vec3 = Tuple[float, float, float]
Mat3 = Tuple[Vec3, Vec3, Vec3]

# Threat states (ascending urgency)
THREAT_SAFE = 0
THREAT_CAUTION = 1
THREAT_CRITICAL = 2

# Overtake arrow direction
OVERTAKE_NONE = 0
OVERTAKE_LEFT = -1
OVERTAKE_RIGHT = 1

# Blind-spot severity
BLIND_NONE = 0
BLIND_NEARBY = 1
BLIND_CRITICAL = 2

# Unified CAS-M3 side arrow modes (per side: left & right independently)
SIDE_ARROW_NONE = 0
SIDE_ARROW_SIDE_BY_SIDE = 1  # Steady arrow: car closely alongside (blind spot / overlap)
SIDE_ARROW_OVERTAKE = 2      # Flashing arrow: car behind actively committing to overtake
SIDE_ARROW_SIDE_FLASH = 3    # Flashing arrow: car just joined my side (entry alert, then steady)

# A car must be out of the side zone this long (s) before its return flashes again
SIDE_ENTRY_REARM = 1.0

# Color modes
COLOR_MODE_THREAT_CLASS_BADGE = "Threat + Class Badge"
COLOR_MODE_PURE_THREAT = "Threat Only"
COLOR_MODE_CLASS_FILL = "Class Fill + Threat Border"

# Marker geometry styles
MARKER_STYLE_CHEVRON = "Chevron"
MARKER_STYLE_TRIANGLE = "Triangle"

# Threat color classification modes
THREAT_MODE_SPEED_DELTA = "Speed Delta"
THREAT_MODE_DISTANCE_TTC = "Distance & TTC"

# Lateral velocity calculation modes
LAT_VEL_CORIOLIS = "Coriolis Corrected"
LAT_VEL_FINITE_DIFF = "Camera Finite-Diff"
LAT_VEL_RAW = "Raw 3D Velocity"

GRAVITY = 9.80665

# RTG smoothing: snap instead of gliding on a raw jump (lap wrap, teleport, slot reuse)
# or when the car comes back after being absent from the RTG range
RTG_SNAP_JUMP = 0.5          # seconds of gap change in one update
RTG_SNAP_ABSENT_TIME = 1.0   # seconds

# Slow baseline (s) removed from vertical G before the optional heave shift
HEAVE_BASELINE_TIME = 0.45

# Fallback WEC/endurance class speed tier (lower = faster class) used only when
# estimated lap times have not yet differentiated classes (e.g. practice out-lap).
CLASS_SPEED_TIER: Mapping[str, int] = {
    "Hyper": 1,
    "Hypercar": 1,
    "LMH": 1,
    "LMDh": 1,
    "GTP": 1,
    "LMP1": 1,
    "Formula Pro": 1,
    "DPi": 2,
    "LMP2": 2,
    "LMP2_ELMS": 2,
    "LMP3": 3,
    "GTE": 4,
    "GT2": 4,
    "GT3": 5,
    "LMGT3": 5,
    "GT4": 6,
}

# Identity 3x3 orientation matrix (local +X=left, +Y=up, +Z=rear)
IDENTITY_MAT3: Mat3 = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)


@dataclass(frozen=True)
class RearCameraParams:
    """Per-car rear-view camera intrinsics & mount extrinsics (calibrated to LMU 64x14 baseline)."""

    cam_hfov: float = 38.0          # Horizontal FOV in degrees at LMU baseline (Width=64, Height=14)
    cam_vfov: float = 0.0           # Vertical FOV in degrees (0 = auto from HFOV & quad aspect)
    cam_pitch: float = -2.0         # Camera pitch in degrees (negative tilts downward)
    cam_yaw: float = 1.5            # Camera yaw in degrees (positive shifts view left on display)
    cam_offset_x: float = 0.0       # Camera local X offset (+left / driver side, meters)
    cam_offset_y: float = 1.0       # Camera local Y offset (+up from CG, meters)
    cam_offset_z: float = 0.50      # Virtual mirror optical Z offset (+rear from CG, meters)
    horizon_offset: float = 0.10    # Vertical normalized shift on screen (-up / +down)
    mirror_horizontal: bool = True  # Mirror left/right like a real rear-view camera display
    target_height_offset: float = 0.55  # Height above opponent CG to anchor pin (windshield/roof)
    opponent_half_length: float = 0.0   # Optical target Z offset toward opponent nose (0 = visual CG center)
    bumper_distance_offset: float = 4.45  # Physical player-rear + opponent-front CG clearance (meters)

    @classmethod
    def from_profile(cls, profile: Mapping, mirror_horizontal: bool = True) -> RearCameraParams:
        """Build camera params from a car profile dict."""
        return cls(
            cam_hfov=max(float(profile.get("cam_hfov", 38.0)), 10.0),
            cam_vfov=max(float(profile.get("cam_vfov", 0.0)), 0.0),
            cam_pitch=float(profile.get("cam_pitch", -2.0)),
            cam_yaw=float(profile.get("cam_yaw", 1.5)),
            cam_offset_x=float(profile.get("cam_offset_x", 0.0)),
            cam_offset_y=float(profile.get("cam_offset_y", 1.0)),
            cam_offset_z=float(profile.get("cam_offset_z", 0.50)),
            horizon_offset=float(profile.get("horizon_offset", 0.10)),
            mirror_horizontal=mirror_horizontal,
            target_height_offset=float(profile.get("target_height_offset", 0.55)),
            opponent_half_length=max(float(profile.get("opponent_half_length", 0.0)), 0.0),
            bumper_distance_offset=max(float(profile.get("bumper_distance_offset", 4.45)), 0.0),
        )


def apply_lmu_mirror_compensation(
    cam: RearCameraParams,
    mirror_width: float,
    mirror_height: float,
    baseline_width: float = 64.0,
    baseline_height: float = 14.0,
    independent: bool = False,
    monitor_aspect: float = 16.0 / 9.0,
) -> RearCameraParams:
    """Scale camera HFOV/VFOV from LMU baseline (64x14) to match current Rearview Width & Height."""
    bw = max(baseline_width, 1.0)
    bh = max(baseline_height, 1.0)
    w = mirror_width if mirror_width > 0.0 else bw
    h = mirror_height if mirror_height > 0.0 else bh

    k_h = max(min(h / bh, 4.0), 0.25)
    k_w = max(min(w / bw, 4.0), 0.25)

    if abs(k_h - 1.0) < 1e-3 and abs(k_w - 1.0) < 1e-3:
        return cam

    aspect = max(monitor_aspect, 0.2)
    tan_h0 = tan(radians(max(cam.cam_hfov, 10.0) * 0.5))
    if cam.cam_vfov > 0.0:
        tan_v0 = tan(radians(max(cam.cam_vfov, 5.0) * 0.5))
    else:
        tan_v0 = tan_h0 / aspect

    tan_v_eff = tan_v0 * k_h
    width_factor = k_w if (independent or abs(k_w - 1.0) > 0.01) else 1.0
    tan_h_eff = tan_h0 * k_h * width_factor

    eff_hfov = max(min(2.0 * degrees(atan(tan_h_eff)), 145.0), 15.0)
    eff_vfov = max(min(2.0 * degrees(atan(tan_v_eff)), 120.0), 8.0)

    return RearCameraParams(
        cam_hfov=eff_hfov,
        cam_vfov=eff_vfov,
        cam_pitch=cam.cam_pitch,
        cam_yaw=cam.cam_yaw,
        cam_offset_x=cam.cam_offset_x,
        cam_offset_y=cam.cam_offset_y,
        cam_offset_z=cam.cam_offset_z,
        horizon_offset=cam.horizon_offset,
        mirror_horizontal=cam.mirror_horizontal,
        target_height_offset=cam.target_height_offset,
        opponent_half_length=cam.opponent_half_length,
        bumper_distance_offset=cam.bumper_distance_offset,
    )


def read_lmu_mirror_settings(
    user_data_dir: str, player_profile: str = "player"
) -> Tuple[float, float, bool] | None:
    """Read (Rearview Width, Rearview Height, Rearview Independent) from LMU Settings.JSON."""
    candidates: list[str] = []
    if player_profile:
        if os.path.isabs(player_profile):
            candidates.append(os.path.join(player_profile, "Settings.JSON"))
            if player_profile.lower().endswith(".json"):
                candidates.append(player_profile)
        elif user_data_dir:
            candidates.append(os.path.join(user_data_dir, player_profile, "Settings.JSON"))
    if user_data_dir:
        candidates.append(os.path.join(user_data_dir, "player", "Settings.JSON"))
        candidates.append(os.path.join(user_data_dir, "Settings.JSON"))

    for path in candidates:
        if not path or not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as fp:
                data = json.load(fp)
        except (OSError, ValueError):
            continue

        section = data.get("Graphic Options") if isinstance(data, dict) else None
        if not isinstance(section, dict):
            section = data if isinstance(data, dict) else {}

        width = section.get("Rearview Width", section.get("Rearview_Width"))
        height = section.get("Rearview Height", section.get("Rearview_Height"))
        indep = section.get("Rearview Independent", section.get("Rearview_Independent", False))

        if isinstance(width, (int, float)) and isinstance(height, (int, float)):
            if width > 0 and height > 0:
                return float(width), float(height), bool(indep)
    return None


@dataclass(frozen=True)
class RearRadarConfig:
    """All manually tunable distances, TTC triggers, filtering, and behavior thresholds."""

    # Detection & scale bounds (meters / seconds)
    max_detection_distance: float = 80.0
    max_detection_distance_faster_class: float = 100.0
    min_detection_distance: float = 0.25
    distance_scale_max: float = 80.0
    rtg_scale_max: float = 3.0
    rtg_smoothing_time: float = 0.25          # seconds (EMA time constant), 0 = off

    # Threat thresholds
    threat_mode: str = THREAT_MODE_SPEED_DELTA
    caution_closing_speed_kph: float = 10.0    # Yellow at >= 10 km/h delta (Green < 10 km/h)
    critical_closing_speed_kph: float = 20.0   # Red at >= 20 km/h delta (Yellow 10..19.9 km/h)
    # Speed Delta range caps: closing speed alone flags far cars that are only catching up
    # through a braking zone (they brake later, then slow down too) and never arrive.
    critical_max_distance: float = 25.0        # Red only within this bumper distance (m)
    caution_max_distance: float = 40.0         # Yellow only within this bumper distance (m)
    faster_class_threat_distance_multiplier: float = 2.0  # Faster classes close quicker: wider caps
    caution_distance: float = 22.0
    caution_proximity_distance: float = 12.0   # yellow even at matched speed when very close
    critical_distance: float = 10.0
    critical_min_closing_speed: float = 1.5    # m/s required for critical distance trigger
    danger_proximity_distance: float = 3.5     # bumper-to-bumper unconditional critical
    caution_ttc: float = 3.5
    faster_class_caution_ttc: float = 4.5
    critical_ttc: float = 1.5
    min_closing_speed: float = 0.5  # m/s

    # Overtake / dive-bomb prediction
    overtake_max_distance: float = 32.0
    overtake_slow_speed_kph: float = 70.0     # at/below player speed: arrow only within danger_proximity_distance (0 = off)
    overtake_ttc: float = 1.65
    overtake_min_closing_speed: float = 2.8   # m/s (~10 km/h) minimum closing speed for dive arrow
    overtake_confirm_time: float = 0.18       # seconds sustained lateral commit before firing arrow
    overtake_prediction_time: float = 0.95    # seconds linear lateral lookahead (damped in corners)
    overtake_lateral_threshold: float = 0.95  # meters from centerline at t_pred
    overtake_max_lateral_offset: float = 5.5  # max |x| corridor (blocks wide hairpin/chicane cars)
    overtake_lateral_speed: float = 0.50      # m/s lateral speed supporting commit
    overtake_switcheroo_speed: float = 1.40   # m/s lateral sweep speed across center for switcheroo
    overtake_min_offset: float = 0.45         # meters immediate lateral offset supporting commit
    lateral_velocity_source: str = LAT_VEL_FINITE_DIFF
    omega_compensation_sign: float = 1.0      # +1 standard right-hand, -1 inverted, 0 disabled

    # Blind-spot / side-by-side zone, in meters of clear gap between the two car bodies.
    # The game gives no car dimensions, so both cars are assumed to be
    # blind_spot_vehicle_length x blind_spot_vehicle_width (LMU cars: 4.5-5.1 m x 1.9-2.05 m).
    blind_spot_vehicle_length: float = 4.8
    blind_spot_vehicle_width: float = 2.0
    blind_spot_ahead_gap: float = 0.0        # their tail up to this far ahead of my nose
    blind_spot_behind_gap: float = 0.2       # their nose up to this far behind my tail
    blind_spot_side_gap: float = 2.5         # widest side gap that still shows the arrow
    blind_spot_critical_side_gap: float = 0.8  # side gap at or below this is critical (red)
    blind_spot_max_side_overlap: float = 0.9   # more width overlap than this = in line, not beside
    blind_spot_hold_time: float = 0.20
    # Side monitor: a car joining my side (anywhere from my front to rear bumper, from behind or
    # when I catch it) flashes the arrow for side_entry_flash_time, then the arrow stays steady.
    side_entry_flash_time: float = 1.5       # seconds (0 = steady arrow right away)
    # Predictive overtake arrow (car still behind, committing to a side) for faster classes only;
    # same/slower class cars alert only once they are at my side.
    overtake_arrow_faster_class_only: bool = True

    # Filtering, smoothing, hysteresis, multi-car caps
    max_tracked_vehicles: int = 3
    rtg_max_vehicles: int = 5                 # RTG diamonds shown (own cap, independent of chevrons)
    ignore_pit_lane_vehicles: bool = True
    hairpin_track_distance_multiplier: float = 1.8
    faster_class_pace_ratio: float = 0.04
    velocity_smoothing_tau: float = 0.10      # seconds (EMA time constant)
    hysteresis_hold_time: float = 0.35        # seconds before threat de-escalation
    overtake_hold_time: float = 0.45          # seconds before overtake arrow clears
    hysteresis_margin: float = 0.15           # 15% deadband on de-escalation
    max_extrapolation_dt: float = 0.10        # cap netcode extrapolation (seconds)
    projection_latency_lead: float = 0.035    # seconds lead compensation for shared-mem/DWM lag in turns
    teleport_reset_distance: float = 15.0     # reset filter on sudden warp/slot reuse
    mirror_horizontal: bool = True

    @classmethod
    def from_wcfg(cls, wcfg: Mapping) -> RearRadarConfig:
        """Create tunable config directly from TinyPedal widget config dict."""
        max_dist = max(float(wcfg.get("maximum_detection_distance", 80.0)), 10.0)
        return cls(
            max_detection_distance=max_dist,
            max_detection_distance_faster_class=max(
                float(wcfg.get("maximum_detection_distance_faster_class", 100.0)), max_dist
            ),
            min_detection_distance=max(float(wcfg.get("minimum_detection_distance", 0.25)), 0.05),
            distance_scale_max=max(float(wcfg.get("distance_scale_maximum", 80.0)), 10.0),
            rtg_scale_max=max(float(wcfg.get("rtg_scale_maximum", 3.0)), 0.5),
            rtg_smoothing_time=max(float(wcfg.get("rtg_smoothing_time", 0.25)), 0.0),
            threat_mode=str(wcfg.get("rear_radar_threat_mode", THREAT_MODE_SPEED_DELTA)),
            caution_closing_speed_kph=max(float(wcfg.get("caution_closing_speed_kph", 10.0)), 0.5),
            critical_closing_speed_kph=max(float(wcfg.get("critical_closing_speed_kph", 20.0)), 1.0),
            critical_max_distance=max(float(wcfg.get("critical_maximum_distance", 25.0)), 1.0),
            caution_max_distance=max(float(wcfg.get("caution_maximum_distance", 40.0)), 1.0),
            faster_class_threat_distance_multiplier=max(
                float(wcfg.get("faster_class_threat_distance_multiplier", 2.0)), 1.0
            ),
            caution_distance=max(float(wcfg.get("caution_distance_threshold", 22.0)), 1.0),
            caution_proximity_distance=max(float(wcfg.get("caution_proximity_distance", 12.0)), 0.5),
            critical_distance=max(float(wcfg.get("critical_distance_threshold", 10.0)), 0.5),
            critical_min_closing_speed=max(float(wcfg.get("critical_minimum_closing_speed", 1.5)), 0.0),
            danger_proximity_distance=max(float(wcfg.get("danger_proximity_distance", 3.5)), 0.5),
            caution_ttc=max(float(wcfg.get("caution_ttc_threshold", 3.5)), 0.2),
            faster_class_caution_ttc=max(float(wcfg.get("faster_class_caution_ttc_threshold", 4.5)), 0.2),
            critical_ttc=max(float(wcfg.get("critical_ttc_threshold", 1.5)), 0.1),
            min_closing_speed=max(float(wcfg.get("minimum_closing_speed", 0.5)), 0.05),
            overtake_max_distance=max(float(wcfg.get("overtake_maximum_distance", 32.0)), 5.0),
            overtake_slow_speed_kph=max(float(wcfg.get("overtake_slow_speed_kph", 70.0)), 0.0),
            overtake_ttc=max(float(wcfg.get("overtake_ttc_threshold", 1.65)), 0.2),
            overtake_min_closing_speed=max(float(wcfg.get("overtake_minimum_closing_speed", 2.8)), 0.0),
            overtake_confirm_time=max(float(wcfg.get("overtake_confirm_time", 0.18)), 0.0),
            overtake_prediction_time=max(float(wcfg.get("overtake_prediction_time", 0.95)), 0.2),
            overtake_lateral_threshold=max(float(wcfg.get("overtake_lateral_threshold", 0.95)), 0.2),
            overtake_max_lateral_offset=max(float(wcfg.get("overtake_maximum_lateral_offset", 5.5)), 1.5),
            overtake_lateral_speed=max(float(wcfg.get("overtake_lateral_speed_threshold", 0.5)), 0.05),
            overtake_switcheroo_speed=max(float(wcfg.get("overtake_switcheroo_lateral_speed", 1.4)), 0.2),
            overtake_min_offset=max(float(wcfg.get("overtake_minimum_lateral_offset", 0.45)), 0.05),
            lateral_velocity_source=str(wcfg.get("rear_radar_lateral_velocity_source", LAT_VEL_FINITE_DIFF)),
            omega_compensation_sign=float(wcfg.get("coriolis_compensation_sign", 1.0)),
            blind_spot_vehicle_length=max(float(wcfg.get("blind_spot_vehicle_length", 4.8)), 1.0),
            blind_spot_vehicle_width=max(float(wcfg.get("blind_spot_vehicle_width", 2.0)), 0.5),
            blind_spot_ahead_gap=max(float(wcfg.get("blind_spot_ahead_gap", 0.0)), -2.0),
            blind_spot_behind_gap=max(float(wcfg.get("blind_spot_behind_gap", 0.2)), -2.0),
            blind_spot_side_gap=max(float(wcfg.get("blind_spot_side_gap", 2.5)), 0.0),
            blind_spot_critical_side_gap=max(float(wcfg.get("blind_spot_critical_side_gap", 0.8)), 0.0),
            blind_spot_max_side_overlap=max(float(wcfg.get("blind_spot_maximum_side_overlap", 0.9)), 0.0),
            side_entry_flash_time=max(float(wcfg.get("side_entry_flash_duration", 1.5)), 0.0),
            overtake_arrow_faster_class_only=bool(wcfg.get("enable_overtake_arrow_faster_class_only", True)),
            max_tracked_vehicles=max(int(wcfg.get("maximum_tracked_vehicles", 3)), 1),
            rtg_max_vehicles=max(int(wcfg.get("rtg_maximum_vehicles", 5)), 1),
            ignore_pit_lane_vehicles=bool(wcfg.get("enable_ignore_pit_lane_vehicles", True)),
            hairpin_track_distance_multiplier=max(float(wcfg.get("hairpin_filter_distance_multiplier", 1.8)), 1.0),
            faster_class_pace_ratio=max(float(wcfg.get("faster_class_pace_difference_ratio", 0.04)), 0.01),
            velocity_smoothing_tau=max(float(wcfg.get("velocity_smoothing_time", 0.10)), 0.0),
            hysteresis_hold_time=max(float(wcfg.get("threat_hold_time", 0.35)), 0.0),
            overtake_hold_time=max(float(wcfg.get("overtake_arrow_hold_time", 0.45)), 0.0),
            hysteresis_margin=max(float(wcfg.get("threat_hysteresis_margin", 0.15)), 0.0),
            projection_latency_lead=max(min(float(wcfg.get("projection_latency_lead", 0.035)), 0.12), 0.0),
            mirror_horizontal=bool(wcfg.get("enable_mirror_horizontal", True)),
        )


@dataclass(frozen=True)
class MotionCompensationConfig:
    """Cockpit camera motion compensation (LMU Stabilise Horizon + optional G-force head physics).

    Fitted to in-game screenshots (6 tracks, McLaren 720S GT3). The cockpit camera lags the
    chassis pitch, so the dash shifts by the pitch lag. That shift acts along the world vertical
    while the screen is rolled with the car, so on camber part of it shows as a sideways shift.
    A pitch rotation also moves an off-centre monitor slightly sideways (perspective). The dash
    does not roll. Yaw rate, lateral G and steering have no measurable effect.

    The fitted model constants (pitch gain, roll gain, filter time) are code defaults and are NOT
    read from the widget config: a value stored by an older build would mask every refit. The
    config holds the rig value (cockpit FOV) and user trims (1.0 = as fitted).
    """

    enabled: bool = True
    cockpit_vfov: float = 32.3          # Effective cockpit vertical FOV in degrees (sets px per radian)
    horizon_pitch_gain: float = 0.8     # Fraction of the pitch lag that shows as dash shift (fitted)
    horizon_roll_gain: float = 0.0      # Dash roll per roll lag (0 = dash does not roll, as measured)
    horizon_filter_time: float = 0.20   # Camera lag time constant behind the chassis (seconds, fitted)
    pitch_trim: float = 1.0             # User trim on the vertical shift
    side_trim: float = 1.0              # User trim on the sideways shift (camber + perspective)
    gforce_sway_x: float = 0.0          # Lateral G horizontal shift (px per G; 0 for Head Physics 0%)
    gforce_pitch_y: float = 0.0         # Longitudinal G vertical shift (px per G; +braking)
    gforce_heave_y: float = 0.0         # High-pass vertical bump shift (px per G)
    gforce_roll_deg: float = 0.0        # Lateral G head roll (deg per G)
    gforce_zoom: float = 0.0            # Longitudinal G lean-in scale (fraction per G)
    gforce_filter_time: float = 0.10    # G-force spring smoothing time constant (seconds)
    max_shift_px: float = 90.0          # Hard translation clamp (px)
    max_roll_deg: float = 6.0           # Hard roll clamp (degrees)

    @classmethod
    def from_wcfg(cls, wcfg: Mapping) -> MotionCompensationConfig:
        return cls(
            enabled=bool(wcfg.get("enable_motion_compensation", True)),
            cockpit_vfov=max(min(float(wcfg.get("motion_cockpit_fov", 32.3)), 140.0), 15.0),
            pitch_trim=max(float(wcfg.get("motion_pitch_trim", 1.0)), 0.0),
            side_trim=max(float(wcfg.get("motion_side_trim", 1.0)), 0.0),
            gforce_sway_x=float(wcfg.get("motion_gforce_sway_x", 0.0)),
            gforce_pitch_y=float(wcfg.get("motion_gforce_pitch_y", 0.0)),
            gforce_heave_y=float(wcfg.get("motion_gforce_heave_y", 0.0)),
            gforce_roll_deg=float(wcfg.get("motion_gforce_roll_deg", 0.0)),
            gforce_zoom=float(wcfg.get("motion_gforce_zoom", 0.0)),
            gforce_filter_time=max(float(wcfg.get("motion_gforce_filter_time", 0.10)), 0.01),
            max_shift_px=max(float(wcfg.get("motion_shift_limit_px", 90.0)), 0.0),
            max_roll_deg=max(float(wcfg.get("motion_maximum_roll_deg", 6.0)), 0.0),
        )


@dataclass(frozen=True)
class MotionCompensationState:
    """Instantaneous cockpit monitor offset applied to the 4-corner quad."""

    dx_px: float = 0.0
    dy_px: float = 0.0
    roll_deg: float = 0.0
    zoom_scale: float = 1.0
    persp_xy: float = 0.0   # Sideways px per (px right of centre * px below centre): pitch perspective
    dpitch_deg: float = 0.0
    droll_deg: float = 0.0
    lat_g: float = 0.0
    lgt_g: float = 0.0
    vert_g: float = 0.0


@dataclass(frozen=True)
class VehicleSample:
    """Snapshot of one vehicle's 3D kinematics for rear-radar processing."""

    slot_id: int
    driver_name: str
    vehicle_class: str
    is_player: bool
    in_pit: int
    elapsed_time: float
    pos_xyz: Vec3
    ori_matrix: Mat3
    local_vel: Vec3          # (vx_left, vy_up, vz_rear)
    speed: float
    lap_distance: float = 0.0
    estimated_laptime: float = 120.0
    is_yellow: bool = False
    has_local_vel: bool = True
    local_rot: Vec3 = (0.0, 0.0, 0.0)     # (pitch_x, yaw_y, roll_z) rad/s
    local_accel: Vec3 = (0.0, 0.0, 0.0)   # (lat_x, vert_y, lgt_z) m/s^2
    time_gap_behind: float = float("inf")  # Real time gap behind player (s), from LMU time into lap


def real_time_gap_behind(plr_time_into: float, opp_time_into: float, plr_laptime: float) -> float:
    """Real time gap (s) of a car behind the player, same as Vehicles module relativeGapBehind.

    Wraps across the start/finish line using the player's estimated lap time.
    """
    if plr_laptime <= 0.0 or not isfinite(plr_time_into) or not isfinite(opp_time_into):
        return float("inf")
    return (plr_time_into - opp_time_into) % plr_laptime


@dataclass
class TrackedTarget:
    """Processed rear-view target ready for homography vector rendering & diagnostics."""

    slot_id: int
    driver_name: str
    vehicle_class: str
    is_faster_class: bool
    distance: float          # Bumper-to-camera longitudinal distance (meters)
    lateral_offset: float    # Mirrored screen lateral offset (+right, -left, meters)
    closing_speed: float     # Positive = approaching player (m/s)
    lateral_speed: float     # Selected lateral velocity used for prediction (+right, m/s)
    ttc: float               # Time to collision (seconds, inf if not closing)
    u: float                 # Normalized horizontal screen pos [0..1] (pin anchor)
    v: float                 # Normalized vertical screen pos [0..1] (pin anchor)
    display_v: float         # De-conflicted vertical pos for chevron body
    threat_level: int        # THREAT_SAFE / THREAT_CAUTION / THREAT_CRITICAL
    overtake_dir: int        # OVERTAKE_NONE / OVERTAKE_LEFT / OVERTAKE_RIGHT
    urgency: float           # Composite threat score (diagnostics; not used for ranking)
    rank: int = 0            # 0 = nearest car behind
    proximity_scale: float = 1.0  # Smooth icon scale factor [0.65 .. 1.35]
    is_yellow: bool = False
    time_gap: float = float("inf")  # Real time gap behind player (s) for the RTG scale
    # Diagnostic breakdown (displayed in real-time Debug Window)
    raw_lateral_speed: float = 0.0
    corr_lateral_speed: float = 0.0
    fd_lateral_speed: float = 0.0
    predicted_lateral: float = 0.0
    threat_reason: str = ""
    overtake_reason: str = ""


@dataclass(frozen=True)
class BlindSpotState:
    """Left/right side-by-side overlap state (zero dead-zone handoff)."""

    left_level: int = BLIND_NONE
    left_distance: float = 0.0
    left_class: str = ""
    right_level: int = BLIND_NONE
    right_distance: float = 0.0
    right_class: str = ""


@dataclass(frozen=True)
class SideArrowState:
    """Unified CAS-M3 left/right arrow state combining overtakes (flashing) and side-by-side (steady)."""

    left_mode: int = SIDE_ARROW_NONE
    left_blind_level: int = BLIND_NONE
    left_class: str = ""
    right_mode: int = SIDE_ARROW_NONE
    right_blind_level: int = BLIND_NONE
    right_class: str = ""


@dataclass(frozen=True)
class RtgMarker:
    """One car on the RTG (real time gap) scale. Independent of chevron detection range & camera FOV."""

    slot_id: int
    vehicle_class: str
    time_gap: float  # seconds behind the player


@dataclass(frozen=True)
class RearRadarFrame:
    """Complete frame output consumed by the Qt painter & debug HUD."""

    targets: Tuple[TrackedTarget, ...] = ()
    rtg_markers: Tuple[RtgMarker, ...] = ()  # nearest gap first, capped to rtg_max_vehicles
    blind_spot: BlindSpotState = BlindSpotState()
    side_arrows: SideArrowState = SideArrowState()
    primary_overtake_dir: int = OVERTAKE_NONE
    primary_overtake_class: str = ""
    primary_overtake_faster: bool = False
    debug_targets: Tuple[TrackedTarget, ...] = ()
    player_yaw_rate: float = 0.0


class _SlotFilterState:
    """Per-slot temporal state for EMA smoothing, finite-diff velocity, debounce, and hysteresis."""

    __slots__ = (
        "driver_name",
        "last_time",
        "last_pos",
        "last_x_cam",
        "has_x_cam",
        "ema_v_close",
        "ema_v_lat_raw",
        "ema_v_lat_corr",
        "ema_v_lat_fd",
        "ema_rtg",
        "rtg_raw",
        "rtg_time",
        "vel_initialized",
        "fd_initialized",
        "threat_level",
        "threat_hold_until",
        "overtake_dir",
        "overtake_hold_until",
        "overtake_pending_dir",
        "overtake_pending_since",
        "side_last_seen",
        "side_last_dir",
    )

    def __init__(self, driver_name: str, now: float, pos: Vec3) -> None:
        self.driver_name = driver_name
        self.last_time = now
        self.last_pos = pos
        self.last_x_cam = 0.0
        self.has_x_cam = False
        self.ema_v_close = 0.0
        self.ema_v_lat_raw = 0.0
        self.ema_v_lat_corr = 0.0
        self.ema_v_lat_fd = 0.0
        self.ema_rtg = 0.0
        self.rtg_raw = 0.0
        self.rtg_time = -1.0  # last update time of the RTG filter, < 0 = not initialized
        self.vel_initialized = False
        self.fd_initialized = False
        self.threat_level = THREAT_SAFE
        self.threat_hold_until = 0.0
        self.overtake_dir = OVERTAKE_NONE
        self.overtake_hold_until = 0.0
        self.overtake_pending_dir = OVERTAKE_NONE
        self.overtake_pending_since = 0.0
        self.side_last_seen = -1e9   # last time this car was in my side zone
        self.side_last_dir = OVERTAKE_NONE


# ---------------------------------------------------------------------------
# Pure 3D math & camera projection helpers
# ---------------------------------------------------------------------------

def mat3_mul_vec(m: Mat3, v: Vec3) -> Vec3:
    """Transform local vector to world coordinates: M @ v."""
    vx, vy, vz = v
    r0, r1, r2 = m
    return (
        r0[0] * vx + r0[1] * vy + r0[2] * vz,
        r1[0] * vx + r1[1] * vy + r1[2] * vz,
        r2[0] * vx + r2[1] * vy + r2[2] * vz,
    )


def mat3_t_mul_vec(m: Mat3, v: Vec3) -> Vec3:
    """Transform world vector to local coordinates: M^T @ v."""
    vx, vy, vz = v
    r0, r1, r2 = m
    return (
        r0[0] * vx + r1[0] * vy + r2[0] * vz,
        r0[1] * vx + r1[1] * vy + r2[1] * vz,
        r0[2] * vx + r1[2] * vy + r2[2] * vz,
    )


def is_valid_orientation_matrix(m: Mat3) -> bool:
    """Verify orientation matrix is non-degenerate (guards uninitialized telemetry)."""
    r0, r1, r2 = m
    norm0 = r0[0] * r0[0] + r0[1] * r0[1] + r0[2] * r0[2]
    norm1 = r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]
    norm2 = r2[0] * r2[0] + r2[1] * r2[1] + r2[2] * r2[2]
    return 0.5 < norm0 < 1.5 and 0.5 < norm1 < 1.5 and 0.5 < norm2 < 1.5


def make_orientation_matrix_ypr(yaw_rad: float = 0.0, pitch_rad: float = 0.0, roll_rad: float = 0.0) -> Mat3:
    """Build a local-to-world 3x3 orientation matrix matching LMU/rF2 conventions.

    Local frame: +X = left, +Y = up, +Z = rear (-Z = forward).
    Rotation order: R = Ry(yaw) @ Rx(pitch) @ Rz(roll).
    Note: positive pitch raises the nose (-Z moves up, +Z moves down).
    """
    cy, sy = cos(yaw_rad), sin(yaw_rad)
    cp, sp = cos(pitch_rad), sin(pitch_rad)
    cr, sr = cos(roll_rad), sin(roll_rad)

    # Ry(yaw) @ Rx(pitch) @ Rz(roll)
    m00 = cy * cr + sy * sp * sr
    m01 = -cy * sr + sy * sp * cr
    m02 = sy * cp

    m10 = cp * sr
    m11 = cp * cr
    m12 = -sp

    m20 = -sy * cr + cy * sp * sr
    m21 = sy * sr + cy * sp * cr
    m22 = cy * cp

    return (
        (m00, m01, m02),
        (m10, m11, m12),
        (m20, m21, m22),
    )


def extract_pitch_roll(m: Mat3) -> Tuple[float, float]:
    """Extract chassis pitch (nose-up positive) and roll (left-up positive) in radians from 3x3 mOri."""
    if not is_valid_orientation_matrix(m):
        return 0.0, 0.0
    sin_p = -m[1][2]
    if sin_p > 1.0:
        sin_p = 1.0
    elif sin_p < -1.0:
        sin_p = -1.0
    pitch = asin(sin_p)
    roll = atan2(m[1][0], m[1][1])
    return pitch, roll


def apply_motion_to_quad(
    base_quad: Sequence[Tuple[float, float]],
    motion: MotionCompensationState,
    screen_center: Tuple[float, float],
) -> list[Tuple[float, float]]:
    """Transform 4 quad corners by cockpit horizon/G-force motion around the cockpit optical center."""
    if (
        abs(motion.dx_px) < 1e-3
        and abs(motion.dy_px) < 1e-3
        and abs(motion.roll_deg) < 1e-3
        and abs(motion.zoom_scale - 1.0) < 1e-4
    ):
        return list(base_quad)

    cx, cy = screen_center
    rad = radians(motion.roll_deg)
    cr, sr = cos(rad), sin(rad)
    sc = motion.zoom_scale
    dx, dy = motion.dx_px, motion.dy_px

    out: list[Tuple[float, float]] = []
    for px, py in base_quad:
        rx = (px - cx) * sc
        ry = (py - cy) * sc
        # A pitch rotation moves an off-axis point sideways in proportion to its x*y offset
        nx = cx + (rx * cr - ry * sr) + dx + motion.persp_xy * (px - cx) * (py - cy)
        ny = cy + (rx * sr + ry * cr) + dy
        out.append((nx, ny))
    return out


class CockpitMotionCompensator:
    """Compensates cockpit dashboard motion from LMU Stabilise Horizon & optional G-force head physics."""

    def __init__(self, config: MotionCompensationConfig | None = None) -> None:
        self.cfg = config or MotionCompensationConfig()
        self._initialized = False
        self._ema_pitch = 0.0
        self._ema_roll = 0.0
        self._ema_lat_g = 0.0
        self._ema_lgt_g = 0.0
        self._ema_vert_g = 0.0
        self._ema_vert_baseline = 0.0
        self._last_time = -1.0

    def reset(self) -> None:
        """Reset all filter states (call on vehicle reset or session change)."""
        self._initialized = False
        self._ema_pitch = 0.0
        self._ema_roll = 0.0
        self._ema_lat_g = 0.0
        self._ema_lgt_g = 0.0
        self._ema_vert_g = 0.0
        self._ema_vert_baseline = 0.0
        self._last_time = -1.0

    def set_config(self, config: MotionCompensationConfig) -> None:
        self.cfg = config

    def update(
        self,
        ori_matrix: Mat3,
        local_accel: Vec3,
        screen_height: float,
        now_time: float,
    ) -> MotionCompensationState:
        """Compute instantaneous screen-space (dx, dy, roll_deg, zoom) for the cockpit monitor quad."""
        cfg = self.cfg
        if not cfg.enabled or screen_height <= 10.0:
            return MotionCompensationState()

        pitch, roll = extract_pitch_roll(ori_matrix)
        lat_g = local_accel[0] / GRAVITY
        vert_g = local_accel[1] / GRAVITY
        lgt_g = local_accel[2] / GRAVITY  # +positive when braking in LMU

        if not self._initialized or self._last_time < 0.0 or now_time < self._last_time or (now_time - self._last_time) > 1.0:
            self._initialized = True
            self._ema_pitch = pitch
            self._ema_roll = roll
            self._ema_lat_g = lat_g
            self._ema_lgt_g = lgt_g
            self._ema_vert_baseline = vert_g
            self._ema_vert_g = 0.0
            self._last_time = now_time
            return MotionCompensationState(lat_g=lat_g, lgt_g=lgt_g, vert_g=0.0)

        dt = min(max(now_time - self._last_time, 1e-4), 0.2)
        self._last_time = now_time

        # 1. Stabilise Horizon: track smoothed road slope, measure high-pass chassis pitch/roll delta
        alpha_h = 1.0 - exp(-dt / max(cfg.horizon_filter_time, 0.02))
        self._ema_pitch += alpha_h * (pitch - self._ema_pitch)
        self._ema_roll += alpha_h * (roll - self._ema_roll)
        dpitch = pitch - self._ema_pitch
        droll = roll - self._ema_roll

        # Convert angular pitch delta to screen pixels using cockpit vertical FOV
        # Nose-down (dpitch < 0) with stabilised horizon -> dashboard drops DOWN on screen (+dy)
        # Nose-up (dpitch > 0) -> dashboard rises UP on screen (-dy)
        focal_px = (screen_height * 0.5) / max(tan(radians(cfg.cockpit_vfov * 0.5)), 0.1)
        horizon_dy = -dpitch * focal_px * cfg.horizon_pitch_gain * cfg.pitch_trim
        # The lag acts along the world vertical; the screen is rolled with the car (camber, banking)
        horizon_dx = horizon_dy * sin(roll) * cfg.side_trim
        horizon_roll_deg = -degrees(droll) * cfg.horizon_roll_gain

        # 2. Optional G-force Head Physics spring-filtered sway / heave / lean
        alpha_g = 1.0 - exp(-dt / max(cfg.gforce_filter_time, 0.01))
        self._ema_lat_g += alpha_g * (lat_g - self._ema_lat_g)
        self._ema_lgt_g += alpha_g * (lgt_g - self._ema_lgt_g)
        # High-pass vertical G so sustained hills/gravity don't bias vertical heave
        alpha_base = 1.0 - exp(-dt / HEAVE_BASELINE_TIME)
        self._ema_vert_baseline += alpha_base * (vert_g - self._ema_vert_baseline)
        vert_bump_g = vert_g - self._ema_vert_baseline
        self._ema_vert_g += alpha_g * (vert_bump_g - self._ema_vert_g)

        dx_px = horizon_dx - self._ema_lat_g * cfg.gforce_sway_x
        dy_px = horizon_dy - self._ema_lgt_g * cfg.gforce_pitch_y - self._ema_vert_g * cfg.gforce_heave_y
        roll_deg = horizon_roll_deg + self._ema_lat_g * cfg.gforce_roll_deg
        zoom_scale = 1.0 + self._ema_lgt_g * cfg.gforce_zoom

        # Clamp to safe bounds so crashes/spins never fling overlay off-screen
        max_s = cfg.max_shift_px
        dx_px = max(min(dx_px, max_s), -max_s)
        dy_px = max(min(dy_px, max_s), -max_s)
        max_r = cfg.max_roll_deg
        roll_deg = max(min(roll_deg, max_r), -max_r)
        zoom_scale = max(min(zoom_scale, 1.12), 0.90)
        persp_xy = max(min(horizon_dy, max_s), -max_s) * cfg.side_trim / (focal_px * focal_px)

        return MotionCompensationState(
            dx_px=dx_px,
            dy_px=dy_px,
            roll_deg=roll_deg,
            zoom_scale=zoom_scale,
            persp_xy=persp_xy,
            dpitch_deg=degrees(dpitch),
            droll_deg=degrees(droll),
            lat_g=self._ema_lat_g,
            lgt_g=self._ema_lgt_g,
            vert_g=self._ema_vert_g,
        )


def compute_monitor_aspect(quad_px: Sequence[Tuple[float, float]]) -> float:
    """Estimate physical monitor aspect ratio (width / height) from 4 quad corners (TL, TR, BR, BL)."""
    if len(quad_px) != 4:
        return 16.0 / 9.0
    tl, tr, br, bl = quad_px
    top_w = hypot(tr[0] - tl[0], tr[1] - tl[1])
    bot_w = hypot(br[0] - bl[0], br[1] - bl[1])
    left_h = hypot(bl[0] - tl[0], bl[1] - tl[1])
    right_h = hypot(br[0] - tr[0], br[1] - tr[1])
    avg_w = (top_w + bot_w) * 0.5
    avg_h = (left_h + right_h) * 0.5
    if avg_h <= 1e-3:
        return 16.0 / 9.0
    return max(min(avg_w / avg_h, 5.0), 0.3)


@dataclass(frozen=True)
class QuadHomography:
    """Exact projective homography mapping unit square [0..1]^2 onto a 4-corner quad (TL, TR, BR, BL)."""

    a: float  # h00
    b: float  # h01
    c: float  # h02
    d: float  # h10
    e: float  # h11
    f: float  # h12
    g: float  # h20
    h: float  # h21

    def map_point(self, u: float, v: float) -> Tuple[float, float]:
        """Map normalized (u, v) monitor coordinates onto screen/local pixel (x, y)."""
        w = self.g * u + self.h * v + 1.0
        if abs(w) < 1e-9:
            w = 1e-9 if w >= 0.0 else -1e-9
        return (
            (self.a * u + self.b * v + self.c) / w,
            (self.d * u + self.e * v + self.f) / w,
        )

    def to_qt_matrix_args(self) -> Tuple[float, float, float, float, float, float, float, float, float]:
        """Return 9 arguments for Qt QTransform(m11, m12, m13, m21, m22, m23, m31, m32, m33)."""
        return (
            self.a, self.d, self.g,
            self.b, self.e, self.h,
            self.c, self.f, 1.0,
        )


def is_convex_quad(quad: Sequence[Tuple[float, float]]) -> bool:
    """Return True if 4 points (TL, TR, BR, BL) form a non-degenerate strictly convex quad."""
    if len(quad) != 4:
        return False
    signs = 0
    for i in range(4):
        x0, y0 = quad[i]
        x1, y1 = quad[(i + 1) % 4]
        x2, y2 = quad[(i + 2) % 4]
        cross = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
        if abs(cross) < 1e-6:
            return False
        s = 1 if cross > 0 else -1
        if signs == 0:
            signs = s
        elif signs != s:
            return False
    return True


def compute_quad_homography(quad: Sequence[Tuple[float, float]]) -> QuadHomography | None:
    """Compute exact closed-form projective homography from unit square [0..1]^2 to quad (TL, TR, BR, BL)."""
    if len(quad) != 4:
        return None
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = quad
    dx1 = x1 - x2
    dx2 = x3 - x2
    dx3 = x0 - x1 + x2 - x3
    dy1 = y1 - y2
    dy2 = y3 - y2
    dy3 = y0 - y1 + y2 - y3
    det = dx1 * dy2 - dx2 * dy1
    if abs(det) < 1e-9:
        return None
    g = (dx3 * dy2 - dx2 * dy3) / det
    h = (dx1 * dy3 - dx3 * dy1) / det
    a = x1 - x0 + g * x1
    b = x3 - x0 + h * x3
    c = x0
    d = y1 - y0 + g * y1
    e = y3 - y0 + h * y3
    f = y0
    return QuadHomography(a=a, b=b, c=c, d=d, e=e, f=f, g=g, h=h)


def local_to_camera_frame(
    x_left: float,
    y_up: float,
    z_rear: float,
    cam: RearCameraParams,
) -> Vec3:
    """Convert player-local coords (+X=left, +Y=up, +Z=rear) to rear-camera coords (+X=right on screen, +Y=up, +Z=depth)."""
    x_cam = -x_left if cam.mirror_horizontal else x_left
    y_cam = y_up
    z_cam = z_rear

    if cam.cam_pitch != 0.0:
        p = radians(cam.cam_pitch)
        cp, sp = cos(p), sin(p)
        y_rot = y_cam * cp - z_cam * sp
        z_rot = y_cam * sp + z_cam * cp
        y_cam, z_cam = y_rot, z_rot

    if cam.cam_yaw != 0.0:
        y = radians(cam.cam_yaw)
        cy, sy = cos(y), sin(y)
        x_rot = x_cam * cy - z_cam * sy
        z_rot = x_cam * sy + z_cam * cy
        x_cam, z_cam = x_rot, z_rot

    return x_cam, y_cam, z_cam


def project_to_monitor(
    x_cam: float,
    y_cam: float,
    z_cam: float,
    cam: RearCameraParams,
    monitor_aspect: float = 16.0 / 9.0,
    fov_margin: float = 0.08,
    extra_bottom_margin: float = 0.0,
) -> Tuple[float, float, bool]:
    """Project rear-camera 3D coordinates to normalized monitor (u, v) in [0..1].

    extra_bottom_margin keeps points below the monitor bottom "in view" so a marker
    drawn above them (chevron over a roof) can still show its visible part.
    """
    if z_cam <= 0.15:
        return 0.5, 0.5, False

    tan_half_h = tan(radians(max(cam.cam_hfov, 10.0) * 0.5))
    if cam.cam_vfov > 0.0:
        tan_half_v = tan(radians(max(cam.cam_vfov, 5.0) * 0.5))
    else:
        tan_half_v = tan_half_h / max(monitor_aspect, 0.2)

    u = 0.5 + (x_cam / (z_cam * tan_half_h)) * 0.5
    v = 0.5 - (y_cam / (z_cam * tan_half_v)) * 0.5 + cam.horizon_offset
    in_fov = (-fov_margin <= u <= 1.0 + fov_margin) and (
        -fov_margin <= v <= 1.0 + fov_margin + max(extra_bottom_margin, 0.0)
    )
    return u, v, in_fov


def is_faster_vehicle_class(
    opp_class: str,
    opp_laptime: float,
    plr_class: str,
    plr_laptime: float,
    pace_ratio: float = 0.04,
) -> bool:
    """Determine whether opponent belongs to a faster class than the player."""
    if not opp_class or not plr_class or opp_class == plr_class:
        return False
    if opp_laptime > 10.0 and plr_laptime > 10.0 and abs(opp_laptime - plr_laptime) > 0.5:
        return opp_laptime < plr_laptime * (1.0 - pace_ratio)
    # Fallback to WEC class hierarchy before valid estimated lap times settle
    opp_tier = CLASS_SPEED_TIER.get(opp_class)
    plr_tier = CLASS_SPEED_TIER.get(plr_class)
    if opp_tier is not None and plr_tier is not None:
        return opp_tier < plr_tier
    return False


# ---------------------------------------------------------------------------
# Stateful multi-car Bosch CAS-M tracker
# ---------------------------------------------------------------------------

class RearRadarTracker:
    """Tracks rear vehicles in 3D, computes threats, hysteresis, overtake arrows & blind-spot state."""

    def __init__(self, config: RearRadarConfig | None = None) -> None:
        self.cfg = config or RearRadarConfig()
        self._slots: dict[int, _SlotFilterState] = {}
        self._last_player_time: float = -1.0
        self._blind_left_level: int = BLIND_NONE
        self._blind_left_dist: float = 0.0
        self._blind_left_cls: str = ""
        self._blind_left_hold_until: float = 0.0
        self._blind_right_level: int = BLIND_NONE
        self._blind_right_dist: float = 0.0
        self._blind_right_cls: str = ""
        self._blind_right_hold_until: float = 0.0
        self._side_flash_left_until: float = 0.0
        self._side_flash_right_until: float = 0.0

    def reset(self) -> None:
        """Clear all temporal filter states (e.g. session change or vehicle reset)."""
        self._slots.clear()
        self._last_player_time = -1.0
        self._blind_left_level = BLIND_NONE
        self._blind_left_dist = 0.0
        self._blind_left_cls = ""
        self._blind_left_hold_until = 0.0
        self._blind_right_level = BLIND_NONE
        self._blind_right_dist = 0.0
        self._blind_right_cls = ""
        self._blind_right_hold_until = 0.0
        self._side_flash_left_until = 0.0
        self._side_flash_right_until = 0.0

    def set_config(self, config: RearRadarConfig) -> None:
        """Update tunable configuration live."""
        self.cfg = config

    def update(
        self,
        player: VehicleSample,
        opponents: Iterable[VehicleSample],
        camera: RearCameraParams,
        monitor_aspect: float = 16.0 / 9.0,
        track_length: float = 0.0,
        now_time: float | None = None,
        marker_overhang_v: float = 0.0,
    ) -> RearRadarFrame:
        """Process one telemetry tick and return ranked targets + unified CAS-M3 side arrows.

        marker_overhang_v: how far (normalized monitor height) the drawn marker reaches
        above its roof pin. A car whose roof sits below the monitor bottom (e.g. player
        cresting a hill) stays tracked while part of its marker would still be on screen.
        """
        cfg = self.cfg
        now = player.elapsed_time if now_time is None else now_time

        # Detect session restart / time rewind
        if self._last_player_time > now + 1.0:
            self.reset()
        self._last_player_time = now

        plr_ori = player.ori_matrix if is_valid_orientation_matrix(player.ori_matrix) else IDENTITY_MAT3
        plr_pos = player.pos_xyz
        plr_vel_world = mat3_mul_vec(plr_ori, player.local_vel) if player.has_local_vel else (0.0, 0.0, 0.0)

        # Rear camera mount in world coordinates
        cam_off_world = mat3_mul_vec(plr_ori, (camera.cam_offset_x, camera.cam_offset_y, camera.cam_offset_z))
        cam_world = (
            plr_pos[0] + cam_off_world[0],
            plr_pos[1] + cam_off_world[1],
            plr_pos[2] + cam_off_world[2],
        )

        seen_slots: set[int] = set()
        candidates: list[TrackedTarget] = []
        rtg_candidates: list[RtgMarker] = []

        blind_left_level = BLIND_NONE
        blind_left_dist = 999.0
        blind_left_cls = ""
        blind_right_level = BLIND_NONE
        blind_right_dist = 999.0
        blind_right_cls = ""

        for opp in opponents:
            if opp.is_player or opp.in_pit == 2:
                continue
            if cfg.ignore_pit_lane_vehicles and player.in_pit == 0 and opp.in_pit == 1:
                continue

            slot_id = opp.slot_id
            seen_slots.add(slot_id)
            state = self._get_or_update_slot(slot_id, opp.driver_name, now, opp.pos_xyz)

            # RTG scale covers every car within the scale's time span, however far back it is
            # (3 s is 150-250 m at speed, well past the chevron detection range)
            if 0.0 <= opp.time_gap_behind <= cfg.rtg_scale_max + RTG_SNAP_JUMP:
                time_gap = self._smooth_rtg(state, opp.time_gap_behind, now)
                if time_gap <= cfg.rtg_scale_max:
                    rtg_candidates.append(RtgMarker(slot_id, opp.vehicle_class, time_gap))

            dt_slot = now - state.last_time

            opp_ori = opp.ori_matrix if is_valid_orientation_matrix(opp.ori_matrix) else IDENTITY_MAT3

            # Compute opponent world velocity (prefer true 3D mLocalVel; fallback to finite-diff)
            if opp.has_local_vel:
                opp_vel_world = mat3_mul_vec(opp_ori, opp.local_vel)
            elif dt_slot > 1e-4:
                opp_vel_world = (
                    (opp.pos_xyz[0] - state.last_pos[0]) / dt_slot,
                    (opp.pos_xyz[1] - state.last_pos[1]) / dt_slot,
                    (opp.pos_xyz[2] - state.last_pos[2]) / dt_slot,
                )
            else:
                opp_vel_world = (0.0, 0.0, 0.0)

            # 3D time extrapolation to player's exact elapsed time (handles opponent lower tick rate)
            dt_extrap = player.elapsed_time - opp.elapsed_time
            if dt_extrap < 0.0:
                dt_extrap = 0.0
            elif dt_extrap > cfg.max_extrapolation_dt:
                dt_extrap = cfg.max_extrapolation_dt

            opp_pos_extrap = (
                opp.pos_xyz[0] + opp_vel_world[0] * dt_extrap,
                opp.pos_xyz[1] + opp_vel_world[1] * dt_extrap,
                opp.pos_xyz[2] + opp_vel_world[2] * dt_extrap,
            )

            # CG-to-CG local coordinates for blind-spot / side-by-side overlap check
            dp_cg = (
                opp_pos_extrap[0] - plr_pos[0],
                opp_pos_extrap[1] - plr_pos[1],
                opp_pos_extrap[2] - plr_pos[2],
            )
            cg_left, cg_up, cg_rear = mat3_t_mul_vec(plr_ori, dp_cg)
            cg_screen_x = -cg_left if camera.mirror_horizontal else cg_left

            # Hairpin / parallel road ghost rejection via along-track distance
            is_faster = is_faster_vehicle_class(
                opp.vehicle_class,
                opp.estimated_laptime,
                player.vehicle_class,
                player.estimated_laptime,
                cfg.faster_class_pace_ratio,
            )
            max_dist = cfg.max_detection_distance_faster_class if is_faster else cfg.max_detection_distance

            if track_length > 100.0 and player.in_pit == 0 and opp.in_pit == 0:
                track_rel = abs(circular_position_relative(track_length, player.lap_distance, opp.lap_distance))
                if track_rel > max_dist * cfg.hairpin_track_distance_multiplier:
                    state.last_time = now
                    state.last_pos = opp.pos_xyz
                    continue

            # Check side-by-side blind-spot overlap zone (zero dead zone!)
            # Zone limits are body-to-body gaps: centre offsets minus the assumed car size.
            rear_gap = cg_rear - cfg.blind_spot_vehicle_length   # their nose behind my tail
            front_gap = -cg_rear - cfg.blind_spot_vehicle_length  # their tail ahead of my nose
            if front_gap <= cfg.blind_spot_ahead_gap and rear_gap <= cfg.blind_spot_behind_gap:
                abs_lat = abs(cg_screen_x)
                side_gap = abs_lat - cfg.blind_spot_vehicle_width  # negative = widths overlap
                if -cfg.blind_spot_max_side_overlap <= side_gap <= cfg.blind_spot_side_gap:
                    level = BLIND_CRITICAL if side_gap <= cfg.blind_spot_critical_side_gap else BLIND_NEARBY
                    if cg_screen_x < 0.0:
                        if level > blind_left_level or (level == blind_left_level and abs_lat < blind_left_dist):
                            blind_left_level = level
                            blind_left_dist = abs_lat
                            blind_left_cls = opp.vehicle_class
                    else:
                        if level > blind_right_level or (level == blind_right_level and abs_lat < blind_right_dist):
                            blind_right_level = level
                            blind_right_dist = abs_lat
                            blind_right_cls = opp.vehicle_class

                    # Entry alert: this car just joined my side (was not there, or was on the other side)
                    side_dir = OVERTAKE_LEFT if cg_screen_x < 0.0 else OVERTAKE_RIGHT
                    if state.side_last_dir != side_dir or (now - state.side_last_seen) > SIDE_ENTRY_REARM:
                        if side_dir == OVERTAKE_LEFT:
                            self._side_flash_left_until = now + cfg.side_entry_flash_time
                        else:
                            self._side_flash_right_until = now + cfg.side_entry_flash_time
                    state.side_last_dir = side_dir
                    state.side_last_seen = now

            # Physical bumper-to-bumper longitudinal distance (decoupled from optical camera depth!)
            bumper_dist = cg_rear - camera.bumper_distance_offset
            if bumper_dist < cfg.min_detection_distance or bumper_dist > max_dist:
                state.last_time = now
                state.last_pos = opp.pos_xyz
                continue

            # Optical target anchor point (visual CG/windshield center by default) in world space
            nose_offset_world = mat3_mul_vec(
                opp_ori,
                (0.0, camera.target_height_offset, -camera.opponent_half_length),
            )
            target_world = (
                opp_pos_extrap[0] + nose_offset_world[0],
                opp_pos_extrap[1] + nose_offset_world[1],
                opp_pos_extrap[2] + nose_offset_world[2],
            )
            dp_cam_world = (
                target_world[0] - cam_world[0],
                target_world[1] - cam_world[1],
                target_world[2] - cam_world[2],
            )
            rel_left, rel_up, rel_rear = mat3_t_mul_vec(plr_ori, dp_cam_world)

            # True 3D relative velocity vector in player-local frame (chassis-relative, unskewed by cam_yaw)
            v_rel_world = (
                opp_vel_world[0] - plr_vel_world[0],
                opp_vel_world[1] - plr_vel_world[1],
                opp_vel_world[2] - plr_vel_world[2],
            )
            v_left, v_up, v_rear = mat3_t_mul_vec(plr_ori, v_rel_world)

            # Rotating-frame Coriolis term (omega_player x r_cg) cancels road curvature & yaw sweeps
            wx, wy, wz = player.local_rot
            om_sign = cfg.omega_compensation_sign
            cross_x = (wy * cg_rear - wz * cg_up) * om_sign
            cross_y = (wz * cg_left - wx * cg_rear) * om_sign
            cross_z = (wx * cg_up - wy * cg_left) * om_sign

            v_left_corr = v_left - cross_x
            v_up_corr = v_up - cross_y
            v_rear_corr = v_rear - cross_z

            # Advance optical projection by latency lead (compensates shared-mem + Qt + DWM lag in fast corners)
            lead_s = cfg.projection_latency_lead
            if lead_s > 1e-4:
                proj_left = rel_left + v_left_corr * lead_s
                proj_up = rel_up + v_up_corr * lead_s
                proj_rear = max(rel_rear + v_rear_corr * lead_s, 0.25)
            else:
                proj_left, proj_up, proj_rear = rel_left, rel_up, rel_rear

            # Transform into virtual rear-mirror optical frame & project onto monitor
            x_cam, y_cam, z_cam = local_to_camera_frame(proj_left, proj_up, proj_rear, camera)
            u, v, in_fov = project_to_monitor(
                x_cam, y_cam, z_cam, camera, monitor_aspect, extra_bottom_margin=marker_overhang_v
            )
            if not in_fov:
                state.last_time = now
                state.last_pos = opp.pos_xyz
                continue

            raw_v_close = -v_rear_corr  # positive = closing toward player's rear bumper
            raw_v_lat = -v_left if camera.mirror_horizontal else v_left
            corr_v_lat = -v_left_corr if camera.mirror_horizontal else v_left_corr

            # Chassis-relative finite-difference lateral velocity (coordinate-convention immune)
            if state.has_x_cam and dt_slot > 1e-4:
                inst_fd_lat = (cg_screen_x - state.last_x_cam) / dt_slot
                inst_fd_lat = max(min(inst_fd_lat, 25.0), -25.0)
            else:
                inst_fd_lat = corr_v_lat

            # dt-aware EMA velocity smoothing (eliminates netcode jitter)
            if not state.vel_initialized or cfg.velocity_smoothing_tau <= 1e-4 or dt_slot <= 0.0:
                state.ema_v_close = raw_v_close
                state.ema_v_lat_raw = raw_v_lat
                state.ema_v_lat_corr = corr_v_lat
                state.ema_v_lat_fd = inst_fd_lat
                state.vel_initialized = True
                state.fd_initialized = state.has_x_cam
            else:
                alpha = 1.0 - exp(-min(dt_slot, 0.25) / cfg.velocity_smoothing_tau)
                state.ema_v_close += alpha * (raw_v_close - state.ema_v_close)
                state.ema_v_lat_raw += alpha * (raw_v_lat - state.ema_v_lat_raw)
                state.ema_v_lat_corr += alpha * (corr_v_lat - state.ema_v_lat_corr)
                if not state.fd_initialized:
                    state.ema_v_lat_fd = inst_fd_lat
                    state.fd_initialized = True
                else:
                    state.ema_v_lat_fd += alpha * (inst_fd_lat - state.ema_v_lat_fd)

            state.last_x_cam = cg_screen_x
            state.has_x_cam = True
            state.last_time = now
            state.last_pos = opp.pos_xyz

            v_close = state.ema_v_close
            if cfg.lateral_velocity_source == LAT_VEL_FINITE_DIFF:
                v_lat = state.ema_v_lat_fd
            elif cfg.lateral_velocity_source == LAT_VEL_RAW:
                v_lat = state.ema_v_lat_raw
            else:
                v_lat = state.ema_v_lat_corr

            ttc = (bumper_dist / v_close) if v_close >= cfg.min_closing_speed else float("inf")

            # Evaluate Bosch CAS-M threat state + hysteresis + diagnostic reasons
            threat, threat_reason = self._evaluate_threat(state, bumper_dist, v_close, ttc, is_faster, now)
            overtake_dir, x_pred, overtake_reason = self._evaluate_overtake(
                state, threat, cg_screen_x, bumper_dist, v_close, v_lat, ttc, is_faster, wy, now,
                player.speed,
            )

            # Composite urgency score (higher = more urgent)
            ttc_term = (10.0 / max(ttc, 0.25)) if isfinite(ttc) else 0.0
            dist_term = 25.0 / max(bumper_dist, 1.5)
            class_bonus = 1.35 if is_faster else 1.0
            threat_bonus = threat * 15.0
            urgency = (ttc_term + dist_term) * class_bonus + threat_bonus

            # Smooth proximity icon scale [0.65 .. 1.35]
            dist_frac = 1.0 - min(max(bumper_dist / max(max_dist, 1.0), 0.0), 1.0)
            prox_scale = 0.65 + 0.70 * (dist_frac * dist_frac)

            candidates.append(
                TrackedTarget(
                    slot_id=slot_id,
                    driver_name=opp.driver_name,
                    vehicle_class=opp.vehicle_class,
                    is_faster_class=is_faster,
                    distance=bumper_dist,
                    lateral_offset=cg_screen_x,
                    closing_speed=v_close,
                    lateral_speed=v_lat,
                    ttc=ttc,
                    u=u,
                    v=v,
                    display_v=v,
                    threat_level=threat,
                    overtake_dir=overtake_dir,
                    urgency=urgency,
                    proximity_scale=prox_scale,
                    is_yellow=opp.is_yellow,
                    time_gap=opp.time_gap_behind,
                    raw_lateral_speed=state.ema_v_lat_raw,
                    corr_lateral_speed=state.ema_v_lat_corr,
                    fd_lateral_speed=state.ema_v_lat_fd,
                    predicted_lateral=x_pred,
                    threat_reason=threat_reason,
                    overtake_reason=overtake_reason,
                )
            )

        # Prune stale slots no longer in session
        if len(self._slots) > len(seen_slots):
            for stale_id in tuple(self._slots):
                if stale_id not in seen_slots:
                    del self._slots[stale_id]

        # Track cars in their order behind the player: nearest first, cap to max_tracked_vehicles.
        # (Ranking by urgency let far fast-closing cars push the car right behind off the monitor.)
        candidates.sort(key=lambda t: t.distance)
        debug_targets = tuple(candidates[:5])
        top_targets = candidates[: cfg.max_tracked_vehicles]
        for rank, target in enumerate(candidates[:5]):
            target.rank = rank

        # De-conflict overlapping screen-space chevrons (nudge lower-priority chevrons slightly up)
        _deconflict_screen_positions(top_targets)

        # Apply brief anti-flicker hold to side-by-side blind-spot state
        if blind_left_level != BLIND_NONE:
            self._blind_left_level = blind_left_level
            self._blind_left_dist = blind_left_dist
            self._blind_left_cls = blind_left_cls
            self._blind_left_hold_until = now + cfg.blind_spot_hold_time
        elif self._blind_left_level != BLIND_NONE and now < self._blind_left_hold_until:
            blind_left_level = self._blind_left_level
            blind_left_dist = self._blind_left_dist
            blind_left_cls = self._blind_left_cls
        else:
            self._blind_left_level = BLIND_NONE
            self._blind_left_dist = 0.0
            self._blind_left_cls = ""

        if blind_right_level != BLIND_NONE:
            self._blind_right_level = blind_right_level
            self._blind_right_dist = blind_right_dist
            self._blind_right_cls = blind_right_cls
            self._blind_right_hold_until = now + cfg.blind_spot_hold_time
        elif self._blind_right_level != BLIND_NONE and now < self._blind_right_hold_until:
            blind_right_level = self._blind_right_level
            blind_right_dist = self._blind_right_dist
            blind_right_cls = self._blind_right_cls
        else:
            self._blind_right_level = BLIND_NONE
            self._blind_right_dist = 0.0
            self._blind_right_cls = ""

        # Pick primary overtake arrow & unified per-side CAS-M3 arrow states (supports 3-wide!)
        primary_overtake_dir = OVERTAKE_NONE
        primary_overtake_cls = ""
        primary_overtake_faster = False
        left_arrow_mode = SIDE_ARROW_NONE
        left_arrow_cls = ""
        right_arrow_mode = SIDE_ARROW_NONE
        right_arrow_cls = ""

        for target in top_targets:
            if target.overtake_dir == OVERTAKE_LEFT:
                if primary_overtake_dir == OVERTAKE_NONE:
                    primary_overtake_dir = OVERTAKE_LEFT
                    primary_overtake_cls = target.vehicle_class
                    primary_overtake_faster = target.is_faster_class
                if left_arrow_mode == SIDE_ARROW_NONE:
                    left_arrow_mode = SIDE_ARROW_OVERTAKE
                    left_arrow_cls = target.vehicle_class
            elif target.overtake_dir == OVERTAKE_RIGHT:
                if primary_overtake_dir == OVERTAKE_NONE:
                    primary_overtake_dir = OVERTAKE_RIGHT
                    primary_overtake_cls = target.vehicle_class
                    primary_overtake_faster = target.is_faster_class
                if right_arrow_mode == SIDE_ARROW_NONE:
                    right_arrow_mode = SIDE_ARROW_OVERTAKE
                    right_arrow_cls = target.vehicle_class

        # Car at my side: flash while it has just joined, then steady
        if blind_left_level != BLIND_NONE and left_arrow_mode == SIDE_ARROW_NONE:
            left_arrow_mode = (
                SIDE_ARROW_SIDE_FLASH if now < self._side_flash_left_until else SIDE_ARROW_SIDE_BY_SIDE
            )
            left_arrow_cls = blind_left_cls
        if blind_right_level != BLIND_NONE and right_arrow_mode == SIDE_ARROW_NONE:
            right_arrow_mode = (
                SIDE_ARROW_SIDE_FLASH if now < self._side_flash_right_until else SIDE_ARROW_SIDE_BY_SIDE
            )
            right_arrow_cls = blind_right_cls

        # Painter's algorithm order: furthest first, nearest car last (drawn on top)
        draw_ordered = tuple(reversed(top_targets))

        rtg_candidates.sort(key=lambda m: m.time_gap)

        return RearRadarFrame(
            targets=draw_ordered,
            rtg_markers=tuple(rtg_candidates[: cfg.rtg_max_vehicles]),
            blind_spot=BlindSpotState(
                left_level=blind_left_level,
                left_distance=blind_left_dist if blind_left_level else 0.0,
                left_class=blind_left_cls,
                right_level=blind_right_level,
                right_distance=blind_right_dist if blind_right_level else 0.0,
                right_class=blind_right_cls,
            ),
            side_arrows=SideArrowState(
                left_mode=left_arrow_mode,
                left_blind_level=blind_left_level,
                left_class=left_arrow_cls,
                right_mode=right_arrow_mode,
                right_blind_level=blind_right_level,
                right_class=right_arrow_cls,
            ),
            primary_overtake_dir=primary_overtake_dir,
            primary_overtake_class=primary_overtake_cls,
            primary_overtake_faster=primary_overtake_faster,
            debug_targets=debug_targets,
            player_yaw_rate=player.local_rot[1],
        )

    def _smooth_rtg(self, state: _SlotFilterState, raw_gap: float, now: float) -> float:
        """dt-aware EMA of the stepped (~5 Hz scoring) real time gap, snapping on jumps or re-entry."""
        tau = self.cfg.rtg_smoothing_time
        dt = now - state.rtg_time
        if (
            state.rtg_time < 0.0
            or tau <= 1e-4
            or dt < 0.0
            or dt > RTG_SNAP_ABSENT_TIME
            or abs(raw_gap - state.rtg_raw) > RTG_SNAP_JUMP
        ):
            state.ema_rtg = raw_gap
        else:
            state.ema_rtg += (1.0 - exp(-min(dt, 0.25) / tau)) * (raw_gap - state.ema_rtg)
        state.rtg_raw = raw_gap
        state.rtg_time = now
        return state.ema_rtg

    def _get_or_update_slot(
        self, slot_id: int, driver_name: str, now: float, pos: Vec3
    ) -> _SlotFilterState:
        """Fetch per-slot filter state, resetting if slot was reused or vehicle teleported."""
        state = self._slots.get(slot_id)
        if state is None:
            state = _SlotFilterState(driver_name, now, pos)
            self._slots[slot_id] = state
            return state

        jump = hypot(pos[0] - state.last_pos[0], pos[1] - state.last_pos[1], pos[2] - state.last_pos[2])
        if state.driver_name != driver_name or jump > self.cfg.teleport_reset_distance:
            state = _SlotFilterState(driver_name, now, pos)
            self._slots[slot_id] = state
        return state

    def _evaluate_threat(
        self,
        state: _SlotFilterState,
        dist: float,
        v_close: float,
        ttc: float,
        is_faster: bool,
        now: float,
    ) -> Tuple[int, str]:
        """Evaluate CAS-M threat level (Speed Delta km/h or Distance & TTC) with hysteresis."""
        cfg = self.cfg

        if cfg.threat_mode == THREAT_MODE_SPEED_DELTA:
            v_close_kph = v_close * 3.6
            caut_kph = cfg.caution_closing_speed_kph
            crit_kph = max(cfg.critical_closing_speed_kph, caut_kph)
            range_mult = cfg.faster_class_threat_distance_multiplier if is_faster else 1.0
            caut_max = cfg.caution_max_distance * range_mult
            crit_max = min(cfg.critical_max_distance * range_mult, caut_max)

            if v_close_kph >= crit_kph and dist <= crit_max:
                raw_threat = THREAT_CRITICAL
                reason = f"dv>={crit_kph:.0f}kph"
            elif v_close_kph >= caut_kph and dist <= caut_max:
                raw_threat = THREAT_CAUTION
                reason = f"dv>={caut_kph:.0f}kph" if v_close_kph < crit_kph else f"d>{crit_max:.0f}m"
            elif v_close_kph >= caut_kph:
                raw_threat = THREAT_SAFE
                reason = f"d>{caut_max:.0f}m"
            else:
                raw_threat = THREAT_SAFE
                reason = f"dv<{caut_kph:.0f}kph"

            prev = state.threat_level
            if raw_threat >= prev:
                state.threat_level = raw_threat
                if raw_threat > THREAT_SAFE:
                    state.threat_hold_until = now + cfg.hysteresis_hold_time
                return raw_threat, reason

            if now < state.threat_hold_until:
                return prev, f"hold({state.threat_hold_until - now:.2f}s)"

            drop_mult = max(1.0 - cfg.hysteresis_margin, 0.5)
            range_hyst = 1.0 + cfg.hysteresis_margin
            if prev == THREAT_CRITICAL and v_close_kph >= crit_kph * drop_mult and dist <= crit_max * range_hyst:
                return THREAT_CRITICAL, "hyst_crit"
            if prev == THREAT_CAUTION and v_close_kph >= caut_kph * drop_mult and dist <= caut_max * range_hyst:
                return THREAT_CAUTION, "hyst_caut"

            state.threat_level = raw_threat
            if raw_threat > THREAT_SAFE:
                state.threat_hold_until = now + cfg.hysteresis_hold_time
            return raw_threat, reason

        caution_ttc = cfg.faster_class_caution_ttc if is_faster else cfg.caution_ttc

        if dist <= cfg.danger_proximity_distance:
            raw_threat = THREAT_CRITICAL
            reason = f"prox<={cfg.danger_proximity_distance:.1f}m"
        elif ttc <= cfg.critical_ttc:
            raw_threat = THREAT_CRITICAL
            reason = f"ttc<={cfg.critical_ttc:.1f}s"
        elif dist <= cfg.critical_distance and v_close >= cfg.critical_min_closing_speed:
            raw_threat = THREAT_CRITICAL
            reason = f"d<={cfg.critical_distance:.0f}m&vc>={cfg.critical_min_closing_speed:.1f}"
        elif ttc <= caution_ttc:
            raw_threat = THREAT_CAUTION
            reason = f"ttc<={caution_ttc:.1f}s"
        elif dist <= cfg.caution_distance and v_close >= cfg.min_closing_speed:
            raw_threat = THREAT_CAUTION
            reason = f"d<={cfg.caution_distance:.0f}m&vc>={cfg.min_closing_speed:.1f}"
        elif dist <= cfg.caution_proximity_distance:
            raw_threat = THREAT_CAUTION
            reason = f"close<={cfg.caution_proximity_distance:.0f}m"
        else:
            raw_threat = THREAT_SAFE
            reason = "safe"

        prev = state.threat_level
        if raw_threat >= prev:
            state.threat_level = raw_threat
            if raw_threat > THREAT_SAFE:
                state.threat_hold_until = now + cfg.hysteresis_hold_time
            return raw_threat, reason

        # De-escalation requires hold timer expiry AND hysteresis margin clearance
        if now < state.threat_hold_until:
            return prev, f"hold({state.threat_hold_until - now:.2f}s)"

        m = 1.0 + cfg.hysteresis_margin
        if prev == THREAT_CRITICAL:
            still_crit = (
                dist <= cfg.danger_proximity_distance * m
                or ttc <= cfg.critical_ttc * m
                or (dist <= cfg.critical_distance * m and v_close >= cfg.critical_min_closing_speed * 0.7)
            )
            if still_crit:
                return THREAT_CRITICAL, "hyst_crit"
        elif prev == THREAT_CAUTION:
            still_caut = (
                ttc <= caution_ttc * m
                or (dist <= cfg.caution_distance * m and v_close >= cfg.min_closing_speed * 0.7)
                or dist <= cfg.caution_proximity_distance * m
            )
            if still_caut:
                return THREAT_CAUTION, "hyst_caut"

        state.threat_level = raw_threat
        if raw_threat > THREAT_SAFE:
            state.threat_hold_until = now + cfg.hysteresis_hold_time
        return raw_threat, reason

    def _evaluate_overtake(
        self,
        state: _SlotFilterState,
        threat: int,
        x_screen: float,
        z_dist: float,
        v_close: float,
        v_lat: float,
        ttc: float,
        is_faster: bool,
        player_yaw_rate: float,
        now: float,
        player_speed: float = 0.0,
    ) -> Tuple[int, float, str]:
        """Detect committed left/right overtake (including switcheroos) with closing speed & debounce."""
        cfg = self.cfg
        # Damp linear prediction horizon during tight turns so steering yaw doesn't overshoot x_pred
        abs_wy = abs(player_yaw_rate)
        yaw_damp = 1.0 + max(abs_wy - 0.20, 0.0) * 4.0
        t_pred = (min(ttc, cfg.overtake_prediction_time) / yaw_damp) if isfinite(ttc) else 0.0
        x_pred = x_screen + v_lat * t_pred

        raw_dir = OVERTAKE_NONE
        reason = "none"

        # Same/slower class: no predictive arrow, they alert once at my side (side monitor)
        if cfg.overtake_arrow_faster_class_only and not is_faster:
            state.overtake_dir = OVERTAKE_NONE
            state.overtake_pending_dir = OVERTAKE_NONE
            state.overtake_hold_until = 0.0
            return OVERTAKE_NONE, x_pred, "class:side_alert_only"

        # In Speed Delta mode, >= 10 km/h closing (Yellow) with short TTC can legitimately overtake
        threat_blocked = (
            cfg.threat_mode != THREAT_MODE_SPEED_DELTA
            and threat < THREAT_CRITICAL
            and not is_faster
        )

        max_dist = overtake_distance_limit(cfg, player_speed)
        if z_dist > max_dist:
            reason = f"d>{max_dist:.1f}m"
        elif abs(x_screen) > cfg.overtake_max_lateral_offset:
            reason = f"|x|>{cfg.overtake_max_lateral_offset:.1f}m"
        elif v_close < cfg.overtake_min_closing_speed:
            reason = f"vc<{cfg.overtake_min_closing_speed:.1f}"
        elif ttc > cfg.overtake_ttc:
            reason = f"ttc>{cfg.overtake_ttc:.1f}s"
        elif threat_blocked:
            reason = "not_crit"
        else:
            # Block retreating cars from triggering on the side they are leaving
            retreating_l = (z_dist > 5.5 and v_lat > 0.80) or (v_lat > 1.35)
            retreating_r = (z_dist > 5.5 and v_lat < -0.80) or (v_lat < -1.35)

            # Standard same-side commit OR decisive sweeping switcheroo across centerline
            std_left = (
                x_screen <= 0.35
                and not retreating_l
                and x_pred <= -cfg.overtake_lateral_threshold
                and (x_screen <= -cfg.overtake_min_offset or v_lat <= -cfg.overtake_lateral_speed)
            )
            sweep_left = (
                abs_wy <= 0.18
                and x_screen <= 1.35
                and v_lat <= -cfg.overtake_switcheroo_speed
                and x_pred <= -cfg.overtake_lateral_threshold
            )
            std_right = (
                x_screen >= -0.35
                and not retreating_r
                and x_pred >= cfg.overtake_lateral_threshold
                and (x_screen >= cfg.overtake_min_offset or v_lat >= cfg.overtake_lateral_speed)
            )
            sweep_right = (
                abs_wy <= 0.18
                and x_screen >= -1.35
                and v_lat >= cfg.overtake_switcheroo_speed
                and x_pred >= cfg.overtake_lateral_threshold
            )

            if std_left or sweep_left:
                raw_dir = OVERTAKE_LEFT
                reason = f"{'switch_L' if (sweep_left and not std_left) else 'commit_L'}(xp={x_pred:+.2f})"
            elif std_right or sweep_right:
                raw_dir = OVERTAKE_RIGHT
                reason = f"{'switch_R' if (sweep_right and not std_right) else 'commit_R'}(xp={x_pred:+.2f})"
            else:
                reason = f"center(x={x_screen:+.2f},xp={x_pred:+.2f})"

        # Immediately cancel stale latched arrow if car abandoned that side (prevents stuck switcheroo!)
        was_opposite = False
        if state.overtake_dir == OVERTAKE_RIGHT:
            abandoned_r = (
                raw_dir == OVERTAKE_LEFT
                or x_screen < -0.15
                or v_lat <= -cfg.overtake_switcheroo_speed
                or (v_lat <= -0.90 and x_pred < cfg.overtake_lateral_threshold * 0.5)
            )
            if abandoned_r:
                was_opposite = raw_dir == OVERTAKE_LEFT
                state.overtake_dir = OVERTAKE_NONE
                state.overtake_hold_until = 0.0
        elif state.overtake_dir == OVERTAKE_LEFT:
            abandoned_l = (
                raw_dir == OVERTAKE_RIGHT
                or x_screen > 0.15
                or v_lat >= cfg.overtake_switcheroo_speed
                or (v_lat >= 0.90 and x_pred > -cfg.overtake_lateral_threshold * 0.5)
            )
            if abandoned_l:
                was_opposite = raw_dir == OVERTAKE_RIGHT
                state.overtake_dir = OVERTAKE_NONE
                state.overtake_hold_until = 0.0

        # Debounce confirmation before firing a fresh overtake arrow (blocks 1-frame spikes)
        if raw_dir != OVERTAKE_NONE:
            if state.overtake_dir == raw_dir or cfg.overtake_confirm_time <= 1e-4:
                state.overtake_dir = raw_dir
                state.overtake_pending_dir = raw_dir
                state.overtake_hold_until = now + cfg.overtake_hold_time
                return raw_dir, x_pred, reason

            if state.overtake_pending_dir != raw_dir:
                state.overtake_pending_dir = raw_dir
                state.overtake_pending_since = now

            confirm_req = cfg.overtake_confirm_time * (0.6 if was_opposite else 1.0)
            elapsed_confirm = now - state.overtake_pending_since
            if elapsed_confirm >= confirm_req:
                state.overtake_dir = raw_dir
                state.overtake_hold_until = now + cfg.overtake_hold_time
                return raw_dir, x_pred, reason

            return OVERTAKE_NONE, x_pred, f"debounce({elapsed_confirm:.2f}/{confirm_req:.2f}s)"

        state.overtake_pending_dir = OVERTAKE_NONE
        if state.overtake_dir != OVERTAKE_NONE and now < state.overtake_hold_until:
            return state.overtake_dir, x_pred, f"hold({state.overtake_hold_until - now:.2f}s)"

        state.overtake_dir = OVERTAKE_NONE
        return OVERTAKE_NONE, x_pred, reason


# Speed band above overtake_slow_speed_kph over which the overtake distance ramps back to full
OVERTAKE_SLOW_BLEND_KPH = 20.0


def overtake_distance_limit(cfg: RearRadarConfig, player_speed: float) -> float:
    """Max bumper distance (m) at which a car behind may trigger the overtake arrow.

    Slow corner entries (heavy braking, turn-in) make cars behind look like they
    commit to a pass. At or below overtake_slow_speed_kph the arrow needs the car's
    nose near the rear bumper (danger_proximity_distance). The limit ramps back to
    overtake_max_distance over the next 20 km/h; faster speeds are unchanged.
    """
    full = cfg.overtake_max_distance
    slow = cfg.overtake_slow_speed_kph / 3.6
    if slow <= 0.0:
        return full
    near = min(cfg.danger_proximity_distance, full)
    if player_speed <= slow:
        return near
    blend_end = slow + OVERTAKE_SLOW_BLEND_KPH / 3.6
    if player_speed >= blend_end:
        return full
    return near + (full - near) * (player_speed - slow) / (blend_end - slow)


def _deconflict_screen_positions(targets_by_priority: list[TrackedTarget]) -> None:
    """Nudge lower-priority chevron bodies slightly upward if overlapping a higher-priority chevron."""
    for i in range(1, len(targets_by_priority)):
        curr = targets_by_priority[i]
        for j in range(i):
            higher = targets_by_priority[j]
            if abs(curr.u - higher.u) < 0.085 and abs(curr.display_v - higher.display_v) < 0.095:
                curr.display_v = max(0.14, higher.display_v - 0.11)


# ---------------------------------------------------------------------------
# Demo scenario generator (for calibration & offline visual tuning)
# ---------------------------------------------------------------------------

def generate_demo_frame(elapsed_sec: float, config: RearRadarConfig | None = None) -> RearRadarFrame:
    """Generate a smooth looping multiclass Bosch CAS-M demo scenario for calibration/preview."""
    phase = elapsed_sec % 12.0

    # Car 1: Hypercar rapidly closing from 65m -> 7m and pulling LEFT to overtake (0..8s),
    # then entering LEFT blind-spot overlap (8..11s).
    targets: list[TrackedTarget] = []
    blind_left = BLIND_NONE
    blind_right = BLIND_NONE
    blind_left_cls = ""
    blind_right_cls = ""

    if phase < 8.5:
        p = phase / 8.5
        dist1 = 62.0 - 55.0 * p
        v_close1 = 18.0 + 6.0 * p
        ttc1 = dist1 / v_close1
        lat1 = -0.3 - 2.2 * max(0.0, (p - 0.45) / 0.55)
        u1 = 0.50 + lat1 * 0.09
        v1 = 0.52 + 0.06 * p
        if ttc1 <= 1.5 or dist1 <= 10.0:
            threat1 = THREAT_CRITICAL
        elif ttc1 <= 4.0 or dist1 <= 22.0:
            threat1 = THREAT_CAUTION
        else:
            threat1 = THREAT_SAFE
        overtake1 = OVERTAKE_LEFT if (threat1 == THREAT_CRITICAL and lat1 <= -0.95) else OVERTAKE_NONE
        targets.append(
            TrackedTarget(
                slot_id=1,
                driver_name="Demo Hypercar",
                vehicle_class="Hypercar",
                is_faster_class=True,
                distance=dist1,
                lateral_offset=lat1,
                closing_speed=v_close1,
                lateral_speed=-1.6 if p > 0.45 else -0.1,
                ttc=ttc1,
                u=u1,
                v=v1,
                display_v=v1,
                threat_level=threat1,
                overtake_dir=overtake1,
                urgency=80.0,
                rank=0,
                proximity_scale=0.72 + 0.58 * p,
                time_gap=dist1 / 62.0,
            )
        )
    elif phase < 11.0:
        blind_left = BLIND_CRITICAL if phase < 10.0 else BLIND_NEARBY
        blind_left_cls = "Hypercar"

    # Car 2: LMP2 approaching center-right in Yellow caution zone
    sway = sin(phase * 0.9) * 0.7
    dist2 = 28.0 - 6.0 * sin(phase * 0.5)
    v_close2 = 8.5
    ttc2 = dist2 / v_close2
    targets.append(
        TrackedTarget(
            slot_id=2,
            driver_name="Demo LMP2",
            vehicle_class="LMP2",
            is_faster_class=True,
            distance=dist2,
            lateral_offset=1.4 + sway,
            closing_speed=v_close2,
            lateral_speed=0.4,
            ttc=ttc2,
            u=0.63 + sway * 0.05,
            v=0.50,
            display_v=0.50,
            threat_level=THREAT_CAUTION,
            overtake_dir=OVERTAKE_NONE,
            urgency=40.0,
            rank=1,
            proximity_scale=0.92,
            time_gap=dist2 / 58.0,
        )
    )

    # Car 3: Same-class GT3 cruising further back (Green safe)
    dist3 = 52.0 + 4.0 * cos(phase * 0.6)
    targets.append(
        TrackedTarget(
            slot_id=3,
            driver_name="Demo GT3",
            vehicle_class="GT3",
            is_faster_class=False,
            distance=dist3,
            lateral_offset=-1.2,
            closing_speed=0.8,
            lateral_speed=0.0,
            ttc=dist3 / 0.8,
            u=0.41,
            v=0.47,
            display_v=0.47,
            threat_level=THREAT_SAFE,
            overtake_dir=OVERTAKE_NONE,
            urgency=12.0,
            rank=2,
            proximity_scale=0.72,
            time_gap=dist3 / 55.0,
        )
    )

    if 4.0 <= phase <= 7.0:
        blind_right = BLIND_NEARBY
        blind_right_cls = "GT3"

    max_cap = config.max_tracked_vehicles if config else 3
    targets.sort(key=lambda t: t.distance)
    targets = targets[:max_cap]
    for rank, t in enumerate(targets):
        t.rank = rank
    _deconflict_screen_positions(targets)

    primary_dir = OVERTAKE_NONE
    primary_cls = ""
    primary_faster = False
    left_mode = SIDE_ARROW_NONE
    left_cls = ""
    right_mode = SIDE_ARROW_NONE
    right_cls = ""
    for t in targets:
        if t.overtake_dir == OVERTAKE_LEFT:
            if primary_dir == OVERTAKE_NONE:
                primary_dir = OVERTAKE_LEFT
                primary_cls = t.vehicle_class
                primary_faster = t.is_faster_class
            left_mode = SIDE_ARROW_OVERTAKE
            left_cls = t.vehicle_class
        elif t.overtake_dir == OVERTAKE_RIGHT:
            if primary_dir == OVERTAKE_NONE:
                primary_dir = OVERTAKE_RIGHT
                primary_cls = t.vehicle_class
                primary_faster = t.is_faster_class
            right_mode = SIDE_ARROW_OVERTAKE
            right_cls = t.vehicle_class

    if blind_left != BLIND_NONE and left_mode == SIDE_ARROW_NONE:
        left_mode = SIDE_ARROW_SIDE_BY_SIDE
        left_cls = blind_left_cls
    if blind_right != BLIND_NONE and right_mode == SIDE_ARROW_NONE:
        right_mode = SIDE_ARROW_SIDE_BY_SIDE
        right_cls = blind_right_cls

    rtg_max = config.rtg_scale_max if config else 3.0
    rtg_markers = sorted(
        (RtgMarker(t.slot_id, t.vehicle_class, t.time_gap) for t in targets if t.time_gap <= rtg_max),
        key=lambda m: m.time_gap,
    )

    return RearRadarFrame(
        targets=tuple(reversed(targets)),
        rtg_markers=tuple(rtg_markers),
        blind_spot=BlindSpotState(
            left_level=blind_left,
            left_distance=2.1 if blind_left else 0.0,
            left_class=blind_left_cls,
            right_level=blind_right,
            right_distance=3.4 if blind_right else 0.0,
            right_class=blind_right_cls,
        ),
        side_arrows=SideArrowState(
            left_mode=left_mode,
            left_blind_level=blind_left,
            left_class=left_cls,
            right_mode=right_mode,
            right_blind_level=blind_right,
            right_class=right_cls,
        ),
        primary_overtake_dir=primary_dir,
        primary_overtake_class=primary_cls,
        primary_overtake_faster=primary_faster,
        debug_targets=tuple(targets),
        player_yaw_rate=0.0,
    )
