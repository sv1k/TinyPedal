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
Rear-View Monitor Radar Widget (Bosch CAS-M style)

Features:
- Per-car profiles keyed by vehicle model (auto-hides on mirror-only cars)
- Exact 4-corner projective homography matching angled in-car cockpit monitors
- Hybrid renderer: 2x supersampled cached static scales + crisp homography-mapped vectors
- 3D world-to-camera projection with front-bumper anchoring & true 3D relative velocities
- Multiclass dual-channel color encoding (CAS-M threat fill + WEC class identity badge)
- Blind-spot side-by-side edge warnings (zero dead zone)
- Interactive 4-corner & optical calibration mode with live perspective grid & demo preview
"""

from __future__ import annotations

import logging
from math import isfinite, pi, sin
from time import monotonic
from typing import Any, Callable, Sequence, Tuple

from PySide2.QtCore import QBasicTimer, QPoint, QPointF, QRect, QRectF, Qt, Slot
from PySide2.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetrics,
    QGuiApplication,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QTransform,
)
from PySide2.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .. import api, minfo, overlay_signal, realtime_state
from ..constant import API, CONFIG
from ..formatter import format_module_name, random_color_class
from ..process.rear_radar import (
    BLIND_CRITICAL,
    BLIND_NEARBY,
    BLIND_NONE,
    COLOR_MODE_CLASS_FILL,
    COLOR_MODE_PURE_THREAT,
    OVERTAKE_LEFT,
    OVERTAKE_NONE,
    OVERTAKE_RIGHT,
    THREAT_CAUTION,
    THREAT_CRITICAL,
    THREAT_SAFE,
    QuadHomography,
    RearCameraParams,
    RearRadarConfig,
    RearRadarFrame,
    RearRadarTracker,
    TrackedTarget,
    VehicleSample,
    compute_monitor_aspect,
    compute_quad_homography,
    generate_demo_frame,
    is_convex_quad,
    local_to_camera_frame,
    project_to_monitor,
)
from ..setting.default_rear_radar import DEFAULT_QUAD, new_rear_radar_profile
from ._base import Overlay, config_widget, disable_widget, reload_widget

logger = logging.getLogger(__name__)

CORNER_LABELS = ("TL", "TR", "BR", "BL")
QUAD_PADDING_PX = 18
HANDLE_RADIUS_PX = 10
HANDLE_HIT_RADIUS_PX = 18


def _event_pos(event) -> QPointF:
    """PySide2 / PySide6 safe local mouse position."""
    if hasattr(event, "position"):
        return event.position()
    return QPointF(event.pos())


def _event_global_pos(event) -> QPoint:
    """PySide2 / PySide6 safe global mouse position."""
    if hasattr(event, "globalPosition"):
        return event.globalPosition().toPoint()
    return event.globalPos()


def _exec_menu(menu: QMenu, global_pos: QPoint):
    """PySide2 / PySide6 safe context menu exec."""
    if hasattr(menu, "exec"):
        return menu.exec(global_pos)
    return menu.exec_(global_pos)


def _find_screen(screen_name: str = ""):
    """Find matching QScreen by name, falling back to primary screen."""
    screens = QGuiApplication.screens()
    if screen_name:
        for scr in screens:
            if scr.name() == screen_name:
                return scr
    primary = QGuiApplication.primaryScreen()
    if primary is not None:
        return primary
    return screens[0] if screens else None


def _normalized_to_screen_quad(
    norm_quad: Sequence[Sequence[float]], screen_geom: QRect
) -> list[Tuple[float, float]]:
    """Convert normalized [0..1] quad points to global screen pixel coordinates."""
    sx = float(screen_geom.x())
    sy = float(screen_geom.y())
    sw = max(float(screen_geom.width()), 1.0)
    sh = max(float(screen_geom.height()), 1.0)
    return [(sx + pt[0] * sw, sy + pt[1] * sh) for pt in norm_quad]


def _screen_to_normalized_quad(
    screen_quad: Sequence[Tuple[float, float]], screen_geom: QRect
) -> list[list[float]]:
    """Convert global screen pixel coordinates back to normalized [0..1] quad points."""
    sx = float(screen_geom.x())
    sy = float(screen_geom.y())
    sw = max(float(screen_geom.width()), 1.0)
    sh = max(float(screen_geom.height()), 1.0)
    return [
        [round((px - sx) / sw, 5), round((py - sy) / sh, 5)]
        for px, py in screen_quad
    ]


class CalibrationPanel(QWidget):
    """Floating compact calibration panel placed outside the monitor quad."""

    def __init__(
        self,
        model_name: str,
        profile: dict[str, Any],
        available_models: Sequence[str],
        demo_enabled: bool,
        on_change: Callable[[dict[str, Any], bool], None],
        on_copy_from: Callable[[str], None],
        on_reset_quad: Callable[[], None],
        on_save: Callable[[str], None],
        on_cancel: Callable[[], None],
    ) -> None:
        super().__init__(None)
        self.setWindowTitle("Rear Radar Calibration")
        self.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        self.setWindowFlag(Qt.Tool, True)
        self.setAttribute(Qt.WA_DeleteOnClose, False)

        self._profile = profile
        self._on_change = on_change
        self._on_save = on_save
        self._on_cancel = on_cancel
        self._updating = False

        self.setStyleSheet(
            "QWidget { background-color: #1E1F24; color: #EAECEF; font-size: 12px; }"
            "QLineEdit, QDoubleSpinBox, QComboBox { background-color: #2B2D35; border: 1px solid #454856; padding: 2px 4px; }"
            "QPushButton { background-color: #343746; border: 1px solid #52566A; padding: 4px 10px; border-radius: 3px; }"
            "QPushButton:hover { background-color: #44485B; }"
            "QPushButton#saveBtn { background-color: #1F7A3E; border-color: #2DA457; font-weight: bold; }"
            "QPushButton#saveBtn:hover { background-color: #27944C; }"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)

        title = QLabel("<b>Rear-View Monitor Calibration</b><br>"
                       "<span style='color:#9AA0B2;font-size:11px;'>"
                       "Drag corners (TL/TR/BR/BL) • Drag inside to move • "
                       "Arrows: 1px nudge (Shift: 10px) • Tab: next corner</span>")
        title.setWordWrap(True)
        layout.addWidget(title)

        grid = QGridLayout()
        grid.setSpacing(5)

        # Car model name
        grid.addWidget(QLabel("Car Model:"), 0, 0)
        self.edit_model = QLineEdit(model_name)
        self.edit_model.setPlaceholderText("Vehicle model name (auto-detected on track)")
        grid.addWidget(self.edit_model, 0, 1, 1, 3)

        # Enable & Demo toggles
        self.chk_enabled = QCheckBox("Enable for this car")
        self.chk_enabled.setChecked(bool(profile.get("enabled", True)))
        self.chk_enabled.toggled.connect(self._emit_change)
        grid.addWidget(self.chk_enabled, 1, 0, 1, 2)

        self.chk_demo = QCheckBox("Demo preview")
        self.chk_demo.setChecked(demo_enabled)
        self.chk_demo.toggled.connect(self._emit_change)
        grid.addWidget(self.chk_demo, 1, 2, 1, 2)

        # Target monitor screen
        grid.addWidget(QLabel("Screen:"), 2, 0)
        self.combo_screen = QComboBox()
        current_screen = profile.get("screen_name", "")
        screens = QGuiApplication.screens()
        for idx, scr in enumerate(screens):
            geom = scr.geometry()
            self.combo_screen.addItem(
                f"{scr.name()} ({geom.width()}x{geom.height()})",
                scr.name(),
            )
            if scr.name() == current_screen:
                self.combo_screen.setCurrentIndex(idx)
        self.combo_screen.currentIndexChanged.connect(self._emit_change)
        grid.addWidget(self.combo_screen, 2, 1, 1, 3)

        # Optical camera spinboxes
        self._spinboxes: dict[str, QDoubleSpinBox] = {}
        fields = (
            ("cam_hfov", "Cam HFOV (°)", 20.0, 150.0, 1.0, 1),
            ("cam_vfov", "Cam VFOV (0=Auto)", 0.0, 120.0, 1.0, 1),
            ("cam_pitch", "Cam Pitch (°)", -30.0, 30.0, 0.5, 2),
            ("cam_yaw", "Cam Yaw (°)", -30.0, 30.0, 0.5, 2),
            ("horizon_offset", "Horizon Shift", -0.5, 0.5, 0.01, 3),
            ("corner_radius", "Bezel Radius", 0.0, 0.25, 0.01, 2),
            ("cam_offset_y", "Cam Height Y (m)", -1.0, 3.0, 0.05, 2),
            ("cam_offset_z", "Cam Rear Z (m)", -1.0, 5.0, 0.1, 2),
            ("target_height_offset", "Target Height (m)", -0.5, 2.5, 0.05, 2),
            ("opponent_half_length", "Car Half-Len (m)", 0.0, 4.0, 0.1, 2),
        )
        for idx, (key, label, lo, hi, step, dec) in enumerate(fields):
            row = 3 + idx // 2
            col = (idx % 2) * 2
            grid.addWidget(QLabel(label), row, col)
            spin = QDoubleSpinBox()
            spin.setRange(lo, hi)
            spin.setSingleStep(step)
            spin.setDecimals(dec)
            spin.setValue(float(profile.get(key, 0.0)))
            spin.valueChanged.connect(self._emit_change)
            self._spinboxes[key] = spin
            grid.addWidget(spin, row, col + 1)

        # Copy optical settings from another car
        copy_row = 3 + (len(fields) + 1) // 2
        grid.addWidget(QLabel("Copy Cam From:"), copy_row, 0)
        self.combo_copy = QComboBox()
        self.combo_copy.addItem("-- Select calibrated car --", "")
        for other in sorted(available_models):
            if other != model_name:
                self.combo_copy.addItem(other, other)
        grid.addWidget(self.combo_copy, copy_row, 1, 1, 2)
        btn_copy = QPushButton("Copy")
        btn_copy.clicked.connect(lambda: on_copy_from(self.combo_copy.currentData() or ""))
        grid.addWidget(btn_copy, copy_row, 3)

        layout.addLayout(grid)

        # Bottom action buttons
        btn_row = QHBoxLayout()
        btn_reset = QPushButton("Reset Quad")
        btn_reset.clicked.connect(on_reset_quad)
        btn_cancel = QPushButton("Cancel (Esc)")
        btn_cancel.clicked.connect(on_cancel)
        btn_save = QPushButton("Save Profile (Enter)")
        btn_save.setObjectName("saveBtn")
        btn_save.clicked.connect(lambda: on_save(self.edit_model.text().strip()))

        btn_row.addWidget(btn_reset)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_save)
        layout.addLayout(btn_row)

        self.adjustSize()

    def sync_from_profile(self, profile: dict[str, Any]) -> None:
        """Refresh controls after copying camera settings from another car."""
        self._updating = True
        self._profile = profile
        self.chk_enabled.setChecked(bool(profile.get("enabled", True)))
        for key, spin in self._spinboxes.items():
            spin.setValue(float(profile.get(key, 0.0)))
        self._updating = False

    def _emit_change(self, *_args) -> None:
        if self._updating:
            return
        self._profile["enabled"] = self.chk_enabled.isChecked()
        screen_data = self.combo_screen.currentData()
        if isinstance(screen_data, str):
            self._profile["screen_name"] = screen_data
        for key, spin in self._spinboxes.items():
            self._profile[key] = float(spin.value())
        self._on_change(self._profile, self.chk_demo.isChecked())

    def keyPressEvent(self, event) -> None:
        if event.key() == Qt.Key_Escape:
            self._on_cancel()
            return
        if event.key() in (Qt.Key_Return, Qt.Key_Enter):
            self._on_save(self.edit_model.text().strip())
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:
        event.ignore()
        self._on_cancel()


class Realtime(Overlay):
    """Bosch CAS-M style rear-view monitor overlay widget."""

    def __init__(self, config, widget_name: str):
        super().__init__(config, widget_name)

        # Load tunable thresholds & colors from wcfg
        self._radar_cfg = RearRadarConfig.from_wcfg(self.wcfg)
        self._tracker = RearRadarTracker(self._radar_cfg)

        # Visual style config
        self._color_mode = str(self.wcfg["rear_radar_color_mode"])
        self._color_safe = QColor(self.wcfg["safe_color"])
        self._color_caution = QColor(self.wcfg["caution_color"])
        self._color_critical = QColor(self.wcfg["critical_color"])
        self._color_overtake = QColor(self.wcfg["overtake_arrow_color"])
        self._color_outline = QColor(self.wcfg["marker_outline_color"])
        self._color_scale = QColor(self.wcfg["scale_color"])
        self._color_scale_outline = QColor(self.wcfg["scale_outline_color"])
        self._color_blind_nearby = QColor(self.wcfg["blind_spot_nearby_color"])
        self._color_blind_critical = QColor(self.wcfg["blind_spot_critical_color"])
        self._color_cal_grid = QColor(self.wcfg["calibration_grid_color"])
        self._color_cal_bg = QColor(self.wcfg["calibration_background_color"])

        self._outline_width = max(float(self.wcfg["marker_outline_width"]), 0.5)
        self._marker_scale = max(float(self.wcfg["marker_scale"]), 0.25)
        self._overtake_scale = max(float(self.wcfg["overtake_arrow_scale"]), 0.25)
        self._secondary_opacity = min(max(float(self.wcfg["secondary_target_opacity"]), 0.15), 1.0)
        self._flash_enabled = bool(self.wcfg["enable_critical_flash"])
        self._flash_freq = max(float(self.wcfg["critical_flash_frequency"]), 0.5)

        self._font_scale = self.config_font(
            self.wcfg["font_name"],
            self.wcfg["font_size"],
            self.wcfg["font_weight"],
        )
        self._font_badge = self.config_font(
            self.wcfg["font_name"],
            max(int(self.wcfg["font_size"] * 0.85), 8),
            self.wcfg["font_weight"],
        )

        # Active car model & profile state
        self._current_model: str = ""
        self._active_profile: dict[str, Any] | None = None
        self._active_camera: RearCameraParams = RearCameraParams(
            mirror_horizontal=self._radar_cfg.mirror_horizontal
        )
        self._screen_geom: QRect = QRect(0, 0, 1920, 1080)
        self._local_quad: list[Tuple[float, float]] = []
        self._homography: QuadHomography | None = None
        self._monitor_aspect: float = 16.0 / 9.0
        self._clip_path: QPainterPath = QPainterPath()

        # Cached 2x supersampled static scale pixmap
        self._scale_pixmap: QPixmap | None = None
        self._scale_cache_key: Tuple | None = None

        # Runtime frame state
        self._frame: RearRadarFrame = RearRadarFrame()
        self._visible_for_car: bool = False
        self._demo_start_time: float = monotonic()
        self._last_resets: int = -1

        # Calibration mode state
        self._calibrating: bool = False
        self._cal_timer = QBasicTimer()
        self._cal_model: str = ""
        self._cal_profile: dict[str, Any] | None = None
        self._cal_quad_screen: list[Tuple[float, float]] = []
        self._cal_selected_corner: int = 0
        self._cal_drag_corner: int = -1
        self._cal_drag_whole: bool = False
        self._cal_drag_last: QPointF = QPointF()
        self._cal_demo_override: bool = False
        self._cal_panel: CalibrationPanel | None = None
        self._cal_saved_parent_transparent: bool | None = None

        # Initial minimal size until a car profile loads
        self.resize(1, 1)
        self.setMouseTracking(True)

    # ------------------------------------------------------------------
    # Lifecycle overrides
    # ------------------------------------------------------------------

    def start(self):
        """Start widget and connect calibration signal."""
        super().start()
        overlay_signal.rear_radar_calibrate.connect(self._on_calibrate_signal)
        self._refresh_car_profile(force=True)
        if self.wcfg["enable_demo_preview"] and self._active_profile is not None:
            self._cal_timer.start(self._update_interval, self)

    def stop(self):
        """Cleanly exit calibration mode, stop timers, disconnect signals, and close."""
        self._cal_timer.stop()
        if self._calibrating:
            self._exit_calibration(save=False)
        if self._cal_panel is not None:
            self._cal_panel.hide()
            self._cal_panel.deleteLater()
            self._cal_panel = None
        try:
            overlay_signal.rear_radar_calibrate.disconnect(self._on_calibrate_signal)
        except (RuntimeError, TypeError):
            pass
        super().stop()

    def setVisible(self, visible: bool):
        """Prevent TinyPedal auto-hide from hiding the widget while actively calibrating."""
        if self._calibrating:
            super().setVisible(True)
            return
        if not visible:
            super().setVisible(False)
            return
        # Only show in normal driving mode if current car has an enabled profile
        super().setVisible(self._visible_for_car)

    def post_update(self):
        """Clear targets when leaving track."""
        self._frame = RearRadarFrame()
        self._tracker.reset()
        if not self._calibrating:
            self.update()

    # ------------------------------------------------------------------
    # Update timer loop
    # ------------------------------------------------------------------

    def timerEvent(self, event):
        """Update car profile, 3D rear targets, and repaint."""
        if event.timerId() == self._cal_timer.timerId():
            if self._calibrating:
                self._update_calibration_frame()
                self.update()
            elif self.wcfg["enable_demo_preview"] and self._visible_for_car:
                self._frame = generate_demo_frame(monotonic() - self._demo_start_time, self._radar_cfg)
                self.update()
            return

        # Standard telemetry timer tick
        if self._calibrating:
            self._update_calibration_frame()
            self.update()
            return

        self._refresh_car_profile(force=False)
        if not self._visible_for_car or self._homography is None:
            return

        # Reset temporal filters if player reset vehicle or switched sessions
        resets = realtime_state.resets
        if self._last_resets != resets:
            self._last_resets = resets
            self._tracker.reset()

        if self.wcfg["enable_demo_preview"]:
            self._frame = generate_demo_frame(monotonic() - self._demo_start_time, self._radar_cfg)
            self.update()
            return

        # Hide cleanly while parked in garage stall (unless demo preview or calibration active)
        if api.read.vehicle.in_garage():
            if self._frame.targets or self._frame.blind_spot.left_level or self._frame.blind_spot.right_level:
                self._frame = RearRadarFrame()
                self.update()
            return

        self._frame = self._sample_and_track()
        self.update()

    def _update_calibration_frame(self) -> None:
        """Compute live or demo targets during calibration mode."""
        if self._cal_demo_override:
            self._frame = generate_demo_frame(monotonic() - self._demo_start_time, self._radar_cfg)
        elif realtime_state.active:
            self._frame = self._sample_and_track()
        else:
            self._frame = RearRadarFrame()

    def _sample_and_track(self) -> RearRadarFrame:
        """Read 3D vehicle telemetry directly from TinyPedal API and run tracker."""
        veh_read = api.read.vehicle
        tim_read = api.read.timing
        lap_read = api.read.lap
        veh_total = veh_read.total_vehicles()
        if veh_total <= 0:
            return RearRadarFrame()

        plr_idx = veh_read.player_index()
        if plr_idx < 0 or plr_idx >= veh_total:
            return RearRadarFrame()

        is_acc = api.name == API.NAME_ACC
        track_length = lap_read.track_length()

        plr_vel = (
            veh_read.velocity_lateral(),
            veh_read.velocity_vertical(),
            veh_read.velocity_longitudinal(),
        )
        player = VehicleSample(
            slot_id=veh_read.slot_id(),
            driver_name=veh_read.driver_name(),
            vehicle_class=veh_read.class_name(),
            is_player=True,
            in_pit=veh_read.in_paddock(),
            elapsed_time=tim_read.elapsed(),
            pos_xyz=veh_read.position_xyz(),
            ori_matrix=veh_read.orientation_matrix(),
            local_vel=plr_vel,
            speed=veh_read.speed(),
            lap_distance=lap_read.distance(),
            estimated_laptime=tim_read.estimated_laptime(),
            is_yellow=False,
            has_local_vel=not is_acc,
        )

        opponents: list[VehicleSample] = []
        active_dataset = minfo.vehicles.activeDataSet
        dataset_len = len(active_dataset)

        for idx in range(veh_total):
            if idx == plr_idx:
                continue
            in_pit = veh_read.in_paddock(idx)
            if in_pit == 2:
                continue
            speed = veh_read.speed(idx)
            # Reuse cached metadata from minfo.vehicles when aligned to avoid extra string decoding
            if idx < dataset_len and not active_dataset[idx].isPlayer:
                cached = active_dataset[idx]
                driver_name = cached.driverName or veh_read.driver_name(idx)
                veh_class = cached.vehicleClass or veh_read.class_name(idx)
                est_lap = cached.estimatedLapTime
                is_yellow = cached.isYellow
            else:
                driver_name = veh_read.driver_name(idx)
                veh_class = veh_read.class_name(idx)
                est_lap = tim_read.estimated_laptime(idx)
                is_yellow = speed < 8.0 and in_pit != 2

            opp_vel = (
                (0.0, 0.0, 0.0)
                if is_acc
                else (
                    veh_read.velocity_lateral(idx),
                    veh_read.velocity_vertical(idx),
                    veh_read.velocity_longitudinal(idx),
                )
            )
            opponents.append(
                VehicleSample(
                    slot_id=veh_read.slot_id(idx),
                    driver_name=driver_name,
                    vehicle_class=veh_class,
                    is_player=False,
                    in_pit=in_pit,
                    elapsed_time=tim_read.elapsed(idx),
                    pos_xyz=veh_read.position_xyz(idx),
                    ori_matrix=veh_read.orientation_matrix(idx),
                    local_vel=opp_vel,
                    speed=speed,
                    lap_distance=lap_read.distance(idx),
                    estimated_laptime=est_lap,
                    is_yellow=is_yellow,
                    has_local_vel=not is_acc,
                )
            )

        return self._tracker.update(
            player=player,
            opponents=opponents,
            camera=self._active_camera,
            monitor_aspect=self._monitor_aspect,
            track_length=track_length,
            now_time=monotonic(),
        )

    # ------------------------------------------------------------------
    # Per-car profile & geometry management
    # ------------------------------------------------------------------

    def _detect_vehicle_model(self) -> str:
        """Read current vehicle model name cleanly (empty if not in session)."""
        try:
            model = api.read.vehicle.vehicle_model()
            return model.strip() if isinstance(model, str) else ""
        except Exception:
            return ""

    def _refresh_car_profile(self, force: bool = False) -> None:
        """Switch active profile whenever the player's car model changes."""
        model = self._detect_vehicle_model()
        if not force and model == self._current_model:
            return

        self._current_model = model
        self._tracker.reset()

        profiles = self.cfg.user.rear_radar_profiles
        profile = profiles.get(model) if model else None

        # Offline demo preview fallback: pick first enabled profile if user explicitly enabled demo preview
        if profile is None and self.wcfg["enable_demo_preview"] and profiles:
            for candidate in profiles.values():
                if candidate.get("enabled", False):
                    profile = candidate
                    break

        if profile is None or not profile.get("enabled", False):
            self._active_profile = None
            self._homography = None
            self._visible_for_car = False
            self._frame = RearRadarFrame()
            self.setVisible(False)
            return

        self._active_profile = profile
        self._visible_for_car = True
        self._apply_profile_geometry(profile, full_screen=False)

        should_show = not (self.cfg.overlay["auto_hide"] and not realtime_state.active) or self.wcfg["enable_demo_preview"]
        self.setVisible(should_show)
        self.update()

    def _apply_profile_geometry(self, profile: dict[str, Any], full_screen: bool) -> None:
        """Position/size the widget and recompute quad homography & cached static scales."""
        screen = _find_screen(profile.get("screen_name", ""))
        if screen is None:
            return
        self._screen_geom = screen.geometry()
        screen_quad = _normalized_to_screen_quad(profile.get("quad", DEFAULT_QUAD), self._screen_geom)
        self._apply_screen_quad(profile, screen_quad, full_screen)

    def _apply_screen_quad(
        self,
        profile: dict[str, Any],
        screen_quad: Sequence[Tuple[float, float]],
        full_screen: bool,
    ) -> None:
        """Compute widget geometry, local quad, homography, clip path, and aspect ratio."""
        self._active_camera = RearCameraParams.from_profile(
            profile, mirror_horizontal=self._radar_cfg.mirror_horizontal
        )

        if full_screen:
            if self._combined_mode and self.parent() is not None:
                win_w = self.parent().width()
                win_h = self.parent().height()
                win_x, win_y = self._screen_geom.x(), self._screen_geom.y()
                self.move(0, 0)
                self.resize(win_w, win_h)
            else:
                win_x = self._screen_geom.x()
                win_y = self._screen_geom.y()
                win_w = self._screen_geom.width()
                win_h = self._screen_geom.height()
                self.move(win_x, win_y)
                self.resize(win_w, win_h)
        else:
            xs = [p[0] for p in screen_quad]
            ys = [p[1] for p in screen_quad]
            min_x = int(min(xs)) - QUAD_PADDING_PX
            min_y = int(min(ys)) - QUAD_PADDING_PX
            max_x = int(max(xs)) + QUAD_PADDING_PX + 1
            max_y = int(max(ys)) + QUAD_PADDING_PX + 1
            win_w = max(max_x - min_x, 32)
            win_h = max(max_y - min_y, 32)
            win_x, win_y = min_x, min_y

            if self._combined_mode and self.parent() is not None:
                # Combined mode coordinates are relative to the combined overlay origin
                origin = self._screen_geom.topLeft()
                self.move(win_x - origin.x(), win_y - origin.y())
                self.resize(win_w, win_h)
            else:
                self.move(win_x, win_y)
                self.resize(win_w, win_h)

        self._local_quad = [(px - win_x, py - win_y) for px, py in screen_quad]
        self._monitor_aspect = compute_monitor_aspect(self._local_quad)
        self._homography = compute_quad_homography(self._local_quad)
        self._clip_path = self._build_clip_path(
            self._local_quad, float(profile.get("corner_radius", 0.0))
        )
        self._rebuild_static_scales_if_needed(win_w, win_h)

    @staticmethod
    def _build_clip_path(local_quad: Sequence[Tuple[float, float]], corner_radius: float) -> QPainterPath:
        """Build bezel clip path for the 4-corner quad (supports optional subtle corner rounding)."""
        path = QPainterPath()
        if len(local_quad) != 4:
            return path
        r = min(max(corner_radius, 0.0), 0.25)
        if r <= 1e-4:
            poly = QPolygonF([QPointF(x, y) for x, y in local_quad])
            path.addPolygon(poly)
            path.closeSubpath()
            return path

        # Quadratic corner fillets along each edge in screen space
        pts = [QPointF(x, y) for x, y in local_quad]
        for i in range(4):
            p_prev = pts[(i - 1) % 4]
            p_curr = pts[i]
            p_next = pts[(i + 1) % 4]
            start = p_curr + (p_prev - p_curr) * r
            end = p_curr + (p_next - p_curr) * r
            if i == 0:
                path.moveTo(start)
            else:
                path.lineTo(start)
            path.quadTo(p_curr, end)
        path.closeSubpath()
        return path

    def _rebuild_static_scales_if_needed(self, width: int = 0, height: int = 0) -> None:
        """Pre-render 2x supersampled distance & TTC scales once per quad/config change."""
        if (
            self._homography is None
            or (not self.wcfg["show_distance_scale"] and not self.wcfg["show_ttc_scale"])
        ):
            self._scale_pixmap = None
            self._scale_cache_key = None
            return

        w = width if width > 2 else self.width()
        h = height if height > 2 else self.height()
        if w <= 2 or h <= 2:
            return

        key = (
            w,
            h,
            tuple((round(x, 1), round(y, 1)) for x, y in self._local_quad),
            bool(self.wcfg["show_distance_scale"]),
            float(self.wcfg["distance_scale_maximum"]),
            float(self.wcfg["distance_scale_step"]),
            bool(self.wcfg["show_ttc_scale"]),
            float(self.wcfg["ttc_scale_maximum"]),
            float(self.wcfg["ttc_scale_step"]),
        )
        if key == self._scale_cache_key and self._scale_pixmap is not None:
            return
        self._scale_cache_key = key

        # Render flat high-res (2x) scale sheet in normalized monitor space, then warp ONCE
        sheet_w = 1024
        sheet_h = max(int(round(sheet_w / max(self._monitor_aspect, 0.5))), 256)
        sheet = QPixmap(sheet_w, sheet_h)
        sheet.fill(Qt.transparent)

        sp = QPainter(sheet)
        sp.setRenderHint(QPainter.Antialiasing, True)
        sp.setRenderHint(QPainter.TextAntialiasing, True)

        scale_font = QFont(self._font_scale)
        scale_font.setPixelSize(max(int(sheet_h * 0.058), 18))
        sp.setFont(scale_font)
        fm = QFontMetrics(scale_font)

        top_y = sheet_h * 0.08
        bot_y = sheet_h * 0.90
        span_y = bot_y - top_y

        outline_pen = QPen(self._color_scale_outline, max(sheet_h * 0.008, 2.5), Qt.SolidLine, Qt.RoundCap)
        fg_pen = QPen(self._color_scale, max(sheet_h * 0.004, 1.5), Qt.SolidLine, Qt.RoundCap)

        def draw_outlined_text(x: float, y: float, text: str, align_right: bool = False) -> None:
            tw = fm.horizontalAdvance(text)
            tx = (x - tw) if align_right else x
            ty = y + fm.ascent() * 0.36
            txt_path = QPainterPath()
            txt_path.addText(tx, ty, scale_font, text)
            sp.setPen(QPen(self._color_scale_outline, max(sheet_h * 0.009, 2.8), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            sp.setBrush(Qt.NoBrush)
            sp.drawPath(txt_path)
            sp.setPen(Qt.NoPen)
            sp.setBrush(self._color_scale)
            sp.drawPath(txt_path)

        # Left scale: Distance (Meters: 0 at bottom -> max at top, matching real Bosch CAS-M)
        if self.wcfg["show_distance_scale"]:
            max_d = max(float(self.wcfg["distance_scale_maximum"]), 10.0)
            step_d = max(float(self.wcfg["distance_scale_step"]), 5.0)
            tick_x0 = sheet_w * 0.012
            tick_x1 = sheet_w * 0.032
            label_x = sheet_w * 0.042
            val = 0.0
            while val <= max_d + 1e-4:
                frac = val / max_d
                y = bot_y - frac * span_y
                sp.setPen(outline_pen)
                sp.drawLine(QPointF(tick_x0, y), QPointF(tick_x1, y))
                sp.setPen(fg_pen)
                sp.drawLine(QPointF(tick_x0, y), QPointF(tick_x1, y))
                draw_outlined_text(label_x, y, f"{int(round(val))}", align_right=False)
                val += step_d
            # Unit caption at bottom-left
            unit_font = QFont(scale_font)
            unit_font.setPixelSize(max(int(sheet_h * 0.044), 14))
            sp.setFont(unit_font)
            draw_outlined_text(tick_x0, sheet_h * 0.965, "m", align_right=False)
            sp.setFont(scale_font)

        # Right scale: TTC [s] (0 at bottom -> max at top)
        if self.wcfg["show_ttc_scale"]:
            max_t = max(float(self.wcfg["ttc_scale_maximum"]), 0.5)
            step_t = max(float(self.wcfg["ttc_scale_step"]), 0.25)
            tick_x1 = sheet_w * 0.988
            tick_x0 = sheet_w * 0.968
            label_x = sheet_w * 0.956
            val = 0.0
            while val <= max_t + 1e-4:
                frac = val / max_t
                y = bot_y - frac * span_y
                sp.setPen(outline_pen)
                sp.drawLine(QPointF(tick_x0, y), QPointF(tick_x1, y))
                sp.setPen(fg_pen)
                sp.drawLine(QPointF(tick_x0, y), QPointF(tick_x1, y))
                label = f"{val:.0f}" if abs(val - round(val)) < 1e-3 else f"{val:.1f}"
                draw_outlined_text(label_x, y, label, align_right=True)
                val += step_t
            unit_font = QFont(scale_font)
            unit_font.setPixelSize(max(int(sheet_h * 0.044), 14))
            sp.setFont(unit_font)
            draw_outlined_text(tick_x1, sheet_h * 0.965, "TTC[s]", align_right=True)

        sp.end()

        # Project the 2x flat sheet once into the widget's perspective quad
        warped = QPixmap(w, h)
        warped.fill(Qt.transparent)
        wp = QPainter(warped)
        wp.setRenderHint(QPainter.Antialiasing, True)
        wp.setRenderHint(QPainter.SmoothPixmapTransform, True)
        wp.setClipPath(self._clip_path)
        transform = QTransform.fromScale(1.0 / sheet_w, 1.0 / sheet_h) * QTransform(
            *self._homography.to_qt_matrix_args()
        )
        wp.setTransform(transform)
        wp.drawPixmap(0, 0, sheet)
        wp.end()

        self._scale_pixmap = warped

    # ------------------------------------------------------------------
    # Interactive Calibration Mode
    # ------------------------------------------------------------------

    @Slot(bool)  # type: ignore[operator]
    def _on_calibrate_signal(self, _toggle: bool = True) -> None:
        """Toggle interactive calibration mode (via global hotkey or profile editor)."""
        if self._calibrating:
            self._exit_calibration(save=False)
        else:
            self.enter_calibration()

    def enter_calibration(self, model_override: str = "") -> None:
        """Enter full-monitor interactive 4-corner & optical calibration mode."""
        if self._calibrating:
            if self._cal_panel is not None:
                self._cal_panel.raise_()
            return

        detected = model_override.strip() or self._detect_vehicle_model()
        if not detected:
            # Offline calibration: edit first existing profile or create a placeholder
            if self.cfg.user.rear_radar_profiles:
                detected = next(iter(self.cfg.user.rear_radar_profiles))
            else:
                detected = "New Vehicle Model"

        existing = self.cfg.user.rear_radar_profiles.get(detected)
        screen = _find_screen(existing.get("screen_name", "") if existing else "")
        screen_name = screen.name() if screen else ""

        self._calibrating = True
        self._cal_model = detected
        self._cal_profile = new_rear_radar_profile(screen_name=screen_name, source=existing)
        self._cal_selected_corner = 0
        self._cal_drag_corner = -1
        self._cal_drag_whole = False
        self._cal_demo_override = (not realtime_state.active) or bool(self.wcfg["enable_demo_preview"])

        # Make widget interactive (disable click-through)
        if self._combined_mode and self.parent() is not None:
            parent_win = self.parent()
            self._cal_saved_parent_transparent = bool(
                parent_win.windowFlags() & Qt.WindowTransparentForInput
            )
            parent_win.setWindowFlag(Qt.WindowTransparentForInput, False)
            parent_win.show()
        else:
            self.setWindowFlag(Qt.WindowTransparentForInput, False)

        # Expand to full monitor so corner handles never clip
        self._apply_profile_geometry(self._cal_profile, full_screen=True)
        self._cal_quad_screen = _normalized_to_screen_quad(
            self._cal_profile["quad"], self._screen_geom
        )

        self.show()
        self.raise_()
        self.activateWindow()
        self.setFocus(Qt.ActiveWindowFocusReason)

        # Open floating control panel outside the quad
        self._open_calibration_panel()
        self._cal_timer.start(self._update_interval, self)
        self.update()
        logger.info("REAR RADAR: entered calibration mode for '%s'", self._cal_model)

    def _open_calibration_panel(self) -> None:
        """Create & place the floating camera tuning panel away from the monitor quad."""
        if self._cal_panel is not None:
            self._cal_panel.hide()
            self._cal_panel.deleteLater()

        panel = CalibrationPanel(
            model_name=self._cal_model,
            profile=self._cal_profile,
            available_models=tuple(self.cfg.user.rear_radar_profiles.keys()),
            demo_enabled=self._cal_demo_override,
            on_change=self._on_panel_change,
            on_copy_from=self._on_panel_copy_from,
            on_reset_quad=self._on_panel_reset_quad,
            on_save=self._on_panel_save,
            on_cancel=lambda: self._exit_calibration(save=False),
        )
        # Position panel on the opposite side of the screen from the quad center
        cx = sum(p[0] for p in self._cal_quad_screen) * 0.25
        sg = self._screen_geom
        if cx > sg.x() + sg.width() * 0.5:
            px = sg.x() + 40
        else:
            px = sg.x() + sg.width() - panel.width() - 40
        py = sg.y() + 60
        panel.move(int(px), int(py))
        panel.show()
        panel.raise_()
        self._cal_panel = panel

    def _on_panel_change(self, profile: dict[str, Any], demo_enabled: bool) -> None:
        """Apply live camera/screen tweaks from calibration panel."""
        if not self._calibrating or self._cal_profile is None:
            return
        self._cal_demo_override = demo_enabled
        # If user switched target monitor, re-map quad onto new screen
        new_screen = _find_screen(profile.get("screen_name", ""))
        if new_screen is not None and new_screen.geometry() != self._screen_geom:
            self._apply_profile_geometry(profile, full_screen=True)
            self._cal_quad_screen = _normalized_to_screen_quad(profile["quad"], self._screen_geom)
        else:
            self._apply_screen_quad(profile, self._cal_quad_screen, full_screen=True)
        self.update()

    def _on_panel_copy_from(self, other_model: str) -> None:
        """Copy camera parameters (FOV/pitch/offsets) from another calibrated car."""
        if not self._calibrating or self._cal_profile is None or not other_model:
            return
        src = self.cfg.user.rear_radar_profiles.get(other_model)
        if src is None:
            return
        for key in (
            "cam_hfov", "cam_vfov", "cam_pitch", "cam_yaw",
            "cam_offset_x", "cam_offset_y", "cam_offset_z",
            "horizon_offset", "target_height_offset", "opponent_half_length", "corner_radius",
        ):
            if key in src:
                self._cal_profile[key] = float(src[key])
        if self._cal_panel is not None:
            self._cal_panel.sync_from_profile(self._cal_profile)
        self._apply_screen_quad(self._cal_profile, self._cal_quad_screen, full_screen=True)
        self.update()

    def _on_panel_reset_quad(self) -> None:
        """Reset quad corners back to default rectangle on current monitor."""
        if not self._calibrating or self._cal_profile is None:
            return
        self._cal_profile["quad"] = [[x, y] for x, y in DEFAULT_QUAD]
        self._cal_quad_screen = _normalized_to_screen_quad(
            self._cal_profile["quad"], self._screen_geom
        )
        self._apply_screen_quad(self._cal_profile, self._cal_quad_screen, full_screen=True)
        self.update()

    def _on_panel_save(self, model_name: str) -> None:
        """Persist calibrated profile under the given car model name."""
        if model_name:
            self._cal_model = model_name
        self._exit_calibration(save=True)

    def _exit_calibration(self, save: bool) -> None:
        """Exit calibration mode, optionally saving profile, and restore click-through."""
        if not self._calibrating:
            return

        if save and self._cal_profile is not None and self._cal_model:
            self._cal_profile["quad"] = _screen_to_normalized_quad(
                self._cal_quad_screen, self._screen_geom
            )
            self.cfg.user.rear_radar_profiles[self._cal_model] = new_rear_radar_profile(
                source=self._cal_profile
            )
            self.cfg.save(0, config_type=CONFIG.TYPE_REAR_RADAR)
            logger.info("REAR RADAR: saved profile for '%s'", self._cal_model)

        self._calibrating = False
        self._cal_drag_corner = -1
        self._cal_drag_whole = False

        if self._cal_panel is not None:
            self._cal_panel.hide()
            self._cal_panel.deleteLater()
            self._cal_panel = None

        if not self.wcfg["enable_demo_preview"]:
            self._cal_timer.stop()

        # Restore lock / click-through flags
        if self._combined_mode and self.parent() is not None:
            parent_win = self.parent()
            restore_trans = (
                self._cal_saved_parent_transparent
                if self._cal_saved_parent_transparent is not None
                else bool(self.cfg.overlay["fixed_position"])
            )
            parent_win.setWindowFlag(Qt.WindowTransparentForInput, restore_trans)
            parent_win.setHidden(self.cfg.overlay["auto_hide"] and not realtime_state.active)
            self._cal_saved_parent_transparent = None
        else:
            self.setWindowFlag(Qt.WindowTransparentForInput, bool(self.cfg.overlay["fixed_position"]))

        self._refresh_car_profile(force=True)
        self.update()

    # ------------------------------------------------------------------
    # Mouse & Keyboard events (Calibration + Unlocked drag)
    # ------------------------------------------------------------------

    def mousePressEvent(self, event):
        if self._calibrating:
            if event.button() != Qt.LeftButton:
                return
            self.activateWindow()
            self.setFocus(Qt.MouseFocusReason)
            pos = _event_pos(event)
            # Check corner handle hit first
            best_idx = -1
            best_dist_sq = HANDLE_HIT_RADIUS_PX * HANDLE_HIT_RADIUS_PX
            for idx, (lx, ly) in enumerate(self._local_quad):
                dx = pos.x() - lx
                dy = pos.y() - ly
                d2 = dx * dx + dy * dy
                if d2 <= best_dist_sq:
                    best_dist_sq = d2
                    best_idx = idx
            if best_idx >= 0:
                self._cal_selected_corner = best_idx
                self._cal_drag_corner = best_idx
                self._cal_drag_whole = False
                self.update()
                return
            # Otherwise check if inside quad to translate all 4 corners
            if self._clip_path.contains(pos):
                self._cal_drag_whole = True
                self._cal_drag_corner = -1
                self._cal_drag_last = pos
                return
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        if self._calibrating and self._cal_profile is not None:
            pos = _event_pos(event)
            origin_x = float(self._screen_geom.x())
            origin_y = float(self._screen_geom.y())

            if self._cal_drag_corner >= 0:
                candidate = list(self._cal_quad_screen)
                candidate[self._cal_drag_corner] = (origin_x + pos.x(), origin_y + pos.y())
                if is_convex_quad(candidate):
                    self._cal_quad_screen = candidate
                    self._apply_screen_quad(self._cal_profile, self._cal_quad_screen, full_screen=True)
                    self.update()
            elif self._cal_drag_whole:
                dx = pos.x() - self._cal_drag_last.x()
                dy = pos.y() - self._cal_drag_last.y()
                self._cal_drag_last = pos
                self._cal_quad_screen = [(px + dx, py + dy) for px, py in self._cal_quad_screen]
                self._apply_screen_quad(self._cal_profile, self._cal_quad_screen, full_screen=True)
                self.update()
            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if self._calibrating:
            self._cal_drag_corner = -1
            self._cal_drag_whole = False
            return

        # When unlocked in normal mode, dragging the widget translates the car's quad cleanly
        prev_x, prev_y = self.wcfg["position_x"], self.wcfg["position_y"]
        super().mouseReleaseEvent(event)
        if self._active_profile is not None and not self.cfg.overlay["fixed_position"]:
            screen_quad = _normalized_to_screen_quad(self._active_profile["quad"], self._screen_geom)
            xs = [p[0] for p in screen_quad]
            ys = [p[1] for p in screen_quad]
            old_bbox_x = int(min(xs)) - QUAD_PADDING_PX
            old_bbox_y = int(min(ys)) - QUAD_PADDING_PX
            new_bbox_x = self.x() + (self._screen_geom.x() if self._combined_mode else 0)
            new_bbox_y = self.y() + (self._screen_geom.y() if self._combined_mode else 0)
            dx = new_bbox_x - old_bbox_x
            dy = new_bbox_y - old_bbox_y
            if dx != 0 or dy != 0:
                shifted = [(px + dx, py + dy) for px, py in screen_quad]
                self._active_profile["quad"] = _screen_to_normalized_quad(shifted, self._screen_geom)
                self.cfg.save(0, config_type=CONFIG.TYPE_REAR_RADAR)
                self._apply_profile_geometry(self._active_profile, full_screen=False)
                self.update()
        self.wcfg["position_x"] = prev_x
        self.wcfg["position_y"] = prev_y

    def keyPressEvent(self, event):
        """Precision keyboard nudging & save/cancel during calibration mode."""
        if not self._calibrating or self._cal_profile is None:
            super().keyPressEvent(event)
            return

        key = event.key()
        if key == Qt.Key_Escape:
            self._exit_calibration(save=False)
            return
        if key in (Qt.Key_Return, Qt.Key_Enter):
            if self._cal_panel is not None:
                self._on_panel_save(self._cal_panel.edit_model.text().strip())
            else:
                self._exit_calibration(save=True)
            return
        if key == Qt.Key_Tab:
            self._cal_selected_corner = (self._cal_selected_corner + 1) % 4
            self.update()
            return

        step = 10.0 if (event.modifiers() & Qt.ShiftModifier) else 1.0
        dx, dy = 0.0, 0.0
        if key == Qt.Key_Left:
            dx = -step
        elif key == Qt.Key_Right:
            dx = step
        elif key == Qt.Key_Up:
            dy = -step
        elif key == Qt.Key_Down:
            dy = step
        else:
            super().keyPressEvent(event)
            return

        candidate = list(self._cal_quad_screen)
        px, py = candidate[self._cal_selected_corner]
        candidate[self._cal_selected_corner] = (px + dx, py + dy)
        if is_convex_quad(candidate):
            self._cal_quad_screen = candidate
            self._apply_screen_quad(self._cal_profile, self._cal_quad_screen, full_screen=True)
            self.update()

    def contextMenuEvent(self, event):
        """Right-click menu with quick access to calibration."""
        if self._calibrating:
            return
        menu = QMenu()
        title_act = menu.addAction(format_module_name(self.widget_name))
        font = title_act.font()
        font.setBold(True)
        title_act.setFont(font)
        menu.addSeparator()
        menu.addAction("Calibrate Rear Monitor")
        menu.addAction("Config")
        menu.addSeparator()
        menu.addAction("Reload")
        menu.addAction("Disable")

        selected = _exec_menu(menu, _event_global_pos(event))
        if not selected:
            return
        action = selected.text()
        if action == "Calibrate Rear Monitor":
            self.enter_calibration()
        elif action == "Config":
            config_widget(self.widget_name)
        elif action == "Reload":
            reload_widget(self.widget_name)
        elif action == "Disable":
            disable_widget(self.widget_name)

    # ------------------------------------------------------------------
    # Painting (Hybrid Homography Vector Renderer)
    # ------------------------------------------------------------------

    def paintEvent(self, event):
        if self._homography is None:
            return
        if not self._calibrating and not self._visible_for_car:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.TextAntialiasing, True)

        now = monotonic()
        flash_on = (
            not self._flash_enabled
            or sin(now * self._flash_freq * 2.0 * pi) >= -0.15
        )

        # 1. Clipped monitor interior
        painter.save()
        painter.setClipPath(self._clip_path)

        if self._calibrating:
            self._draw_calibration_grid(painter)

        # Cached 2x supersampled static distance & TTC scales
        if self._scale_pixmap is not None:
            painter.drawPixmap(0, 0, self._scale_pixmap)

        frame = self._frame

        # Dynamic distance & TTC scale pips
        if self.wcfg["show_scale_pips"] and frame.targets:
            self._draw_scale_pips(painter, frame.targets)

        # Blind-spot side-by-side edge warnings (left & right)
        if self.wcfg["show_blind_spot_indicator"]:
            self._draw_blind_spot(painter, frame, flash_on)

        # Tracked targets (already sorted back-to-front: #1 highest threat drawn last on top)
        for target in frame.targets:
            self._draw_target_marker(painter, target, flash_on)

        # Bold horizontal red directional overtake arrow for committed #1 threat
        if self.wcfg["show_overtake_arrow"] and frame.primary_overtake_dir != OVERTAKE_NONE:
            self._draw_overtake_arrow(
                painter,
                frame.primary_overtake_dir,
                frame.primary_overtake_class,
                flash_on,
            )

        painter.restore()

        # 2. Unclipped calibration handles & quad border
        if self._calibrating:
            self._draw_calibration_handles(painter)

    # ------------------------------------------------------------------
    # Vector shape helpers (projected through exact QuadHomography)
    # ------------------------------------------------------------------

    def _map_poly(self, uv_points: Sequence[Tuple[float, float]]) -> QPolygonF:
        """Project normalized (u, v) polygon vertices through exact homography H."""
        H = self._homography
        return QPolygonF([QPointF(*H.map_point(u, v)) for u, v in uv_points])

    def _map_pt(self, u: float, v: float) -> QPointF:
        return QPointF(*self._homography.map_point(u, v))

    def _class_style(self, class_name: str) -> Tuple[QColor, str]:
        """Resolve class color & short alias from TinyPedal's cfg.user.classes."""
        style = self.cfg.user.classes.get(class_name)
        if style is not None:
            return QColor(style["color"]), str(style["alias"])
        if class_name:
            return QColor(random_color_class(class_name)), class_name[:4].upper()
        return QColor("#0088FF"), ""

    def _threat_color(self, threat_level: int) -> QColor:
        if threat_level == THREAT_CRITICAL:
            return self._color_critical
        if threat_level == THREAT_CAUTION:
            return self._color_caution
        return self._color_safe

    def _draw_scale_pips(self, painter: QPainter, targets: Sequence[TrackedTarget]) -> None:
        """Draw live distance & TTC pips along left and right scales."""
        max_d = max(float(self.wcfg["distance_scale_maximum"]), 10.0)
        max_t = max(float(self.wcfg["ttc_scale_maximum"]), 0.5)
        top_v = 0.08
        bot_v = 0.90
        span_v = bot_v - top_v

        outline_pen = QPen(self._color_outline, max(self._outline_width * 0.7, 1.2))
        outline_pen.setJoinStyle(Qt.MiterJoin)

        for target in targets:
            is_primary = target.rank == 0
            alpha = 1.0 if is_primary else self._secondary_opacity
            fill = self._threat_color(target.threat_level)
            size_u = 0.017 if is_primary else 0.012
            size_v = size_u * self._monitor_aspect

            painter.save()
            painter.setOpacity(alpha)
            painter.setPen(outline_pen)
            painter.setBrush(QBrush(fill))

            # Left distance scale pip (right-pointing triangle/diamond)
            if self.wcfg["show_distance_scale"] and 0.0 <= target.distance <= max_d:
                frac = min(max(target.distance / max_d, 0.0), 1.0)
                v_pos = bot_v - frac * span_v
                u_base = 0.008
                pip = self._map_poly((
                    (u_base, v_pos - size_v * 0.75),
                    (u_base + size_u * 1.4, v_pos),
                    (u_base, v_pos + size_v * 0.75),
                ))
                painter.drawPolygon(pip)

            # Right TTC scale pip (left-pointing triangle)
            if self.wcfg["show_ttc_scale"] and isfinite(target.ttc) and 0.0 <= target.ttc <= max_t:
                frac = min(max(target.ttc / max_t, 0.0), 1.0)
                v_pos = bot_v - frac * span_v
                u_base = 0.992
                pip = self._map_poly((
                    (u_base, v_pos - size_v * 0.75),
                    (u_base - size_u * 1.4, v_pos),
                    (u_base, v_pos + size_v * 0.75),
                ))
                painter.drawPolygon(pip)

            painter.restore()

    def _draw_target_marker(self, painter: QPainter, target: TrackedTarget, flash_on: bool) -> None:
        """Draw Bosch CAS-M marker anchored to approaching car's projected headlights."""
        is_primary = target.rank == 0
        aspect = max(self._monitor_aspect, 0.5)
        s = self._marker_scale * target.proximity_scale * (1.0 if is_primary else 0.80)

        threat_col = self._threat_color(target.threat_level)
        class_col, class_alias = self._class_style(target.vehicle_class)

        if self._color_mode == COLOR_MODE_CLASS_FILL:
            fill_col = class_col
            border_col = threat_col if target.threat_level >= THREAT_CAUTION else self._color_outline
        else:
            fill_col = threat_col
            border_col = self._color_outline

        # Subtle urgency pulse on critical center threats
        opacity = 1.0 if is_primary else self._secondary_opacity
        if target.threat_level == THREAT_CRITICAL and target.overtake_dir == OVERTAKE_NONE and not flash_on:
            opacity *= 0.55

        painter.save()
        painter.setOpacity(opacity)

        pen_outline = QPen(border_col, self._outline_width, Qt.SolidLine, Qt.RoundCap, Qt.MiterJoin)

        u = target.u
        v_pin = target.v
        v_body = target.display_v

        # Diamond pin dimensions in normalized UV (aspect-corrected so diamond looks square)
        pin_u = 0.017 * s
        pin_v = pin_u * aspect

        # Determine pin fill (dual-channel: class color in Threat + Class Badge mode for faster/all classes)
        show_badge = (
            self.wcfg["show_class_badge"]
            and self._color_mode != COLOR_MODE_PURE_THREAT
            and (target.is_faster_class or not self.wcfg["show_class_tag_only_for_faster_class"])
        )
        pin_fill = class_col if (show_badge and self._color_mode != COLOR_MODE_CLASS_FILL) else fill_col

        if target.threat_level == THREAT_SAFE:
            # Green Safe state (matching reference image 1): crisp green diamond over car
            du = 0.036 * s
            dv = du * aspect
            vc = v_body - dv * 0.55
            diamond = self._map_poly((
                (u, vc - dv),
                (u + du, vc),
                (u, vc + dv),
                (u - du, vc),
            ))
            painter.setPen(pen_outline)
            painter.setBrush(QBrush(fill_col))
            painter.drawPolygon(diamond)

            if show_badge and self._color_mode != COLOR_MODE_CLASS_FILL:
                # Inner class-colored diamond accent
                idu = du * 0.42
                idv = dv * 0.42
                inner = self._map_poly((
                    (u, vc - idv),
                    (u + idu, vc),
                    (u, vc + idv),
                    (u - idu, vc),
                ))
                painter.setPen(QPen(self._color_outline, max(self._outline_width * 0.55, 1.0)))
                painter.setBrush(QBrush(class_col))
                painter.drawPolygon(inner)
                self._draw_class_tag(painter, u, vc - dv - 0.025, class_alias, class_col)

        else:
            # Caution (Yellow) & Critical (Red) Bosch CAS-M V-chevron + vertical stem + anchor diamond
            # Matches FIA Insights reference image 2 closely
            half_w = 0.088 * s
            tip_v = v_body - pin_v * 2.1
            stem_top = self._map_pt(u, tip_v)
            stem_bot = self._map_pt(u, v_pin - pin_v * 0.85)

            # Vertical stem connecting chevron tip down to headlight diamond pin
            painter.setPen(QPen(self._color_outline, max(self._outline_width * 1.15, 2.0), Qt.SolidLine, Qt.RoundCap))
            painter.drawLine(stem_top, stem_bot)

            # Bold V-chevron polygon (6 vertices)
            wing_drop = 0.082 * s * aspect
            wing_thick = 0.044 * s * aspect
            notch_drop = 0.032 * s * aspect
            chevron_uv = (
                (u, tip_v),                                     # bottom tip pointing at car
                (u + half_w, tip_v - wing_drop),                # outer right lower
                (u + half_w, tip_v - wing_drop - wing_thick),   # outer right upper
                (u, tip_v - wing_drop - wing_thick + notch_drop),  # top center V-notch
                (u - half_w, tip_v - wing_drop - wing_thick),   # outer left upper
                (u - half_w, tip_v - wing_drop),                # outer left lower
            )
            painter.setPen(pen_outline)
            painter.setBrush(QBrush(fill_col))
            painter.drawPolygon(self._map_poly(chevron_uv))

            # Anchor diamond pinned directly over headlights
            diamond_pin = self._map_poly((
                (u, v_pin - pin_v),
                (u + pin_u, v_pin),
                (u, v_pin + pin_v),
                (u - pin_u, v_pin),
            ))
            painter.setPen(QPen(self._color_outline, max(self._outline_width * 0.9, 1.5)))
            painter.setBrush(QBrush(pin_fill))
            painter.drawPolygon(diamond_pin)

            if show_badge and class_alias:
                top_v = tip_v - wing_drop - wing_thick
                self._draw_class_tag(painter, u, top_v - 0.022, class_alias, class_col)

        painter.restore()

    def _draw_class_tag(
        self, painter: QPainter, u: float, v: float, alias: str, class_col: QColor
    ) -> None:
        """Draw crisp compact multiclass badge (e.g. HY, LMP2) above a marker."""
        if not alias:
            return
        pt = self._map_pt(u, max(v, 0.07))
        painter.save()
        painter.setFont(self._font_badge)
        fm = QFontMetrics(self._font_badge)
        tw = fm.horizontalAdvance(alias)
        th = fm.height()
        pad_x = 5
        pad_y = 1
        rect = QRectF(
            pt.x() - tw * 0.5 - pad_x,
            pt.y() - th * 0.5 - pad_y,
            tw + pad_x * 2,
            th + pad_y * 2,
        )
        painter.setPen(QPen(self._color_outline, 1.4))
        painter.setBrush(QBrush(class_col))
        painter.drawRoundedRect(rect, 3.0, 3.0)
        # Contrast text (black on bright class colors, white on dark)
        luma = 0.299 * class_col.red() + 0.587 * class_col.green() + 0.114 * class_col.blue()
        painter.setPen(QColor("#000000") if luma > 155 else QColor("#FFFFFF"))
        painter.drawText(rect, Qt.AlignCenter, alias)
        painter.restore()

    def _draw_overtake_arrow(
        self,
        painter: QPainter,
        direction: int,
        class_name: str,
        flash_on: bool,
    ) -> None:
        """Draw bold horizontal directional red overtake arrow (matches reference image 4)."""
        if not flash_on and self._flash_enabled:
            return

        s = self._overtake_scale
        v_mid = 0.34
        half_shaft = 0.036 * s
        half_head = 0.115 * s
        head_len = 0.125 * s

        if direction == OVERTAKE_LEFT:
            tip_u = 0.075
            tail_u = min(0.075 + 0.42 * s, 0.56)
            neck_u = tip_u + head_len
            arrow_uv = (
                (tip_u, v_mid),
                (neck_u, v_mid - half_head),
                (neck_u, v_mid - half_shaft),
                (tail_u, v_mid - half_shaft),
                (tail_u, v_mid + half_shaft),
                (neck_u, v_mid + half_shaft),
                (neck_u, v_mid + half_head),
            )
        else:
            tip_u = 0.925
            tail_u = max(0.925 - 0.42 * s, 0.44)
            neck_u = tip_u - head_len
            arrow_uv = (
                (tip_u, v_mid),
                (neck_u, v_mid - half_head),
                (neck_u, v_mid - half_shaft),
                (tail_u, v_mid - half_shaft),
                (tail_u, v_mid + half_shaft),
                (neck_u, v_mid + half_shaft),
                (neck_u, v_mid + half_head),
            )

        painter.save()
        fill_col = self._color_overtake
        border_col = self._color_outline
        if self._color_mode == COLOR_MODE_CLASS_FILL and class_name:
            fill_col, _ = self._class_style(class_name)
            border_col = self._color_overtake

        pen = QPen(border_col, max(self._outline_width * 1.15, 2.0), Qt.SolidLine, Qt.RoundCap, Qt.MiterJoin)
        painter.setPen(pen)
        painter.setBrush(QBrush(fill_col))
        painter.drawPolygon(self._map_poly(arrow_uv))
        painter.restore()

    def _draw_blind_spot(self, painter: QPainter, frame: RearRadarFrame, flash_on: bool) -> None:
        """Draw left/right side-by-side blind-spot edge bars + corner blocks."""
        bs = frame.blind_spot
        if bs.left_level == BLIND_NONE and bs.right_level == BLIND_NONE:
            return

        painter.save()
        pen = QPen(self._color_outline, max(self._outline_width * 0.85, 1.5))

        for side, level in ((-1, bs.left_level), (1, bs.right_level)):
            if level == BLIND_NONE:
                continue
            is_crit = level == BLIND_CRITICAL
            if is_crit and self._flash_enabled and not flash_on:
                painter.setOpacity(0.45)
            else:
                painter.setOpacity(0.95)
            col = self._color_blind_critical if is_crit else self._color_blind_nearby
            painter.setPen(pen)
            painter.setBrush(QBrush(col))

            bar_w = 0.048 if is_crit else 0.036
            if side < 0:
                u0, u1 = 0.0, bar_w
                corner_u0, corner_u1 = 0.0, 0.085
            else:
                u0, u1 = 1.0 - bar_w, 1.0
                corner_u0, corner_u1 = 0.915, 1.0

            # Vertical edge warning bar
            bar_poly = self._map_poly((
                (u0, 0.14),
                (u1, 0.14),
                (u1, 0.86),
                (u0, 0.86),
            ))
            painter.drawPolygon(bar_poly)

            # Bottom corner warning block (like reference image 4)
            corner_poly = self._map_poly((
                (corner_u0, 0.84),
                (corner_u1, 0.84),
                (corner_u1, 1.0),
                (corner_u0, 1.0),
            ))
            painter.drawPolygon(corner_poly)

        painter.restore()

    # ------------------------------------------------------------------
    # Calibration Grid & Corner Handle Drawing
    # ------------------------------------------------------------------

    def _draw_calibration_grid(self, painter: QPainter) -> None:
        """Draw translucent bezel fill + live optical horizon & ground-plane perspective lines."""
        painter.save()
        painter.fillPath(self._clip_path, self._color_cal_bg)

        # Monitor center vertical & optical horizon lines
        grid_pen = QPen(self._color_cal_grid, 1.5, Qt.DashLine)
        painter.setPen(grid_pen)

        # Vertical centerline (u = 0.5)
        painter.drawLine(self._map_pt(0.5, 0.0), self._map_pt(0.5, 1.0))

        # True optical horizon line (projected at z=1000m, y=0)
        x_h, y_h, z_h = local_to_camera_frame(0.0, 0.0, 1000.0, self._active_camera)
        _uh, v_horizon, _in = project_to_monitor(
            x_h, y_h, z_h, self._active_camera, self._monitor_aspect, fov_margin=2.0
        )
        v_horizon = min(max(v_horizon, 0.02), 0.98)
        horizon_pen = QPen(QColor("#DDFFEE00"), 1.6, Qt.SolidLine)
        painter.setPen(horizon_pen)
        painter.drawLine(self._map_pt(0.0, v_horizon), self._map_pt(1.0, v_horizon))

        # Projected ground-plane distance reference lines (10m, 25m, 50m) at road level
        painter.setPen(QPen(self._color_cal_grid, 1.0, Qt.DotLine))
        road_y = -self._active_camera.cam_offset_y
        for dist_m in (10.0, 25.0, 50.0):
            xl, yl, zl = local_to_camera_frame(2.2, road_y, dist_m, self._active_camera)
            xr, yr, zr = local_to_camera_frame(-2.2, road_y, dist_m, self._active_camera)
            ul, vl, in_l = project_to_monitor(xl, yl, zl, self._active_camera, self._monitor_aspect, fov_margin=0.5)
            ur, vr, in_r = project_to_monitor(xr, yr, zr, self._active_camera, self._monitor_aspect, fov_margin=0.5)
            if in_l or in_r:
                painter.drawLine(self._map_pt(ul, vl), self._map_pt(ur, vr))

        painter.restore()

    def _draw_calibration_handles(self, painter: QPainter) -> None:
        """Draw crisp quad outline and 4 draggable corner handles (TL/TR/BR/BL)."""
        if len(self._local_quad) != 4:
            return
        painter.save()
        # Bright quad outline
        painter.setPen(QPen(QColor("#00E5FF"), 2.0, Qt.SolidLine))
        painter.setBrush(Qt.NoBrush)
        painter.drawPath(self._clip_path)

        # Corner handles
        painter.setFont(self._font_badge)
        for idx, (lx, ly) in enumerate(self._local_quad):
            is_sel = idx == self._cal_selected_corner
            fill = QColor("#FFCC00") if is_sel else QColor("#00E5FF")
            r = HANDLE_RADIUS_PX + (2 if is_sel else 0)
            pt = QPointF(lx, ly)

            # Outer ring + crosshair
            painter.setPen(QPen(QColor("#000000"), 2.5))
            painter.setBrush(QBrush(fill))
            painter.drawEllipse(pt, r, r)

            painter.setPen(QPen(QColor("#000000"), 1.5))
            painter.drawLine(QPointF(lx - r - 6, ly), QPointF(lx + r + 6, ly))
            painter.drawLine(QPointF(lx, ly - r - 6), QPointF(lx, ly + r + 6))

            # Corner label (TL, TR, BR, BL)
            lbl_x = lx - 28 if idx in (0, 3) else lx + 14
            lbl_y = ly - 14 if idx in (0, 1) else ly + 22
            painter.setPen(QColor("#FFFFFF"))
            painter.drawText(QPointF(lbl_x, lbl_y), CORNER_LABELS[idx])

        painter.restore()
