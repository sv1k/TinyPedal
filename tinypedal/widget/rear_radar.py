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

from collections import deque
import logging
from math import ceil, isfinite, pi, sin
import os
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
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QPlainTextEdit,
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
    MARKER_STYLE_CHEVRON,
    MARKER_STYLE_TRIANGLE,
    OVERTAKE_LEFT,
    OVERTAKE_NONE,
    OVERTAKE_RIGHT,
    SIDE_ARROW_NONE,
    SIDE_ARROW_OVERTAKE,
    SIDE_ARROW_SIDE_BY_SIDE,
    SIDE_ARROW_SIDE_FLASH,
    THREAT_CAUTION,
    THREAT_CRITICAL,
    THREAT_SAFE,
    CockpitMotionCompensator,
    MotionCompensationConfig,
    MotionCompensationState,
    QuadHomography,
    RearCameraParams,
    RearRadarConfig,
    RearRadarFrame,
    RearRadarTracker,
    TrackedTarget,
    VehicleSample,
    apply_lmu_mirror_compensation,
    apply_motion_to_quad,
    compute_monitor_aspect,
    compute_quad_homography,
    generate_demo_frame,
    is_convex_quad,
    local_to_camera_frame,
    project_to_monitor,
    read_lmu_mirror_settings,
    real_time_gap_behind,
)
from ..setting.default_rear_radar import DEFAULT_QUAD, new_rear_radar_profile
from ..userfile.rear_radar_log import RearRadarSessionRecorder, serialize_frame_record
from ._base import Overlay, config_widget, disable_widget, reload_widget

logger = logging.getLogger(__name__)

CORNER_LABELS = ("TL", "TR", "BR", "BL")
QUAD_PADDING_PX = 18
HANDLE_RADIUS_PX = 10
HANDLE_HIT_RADIUS_PX = 18
# While recording: auto screenshot at strong dash motion (for offline fitting of the motion model)
AUTO_MARK_SHIFT_PX = 12.0
AUTO_MARK_ROLL_DEG = 1.5
AUTO_MARK_INTERVAL = 2.0

# Scale geometry in normalized monitor v (0 = top, 1 = bottom): v = zero_v - value * v_per_unit.
# Measured from the in-game Bosch display of the McLaren 720S GT3 Evo, so overlay ticks
# and diamonds sit on the printed scale marks for any configured maximum or step.
DISTANCE_SCALE_ZERO_V = 0.850
DISTANCE_SCALE_V_PER_M = 0.00772
RTG_SCALE_ZERO_V = 0.855
RTG_SCALE_V_PER_S = 0.2266
SCALE_MIN_V = 0.02  # ticks/diamonds outside the monitor are not drawn
SCALE_MAX_V = 0.98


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
        on_toggle_debug: Callable[[], None],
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
            ("cam_offset_x", "Cam Offset X (m)", -1.5, 1.5, 0.05, 2),
            ("cam_offset_y", "Cam Height Y (m)", -1.0, 3.0, 0.05, 2),
            ("cam_offset_z", "Cam Optical Z (m)", -3.0, 5.0, 0.1, 2),
            ("target_height_offset", "Target Height (m)", -0.5, 2.5, 0.05, 2),
            ("opponent_half_length", "Opt Target Z (m)", 0.0, 4.0, 0.1, 2),
            ("bumper_distance_offset", "Bumper Clear (m)", 0.0, 6.0, 0.1, 2),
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
        btn_debug = QPushButton("Debug HUD")
        btn_debug.clicked.connect(on_toggle_debug)
        btn_cancel = QPushButton("Cancel (Esc)")
        btn_cancel.clicked.connect(on_cancel)
        btn_save = QPushButton("Save Profile (Enter)")
        btn_save.setObjectName("saveBtn")
        btn_save.clicked.connect(lambda: on_save(self.edit_model.text().strip()))

        btn_row.addWidget(btn_reset)
        btn_row.addWidget(btn_debug)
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


class RearRadarDebugWindow(QWidget):
    """Toggleable floating real-time diagnostics window for tuning triggers & motion compensation."""

    _THREAT_NAME = {THREAT_SAFE: "SAFE", THREAT_CAUTION: "CAUT", THREAT_CRITICAL: "CRIT"}
    _ARROW_NAME = {OVERTAKE_NONE: "NONE", OVERTAKE_LEFT: "LEFT", OVERTAKE_RIGHT: "RGHT"}
    _BLIND_NAME = {BLIND_NONE: "-", BLIND_NEARBY: "NEAR", BLIND_CRITICAL: "CRIT"}
    _SIDE_ARROW_NAME = {
        SIDE_ARROW_NONE: "-",
        SIDE_ARROW_SIDE_BY_SIDE: "SIDE",
        SIDE_ARROW_OVERTAKE: "OVRT",
        SIDE_ARROW_SIDE_FLASH: "FLSH",
    }

    def __init__(
        self,
        on_close: Callable[[], None],
        on_toggle_record: Callable[[], None],
        on_mark: Callable[[], None],
    ) -> None:
        super().__init__(None)
        self.setWindowTitle("Rear Radar — Live Diagnostics")
        self.setWindowFlag(Qt.WindowStaysOnTopHint, True)
        self.setWindowFlag(Qt.Tool, True)
        self.setAttribute(Qt.WA_DeleteOnClose, False)
        self.resize(880, 430)

        self._on_close = on_close
        self._frozen = False
        self._last_ui_refresh = 0.0
        self._event_log: deque[str] = deque(maxlen=40)
        self._last_slot_state: dict[int, Tuple[int, int]] = {}
        self._last_blind: Tuple[int, int] = (BLIND_NONE, BLIND_NONE)

        self.setStyleSheet(
            "QWidget { background-color: #14161B; color: #E2E6EE; font-family: Consolas, monospace; font-size: 11px; }"
            "QPlainTextEdit { background-color: #0D0F13; color: #D8DEE9; border: 1px solid #2D323E; padding: 4px; }"
            "QPushButton { background-color: #272B36; border: 1px solid #404656; padding: 3px 9px; border-radius: 3px; }"
            "QPushButton:hover { background-color: #363C4B; }"
            "QPushButton:checked { background-color: #8A4B16; border-color: #D4842E; }"
            "QPushButton#recBtnActive { background-color: #9A2222; border-color: #E04848; font-weight: bold; }"
            "QPushButton#markBtn { background-color: #1F5B8C; border-color: #3A8AD0; font-weight: bold; }"
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self.lbl_header = QLabel("Waiting for telemetry...")
        self.lbl_header.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.lbl_header)

        self.lbl_motion = QLabel("Motion: inactive")
        self.lbl_motion.setStyleSheet("color: #9BC4E2;")
        self.lbl_motion.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.lbl_motion)

        self.lbl_record = QLabel("Recorder: IDLE (use hotkey or button below)")
        self.lbl_record.setStyleSheet("color: #9AA0B2;")
        self.lbl_record.setTextInteractionFlags(Qt.TextSelectableByMouse)
        layout.addWidget(self.lbl_record)

        self.txt_targets = QPlainTextEdit()
        self.txt_targets.setReadOnly(True)
        self.txt_targets.setMaximumHeight(145)
        self.txt_targets.setLineWrapMode(QPlainTextEdit.NoWrap)
        layout.addWidget(self.txt_targets)

        lbl_log_title = QLabel("Trigger Event Log (CRIT / OVERTAKE / BLIND_SPOT / MARK):")
        lbl_log_title.setStyleSheet("color: #E0B85A; font-weight: bold;")
        layout.addWidget(lbl_log_title)

        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setLineWrapMode(QPlainTextEdit.NoWrap)
        layout.addWidget(self.txt_log)

        btn_row = QHBoxLayout()
        self.btn_record = QPushButton("● Start Record")
        self.btn_record.clicked.connect(on_toggle_record)

        self.btn_mark = QPushButton("MARK + Crop PNG")
        self.btn_mark.setObjectName("markBtn")
        self.btn_mark.clicked.connect(on_mark)

        self.btn_freeze = QPushButton("Freeze View")
        self.btn_freeze.setCheckable(True)
        self.btn_freeze.toggled.connect(self._toggle_freeze)

        btn_copy = QPushButton("Copy Log")
        btn_copy.clicked.connect(self._copy_log)

        btn_clear = QPushButton("Clear Log")
        btn_clear.clicked.connect(self._clear_log)

        btn_close = QPushButton("Hide")
        btn_close.clicked.connect(self._on_close)

        btn_row.addWidget(self.btn_record)
        btn_row.addWidget(self.btn_mark)
        btn_row.addWidget(self.btn_freeze)
        btn_row.addWidget(btn_copy)
        btn_row.addWidget(btn_clear)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_close)
        layout.addLayout(btn_row)

    def update_record_status(
        self, recording: bool, frames: int, marks: int, dropped: int, session_dir: str
    ) -> None:
        if recording:
            self.btn_record.setText("■ Stop Record")
            self.btn_record.setObjectName("recBtnActive")
            self.lbl_record.setStyleSheet("color: #FF6E6E; font-weight: bold;")
            drop_txt = f" | dropped={dropped}" if dropped else ""
            self.lbl_record.setText(
                f"REC ●  frames={frames}  marks={marks}{drop_txt}  ->  {session_dir}"
            )
        else:
            self.btn_record.setText("● Start Record")
            self.btn_record.setObjectName("")
            self.lbl_record.setStyleSheet("color: #9AA0B2;")
            if session_dir:
                self.lbl_record.setText(
                    f"Recorder: SAVED ({frames} frames, {marks} marks) -> {session_dir}"
                )
            else:
                self.lbl_record.setText("Recorder: IDLE (press Rear Radar Record or MARK hotkey)")
        self.btn_record.style().unpolish(self.btn_record)
        self.btn_record.style().polish(self.btn_record)

    def append_custom_event(self, text: str) -> None:
        self._event_log.appendleft(text)
        if not self._frozen and self.isVisible():
            self.txt_log.setPlainText("\n".join(self._event_log))

    def _toggle_freeze(self, checked: bool) -> None:
        self._frozen = checked
        self.btn_freeze.setText("Resume View" if checked else "Freeze View")

    def _copy_log(self) -> None:
        cb = QApplication.clipboard()
        if cb is not None:
            full_text = (
                f"{self.lbl_header.text()}\n{self.lbl_motion.text()}\n\n"
                f"{self.txt_targets.toPlainText()}\n\n"
                f"--- EVENT LOG ---\n{self.txt_log.toPlainText()}"
            )
            cb.setText(full_text)

    def _clear_log(self) -> None:
        self._event_log.clear()
        self.txt_log.clear()

    def push_frame(
        self,
        model_name: str,
        lat_vel_source: str,
        frame: RearRadarFrame,
        motion: MotionCompensationState,
        fps: float,
        sim_time: float,
        mirror_info: str = "",
    ) -> None:
        """Record any trigger transitions immediately and refresh UI at ~15Hz."""
        # Always detect critical / overtake / blind-spot trigger transitions (even between UI repaints)
        log_changed = False
        ts = f"{sim_time:7.2f}s"
        active_ids: set[int] = set()
        for t in frame.debug_targets:
            active_ids.add(t.slot_id)
            prev_threat, prev_arrow = self._last_slot_state.get(t.slot_id, (THREAT_SAFE, OVERTAKE_NONE))
            if (t.overtake_dir != OVERTAKE_NONE and t.overtake_dir != prev_arrow) or (
                t.threat_level == THREAT_CRITICAL and prev_threat < THREAT_CRITICAL
            ):
                kind = f"ARROW_{self._ARROW_NAME[t.overtake_dir]}" if t.overtake_dir != OVERTAKE_NONE else "CRITICAL"
                ttc_s = f"{t.ttc:4.2f}s" if isfinite(t.ttc) else " inf "
                entry = (
                    f"[{ts}] {kind:<10} slot={t.slot_id:<2} {t.vehicle_class[:4]:<4} "
                    f"d={t.distance:5.1f}m x={t.lateral_offset:+5.2f} vc={t.closing_speed:+5.1f} "
                    f"ttc={ttc_s} vlat(raw={t.raw_lateral_speed:+5.2f} cor={t.corr_lateral_speed:+5.2f} "
                    f"fd={t.fd_lateral_speed:+5.2f}) xp={t.predicted_lateral:+5.2f} "
                    f"wy={frame.player_yaw_rate:+.3f} | {t.threat_reason} / {t.overtake_reason}"
                )
                self._event_log.appendleft(entry)
                log_changed = True
            self._last_slot_state[t.slot_id] = (t.threat_level, t.overtake_dir)

        for old_id in tuple(self._last_slot_state):
            if old_id not in active_ids:
                del self._last_slot_state[old_id]

        bs = frame.blind_spot
        cur_blind = (bs.left_level, bs.right_level)
        if cur_blind != self._last_blind:
            if cur_blind[0] > self._last_blind[0]:
                self._event_log.appendleft(
                    f"[{ts}] BLIND_LEFT ({self._BLIND_NAME[cur_blind[0]]}) d_lat={bs.left_distance:.2f}m {bs.left_class}"
                )
                log_changed = True
            if cur_blind[1] > self._last_blind[1]:
                self._event_log.appendleft(
                    f"[{ts}] BLIND_RGHT ({self._BLIND_NAME[cur_blind[1]]}) d_lat={bs.right_distance:.2f}m {bs.right_class}"
                )
                log_changed = True
            self._last_blind = cur_blind

        if self._frozen or not self.isVisible():
            return

        now = monotonic()
        if not log_changed and (now - self._last_ui_refresh) < 0.065:
            return
        self._last_ui_refresh = now

        sa = frame.side_arrows
        mir_txt = f"  |  {mirror_info}" if mirror_info else ""
        self.lbl_header.setText(
            f"Car: {model_name or '<none>'}  |  LatVel: {lat_vel_source}{mir_txt}  |  "
            f"YawRate: {frame.player_yaw_rate:+.3f} rad/s  |  "
            f"Arrows L/R: {self._SIDE_ARROW_NAME[sa.left_mode]}/{self._SIDE_ARROW_NAME[sa.right_mode]}  |  "
            f"Blind L/R: {self._BLIND_NAME[bs.left_level]}/{self._BLIND_NAME[bs.right_level]}  |  "
            f"Rate: {fps:4.1f} Hz"
        )
        self.lbl_motion.setText(
            f"Motion: dx={motion.dx_px:+5.1f}px  dy={motion.dy_px:+5.1f}px  "
            f"roll={motion.roll_deg:+5.2f}°  zoom={motion.zoom_scale:.3f}  |  "
            f"Δpitch={motion.dpitch_deg:+5.2f}°  Δroll={motion.droll_deg:+5.2f}°  |  "
            f"G(lat={motion.lat_g:+.2f} lgt={motion.lgt_g:+.2f} vrt={motion.vert_g:+.2f})"
        )

        lines = [
            "Rk Sl Cls   Dist   Xlat  Vcls   TTC  VlRaw VlCor  VlFD  Xprd  State (Reason)           Arrow (Reason)",
            "-" * 105,
        ]
        if not frame.debug_targets:
            lines.append("  <no vehicles in rear camera FOV>")
        else:
            for t in frame.debug_targets:
                ttc_s = f"{t.ttc:5.2f}" if isfinite(t.ttc) else "  inf"
                cls_s = (t.vehicle_class[:4] + ("*" if t.is_faster_class else " ")).ljust(5)
                st_s = f"{self._THREAT_NAME[t.threat_level]}({t.threat_reason})"
                ar_s = f"{self._ARROW_NAME[t.overtake_dir]}({t.overtake_reason})"
                lines.append(
                    f"#{t.rank:<1} {t.slot_id:<2} {cls_s} {t.distance:5.1f}m {t.lateral_offset:+5.2f} "
                    f"{t.closing_speed:+5.1f} {ttc_s} {t.raw_lateral_speed:+5.2f} {t.corr_lateral_speed:+5.2f} "
                    f"{t.fd_lateral_speed:+5.2f} {t.predicted_lateral:+5.2f}  {st_s:<24} {ar_s}"
                )
        self.txt_targets.setPlainText("\n".join(lines))

        if log_changed:
            self.txt_log.setPlainText("\n".join(self._event_log))

    def closeEvent(self, event) -> None:
        event.ignore()
        self._on_close()


class Realtime(Overlay):
    """Bosch CAS-M style rear-view monitor overlay widget."""

    def __init__(self, config, widget_name: str):
        super().__init__(config, widget_name)

        # Load tunable thresholds & colors from wcfg
        self._radar_cfg = RearRadarConfig.from_wcfg(self.wcfg)
        self._tracker = RearRadarTracker(self._radar_cfg)
        self._motion_cfg = MotionCompensationConfig.from_wcfg(self.wcfg)
        self._motion_comp = CockpitMotionCompensator(self._motion_cfg)
        self._motion_state = MotionCompensationState()

        # Visual style & LCD screen simulation config
        self._color_mode = str(self.wcfg["rear_radar_color_mode"])
        self._marker_style = str(self.wcfg["rear_radar_marker_style"])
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
        self._show_debug_border: bool = bool(self.wcfg["show_debug_border"])
        self._color_debug_border = QColor(self.wcfg["debug_border_color"])

        self._lcd_enabled = bool(self.wcfg["enable_lcd_effect"])
        self._lcd_width = max(int(self.wcfg["lcd_resolution_width"]), 120)
        self._lcd_aa = bool(self.wcfg["enable_lcd_antialiasing"])
        self._lcd_scanline_opacity = min(max(float(self.wcfg["lcd_scanline_opacity"]), 0.0), 0.6)
        self._lcd_brightness = min(max(float(self.wcfg["lcd_brightness"]), 0.25), 1.0)
        self._lcd_tint_color = QColor(self.wcfg["lcd_tint_color"])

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
        self._base_camera: RearCameraParams = RearCameraParams(
            mirror_horizontal=self._radar_cfg.mirror_horizontal
        )
        self._active_camera: RearCameraParams = self._base_camera
        self._lmu_mirror_enabled: bool = bool(self.wcfg["enable_lmu_mirror_size_compensation"])
        self._lmu_mirror_base_w: float = max(float(self.wcfg["lmu_mirror_baseline_width"]), 1.0)
        self._lmu_mirror_base_h: float = max(float(self.wcfg["lmu_mirror_baseline_height"]), 1.0)
        self._lmu_mirror_override_w: float = max(float(self.wcfg["lmu_mirror_width"]), 0.0)
        self._lmu_mirror_override_h: float = max(float(self.wcfg["lmu_mirror_height"]), 0.0)
        self._lmu_mirror_detected: Tuple[float, float, bool] = (
            self._lmu_mirror_base_w,
            self._lmu_mirror_base_h,
            False,
        )
        self._last_mirror_poll: float = -10.0
        self._screen_geom: QRect = QRect(0, 0, 1920, 1080)
        self._win_origin: Tuple[float, float] = (0.0, 0.0)
        self._screen_center_local: Tuple[float, float] = (960.0, 540.0)
        self._base_local_quad: list[Tuple[float, float]] = []
        self._local_quad: list[Tuple[float, float]] = []
        self._homography: QuadHomography | None = None
        self._monitor_aspect: float = 16.0 / 9.0
        self._clip_path: QPainterPath = QPainterPath()
        self._corner_radius: float = 0.0

        # Cached flat static scale sheet + LCD scanline sheet + reusable LCD offscreen buffer
        self._flat_scale_pixmap: QPixmap | None = None
        self._flat_scale_key: Tuple | None = None
        self._lcd_scanline_pixmap: QPixmap | None = None
        self._lcd_buffer: QPixmap | None = None
        self._lcd_size: Tuple[int, int] = (320, 180)

        # Runtime frame & timing state
        self._frame: RearRadarFrame = RearRadarFrame()
        self._visible_for_car: bool = False
        self._hide_in_qualifying: bool = bool(self.wcfg["enable_auto_hide_in_qualifying"])
        self._session_hidden: bool = False
        self._demo_start_time: float = monotonic()
        self._last_tick_time: float = monotonic()
        self._ema_fps: float = 60.0
        self._last_resets: int = -1

        # Toggleable real-time diagnostics window & telemetry recorder
        self._debug_win: RearRadarDebugWindow | None = None
        settings_dir = os.path.abspath(self.cfg.path.settings)
        logs_base_dir = os.path.join(os.path.dirname(settings_dir), "rear_radar_logs")
        self._recorder = RearRadarSessionRecorder(logs_base_dir)
        self._rec_seq: int = 0
        self._rec_mark_id: int = 0
        self._rec_track_name: str = ""
        self._rec_last_sim_t: float = 0.0
        self._rec_mark_flash_until: float = 0.0
        self._pending_bursts: list[Tuple[float, int, int, str]] = []  # (due_mono, mark_id, burst_idx, note)
        self._rec_margin_px: int = max(int(self.wcfg["record_screenshot_margin_px"]), 0)
        self._rec_burst_count: int = max(int(self.wcfg["record_mark_burst_count"]), 1)
        self._rec_burst_interval: float = max(float(self.wcfg["record_mark_burst_interval"]), 0.05)
        self._rec_max_opp_dist: float = max(float(self.wcfg["record_maximum_opponent_distance"]), 30.0)
        self._show_rec_indicator: bool = bool(self.wcfg["show_record_indicator"])
        self._rec_auto_motion: bool = bool(self.wcfg["enable_record_auto_mark_on_motion"])
        self._rec_last_auto_mark: float = 0.0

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
        """Start widget and connect calibration, debug, record & mark signals."""
        super().start()
        overlay_signal.rear_radar_calibrate.connect(self._on_calibrate_signal)
        overlay_signal.rear_radar_debug.connect(self._on_debug_signal)
        overlay_signal.rear_radar_record.connect(self._on_record_signal)
        overlay_signal.rear_radar_mark.connect(self._on_mark_signal)
        self._refresh_car_profile(force=True)
        if self.wcfg["show_debug_window"]:
            self._set_debug_window_visible(True)
        if self.wcfg["enable_demo_preview"] and self._active_profile is not None:
            self._cal_timer.start(self._update_interval, self)

    def stop(self):
        """Cleanly flush recorder, exit calibration, close debug window & disconnect signals."""
        self._cal_timer.stop()
        self._pending_bursts.clear()
        if self._recorder.is_recording:
            self._recorder.stop()
        if self._calibrating:
            self._exit_calibration(save=False)
        if self._cal_panel is not None:
            self._cal_panel.hide()
            self._cal_panel.deleteLater()
            self._cal_panel = None
        if self._debug_win is not None:
            self._debug_win.hide()
            self._debug_win.deleteLater()
            self._debug_win = None
        for sig, slot in (
            (overlay_signal.rear_radar_calibrate, self._on_calibrate_signal),
            (overlay_signal.rear_radar_debug, self._on_debug_signal),
            (overlay_signal.rear_radar_record, self._on_record_signal),
            (overlay_signal.rear_radar_mark, self._on_mark_signal),
        ):
            try:
                sig.disconnect(slot)
            except (RuntimeError, TypeError):
                pass
        super().stop()

    @Slot(bool)  # type: ignore[operator]
    def _on_debug_signal(self, _toggle: bool = True) -> None:
        """Toggle real-time floating diagnostics window."""
        currently_open = self._debug_win is not None and self._debug_win.isVisible()
        self._set_debug_window_visible(not currently_open)

    def _set_debug_window_visible(self, visible: bool) -> None:
        """Show or hide the separate floating diagnostics window."""
        if visible:
            if self._debug_win is None:
                self._debug_win = RearRadarDebugWindow(
                    on_close=lambda: self._set_debug_window_visible(False),
                    on_toggle_record=lambda: self._on_record_signal(True),
                    on_mark=lambda: self._on_mark_signal(True),
                )
            self._debug_win.update_record_status(
                self._recorder.is_recording,
                self._recorder.frame_count,
                self._recorder.mark_count,
                self._recorder.dropped_count,
                self._recorder.session_dir,
            )
            self._debug_win.show()
            self._debug_win.raise_()
        elif self._debug_win is not None:
            self._debug_win.hide()

        if self.wcfg["show_debug_window"] != visible:
            self.wcfg["show_debug_window"] = visible
            self.cfg.save()

    @Slot(bool)  # type: ignore[operator]
    def _on_record_signal(self, _toggle: bool = True) -> None:
        """Start or stop async telemetry + screenshot session recording."""
        if self._recorder.is_recording:
            self._pending_bursts.clear()
            out_dir = self._recorder.stop()
            if self._debug_win is not None:
                self._debug_win.append_custom_event(f"[REC STOP] saved -> {out_dir}")
                self._debug_win.update_record_status(
                    False,
                    self._recorder.frame_count,
                    self._recorder.mark_count,
                    self._recorder.dropped_count,
                    out_dir,
                )
        else:
            self._start_recording_session()
        self.update()

    def _start_recording_session(self) -> str:
        """Start a fresh telemetry recording session."""
        track_name = ""
        try:
            track_name = api.read.session.track_name()
        except Exception:
            track_name = ""
        car_model = self._current_model or self._detect_vehicle_model()
        sg = self._screen_geom
        self._rec_seq = 0
        self._rec_mark_id = 0
        self._rec_track_name = track_name
        self._pending_bursts.clear()
        out_dir = self._recorder.start(
            track_name=track_name,
            car_model=car_model,
            api_name=api.name,
            profile=self._active_profile,
            wcfg=self.wcfg,
            screen_geom=(sg.x(), sg.y(), sg.width(), sg.height()),
        )
        if self._debug_win is not None:
            self._debug_win.append_custom_event(f"[REC START] -> {out_dir}")
            self._debug_win.update_record_status(True, 0, 0, 0, out_dir)
        return out_dir

    @Slot(bool)  # type: ignore[operator]
    def _on_mark_signal(self, _trigger: bool = True) -> None:
        """Bookmark current frame and capture cropped rear-view monitor PNG burst."""
        if not self._recorder.is_recording:
            self._start_recording_session()

        now = monotonic()
        self._rec_mark_id += 1
        mark_id = self._rec_mark_id
        self._rec_mark_flash_until = now + 0.45

        # Grab frame 0 immediately; queue burst frames 1..N-1 aligned with subsequent ticks
        img_name = self._capture_mark_snapshot(mark_id, burst_idx=0, now=now, note="hotkey")
        for b_idx in range(1, self._rec_burst_count):
            due = now + b_idx * self._rec_burst_interval
            self._pending_bursts.append((due, mark_id, b_idx, "burst"))

        if self._debug_win is not None:
            self._debug_win.append_custom_event(
                f"[{self._rec_last_sim_t:7.2f}s] MARK #{mark_id:03d} ({self._rec_burst_count}x PNG) {img_name}"
            )
            self._debug_win.update_record_status(
                True,
                self._recorder.frame_count,
                self._recorder.mark_count,
                self._recorder.dropped_count,
                self._recorder.session_dir,
            )
        self.update()

    def _capture_mark_snapshot(
        self, mark_id: int, burst_idx: int, now: float, note: str
    ) -> str:
        """Grab cropped rear-view monitor PNG (calibrated quad + margin) and enqueue async save."""
        screen = _find_screen(
            self._active_profile.get("screen_name", "") if self._active_profile else ""
        )
        sg = screen.geometry() if screen is not None else self._screen_geom
        sw = max(sg.width(), 1)
        sh = max(sg.height(), 1)

        # Compute current quad in screen-relative pixel coordinates
        if len(self._local_quad) == 4:
            wx, wy = self._win_origin
            quad_on_screen = [(wx + lx - sg.x(), wy + ly - sg.y()) for lx, ly in self._local_quad]
        else:
            quad_on_screen = [
                (pt[0] * sw, pt[1] * sh) for pt in DEFAULT_QUAD
            ]

        xs = [p[0] for p in quad_on_screen]
        ys = [p[1] for p in quad_on_screen]
        margin = self._rec_margin_px
        rx = max(int(min(xs)) - margin, 0)
        ry = max(int(min(ys)) - margin, 0)
        rx2 = min(int(max(xs)) + margin + 1, sw)
        ry2 = min(int(max(ys)) + margin + 1, sh)
        rw = max(rx2 - rx, 16)
        rh = max(ry2 - ry, 16)

        quad_in_crop = [(px - rx, py - ry) for px, py in quad_on_screen]
        qimage = None
        if screen is not None:
            try:
                pix = screen.grabWindow(0, rx, ry, rw, rh)
                if not pix.isNull():
                    qimage = pix.toImage()  # QImage is thread-safe for background PNG encoding
            except Exception as exc:
                logger.error("REAR RADAR REC: screen grab failed: %s", exc)

        return self._recorder.enqueue_mark(
            mark_id=mark_id,
            burst_index=burst_idx,
            seq=self._rec_seq,
            mono_t=now,
            sim_t=self._rec_last_sim_t,
            crop_rect=(rx, ry, rw, rh),
            quad_in_crop=quad_in_crop,
            qimage=qimage,
            note=note,
        )

    def _process_pending_bursts(self, now: float) -> None:
        """Fire any due burst PNG grabs right after the latest telemetry tick."""
        if not self._pending_bursts or not self._recorder.is_recording:
            return
        remaining: list[Tuple[float, int, int, str]] = []
        for due, mark_id, burst_idx, note in self._pending_bursts:
            if now >= due:
                self._capture_mark_snapshot(mark_id, burst_idx, now, note)
            else:
                remaining.append((due, mark_id, burst_idx, note))
        self._pending_bursts = remaining

    def setVisible(self, visible: bool):
        """Prevent TinyPedal auto-hide from hiding the widget while actively calibrating."""
        if self._calibrating:
            super().setVisible(True)
            return
        if not visible:
            super().setVisible(False)
            return
        # Only show in normal driving mode if current car has an enabled profile
        super().setVisible(self._visible_for_car and not self._session_hidden)

    def post_update(self):
        """Clear targets and reset motion filter when leaving track."""
        self._frame = RearRadarFrame()
        self._tracker.reset()
        self._motion_comp.reset()
        self._motion_state = MotionCompensationState()
        if not self._calibrating:
            self._apply_live_motion_transform()
            self.update()

    # ------------------------------------------------------------------
    # Update timer loop
    # ------------------------------------------------------------------

    def timerEvent(self, event):
        """Update car profile, cockpit motion compensation, 3D rear targets, debug HUD, and repaint."""
        now = monotonic()
        dt_tick = now - self._last_tick_time
        self._last_tick_time = now
        if 0.002 < dt_tick < 0.5:
            self._ema_fps += 0.12 * ((1.0 / dt_tick) - self._ema_fps)

        if event.timerId() == self._cal_timer.timerId():
            if self._calibrating:
                self._update_calibration_frame()
                self.update()
            elif self.wcfg["enable_demo_preview"] and self._visible_for_car:
                self._frame = generate_demo_frame(now - self._demo_start_time, self._radar_cfg)
                self._push_debug_frame(now - self._demo_start_time)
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
        if self._update_session_hidden():
            return

        # Reset temporal filters if player reset vehicle or switched sessions
        resets = realtime_state.resets
        if self._last_resets != resets:
            self._last_resets = resets
            self._tracker.reset()
            self._motion_comp.reset()
            self._motion_state = MotionCompensationState()

        if self.wcfg["enable_demo_preview"]:
            self._frame = generate_demo_frame(now - self._demo_start_time, self._radar_cfg)
            self._push_debug_frame(now - self._demo_start_time)
            self.update()
            return

        # Hide cleanly while parked in garage stall (unless demo preview or calibration active)
        if api.read.vehicle.in_garage():
            self._motion_comp.reset()
            self._motion_state = MotionCompensationState()
            self._apply_live_motion_transform()
            if self._frame.targets or self._frame.blind_spot.left_level or self._frame.blind_spot.right_level:
                self._frame = RearRadarFrame()
                self.update()
            return

        self._refresh_lmu_mirror_settings(now)
        self._frame, sim_time = self._sample_and_track(now)
        self._rec_last_sim_t = sim_time
        self._apply_live_motion_transform()
        self._push_debug_frame(sim_time)
        self.update()
        self._auto_mark_on_motion(now)
        self._process_pending_bursts(now)

    def _update_session_hidden(self) -> bool:
        """Hide whole widget in qualifying; return True while hidden.

        LMU qualifying makes other cars invisible while they stay on track in
        telemetry, so markers and warnings would track ghost cars.
        """
        hidden = self._hide_in_qualifying and api.read.session.session_type() == 2
        if hidden != self._session_hidden:
            self._session_hidden = hidden
            self._tracker.reset()
            self._frame = RearRadarFrame()
            self.setVisible(not hidden)
        return hidden

    def _auto_mark_on_motion(self, now: float) -> None:
        """While recording, grab a monitor screenshot when the dash moves strongly.

        Elevation changes, kerbs and camber transitions are where the compensation model is
        tested hardest; these frames let tools/fit_dash_motion.py measure the real dash
        position against the overlay without pressing MARK by hand.
        """
        if not self._rec_auto_motion or not self._recorder.is_recording:
            return
        motion = self._motion_state
        if abs(motion.dy_px) < AUTO_MARK_SHIFT_PX and abs(motion.droll_deg) < AUTO_MARK_ROLL_DEG:
            return
        if now - self._rec_last_auto_mark < AUTO_MARK_INTERVAL:
            return
        self._rec_last_auto_mark = now
        self._rec_mark_id += 1
        self._capture_mark_snapshot(self._rec_mark_id, burst_idx=0, now=now, note="auto_motion")

    def _refresh_lmu_mirror_settings(self, now: float, force: bool = False) -> None:
        """Read LMU Rearview Width/Height from Settings.JSON every ~2s (or use manual overrides)."""
        if not self._lmu_mirror_enabled:
            self._active_camera = self._base_camera
            return

        if force or (now - self._last_mirror_poll) >= 2.0:
            self._last_mirror_poll = now
            w = self._lmu_mirror_override_w
            h = self._lmu_mirror_override_h
            indep = False
            if (w <= 0.0 or h <= 0.0) and api.name in (API.NAME_LMU, API.NAME_LMULEGACY):
                try:
                    shmm = getattr(api.read.vehicle, "shmm", None)
                    paths = getattr(shmm, "lmuPaths", None)
                    if paths is not None:
                        ud = bytes(paths.userData).split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()
                        pp = bytes(paths.playerProfile).split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()
                        parsed = read_lmu_mirror_settings(ud, pp)
                        if parsed is not None:
                            det_w, det_h, det_indep = parsed
                            if w <= 0.0:
                                w = det_w
                            if h <= 0.0:
                                h = det_h
                            indep = det_indep
                except Exception:
                    pass
            if w <= 0.0:
                w = self._lmu_mirror_base_w
            if h <= 0.0:
                h = self._lmu_mirror_base_h
            self._lmu_mirror_detected = (w, h, indep)

        mw, mh, mindep = self._lmu_mirror_detected
        self._active_camera = apply_lmu_mirror_compensation(
            self._base_camera,
            mirror_width=mw,
            mirror_height=mh,
            baseline_width=self._lmu_mirror_base_w,
            baseline_height=self._lmu_mirror_base_h,
            independent=mindep,
            monitor_aspect=self._monitor_aspect,
        )

    def _push_debug_frame(self, sim_time: float) -> None:
        if self._debug_win is not None:
            mw, mh, _ = self._lmu_mirror_detected
            mir_info = (
                f"Mir:{mw:.0f}x{mh:.0f}->{self._active_camera.cam_hfov:.1f}°"
                if self._lmu_mirror_enabled
                else f"HFOV:{self._active_camera.cam_hfov:.1f}°"
            )
            self._debug_win.push_frame(
                model_name=self._current_model,
                lat_vel_source=self._radar_cfg.lateral_velocity_source,
                frame=self._frame,
                motion=self._motion_state,
                fps=self._ema_fps,
                sim_time=sim_time,
                mirror_info=mir_info,
            )
            if self._recorder.is_recording and (self._recorder.frame_count % 15 == 0):
                self._debug_win.update_record_status(
                    True,
                    self._recorder.frame_count,
                    self._recorder.mark_count,
                    self._recorder.dropped_count,
                    self._recorder.session_dir,
                )

    def _update_calibration_frame(self) -> None:
        """Compute live or demo targets during calibration mode."""
        now = monotonic()
        if self._cal_demo_override:
            self._frame = generate_demo_frame(now - self._demo_start_time, self._radar_cfg)
            self._push_debug_frame(now - self._demo_start_time)
        elif realtime_state.active:
            self._frame, sim_time = self._sample_and_track(now, update_motion=False)
            self._push_debug_frame(sim_time)
        else:
            self._frame = RearRadarFrame()

    def _sample_and_track(self, now: float, update_motion: bool = True) -> Tuple[RearRadarFrame, float]:
        """Read 3D vehicle telemetry directly from TinyPedal API and run tracker + motion compensator."""
        veh_read = api.read.vehicle
        tim_read = api.read.timing
        lap_read = api.read.lap
        veh_total = veh_read.total_vehicles()
        if veh_total <= 0:
            return RearRadarFrame(), 0.0

        plr_idx = veh_read.player_index()
        if plr_idx < 0 or plr_idx >= veh_total:
            return RearRadarFrame(), 0.0

        is_acc = api.name == API.NAME_ACC
        track_length = lap_read.track_length()

        plr_ori = veh_read.orientation_matrix()
        plr_vel = (
            veh_read.velocity_lateral(),
            veh_read.velocity_vertical(),
            veh_read.velocity_longitudinal(),
        )
        plr_rot = veh_read.rotation_velocity()
        plr_accel = (
            veh_read.acceleration_lateral(),
            veh_read.acceleration_vertical(),
            veh_read.acceleration_longitudinal(),
        )
        plr_elapsed = tim_read.elapsed()
        plr_laptime = tim_read.estimated_laptime()
        plr_time_into = tim_read.estimated_time_into()

        if update_motion:
            self._motion_state = self._motion_comp.update(
                ori_matrix=plr_ori,
                local_accel=plr_accel,
                screen_height=float(self._screen_geom.height()),
                now_time=now,
            )

        player = VehicleSample(
            slot_id=veh_read.slot_id(),
            driver_name=veh_read.driver_name(),
            vehicle_class=veh_read.class_name(),
            is_player=True,
            in_pit=veh_read.in_paddock(),
            elapsed_time=plr_elapsed,
            pos_xyz=veh_read.position_xyz(),
            ori_matrix=plr_ori,
            local_vel=plr_vel,
            speed=veh_read.speed(),
            lap_distance=lap_read.distance(),
            estimated_laptime=plr_laptime,
            is_yellow=False,
            has_local_vel=not is_acc,
            local_rot=plr_rot,
            local_accel=plr_accel,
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
                    time_gap_behind=real_time_gap_behind(
                        plr_time_into, tim_read.estimated_time_into(idx), plr_laptime
                    ),
                )
            )

        frame = self._tracker.update(
            player=player,
            opponents=opponents,
            camera=self._active_camera,
            monitor_aspect=self._monitor_aspect,
            track_length=track_length,
            now_time=now,
            marker_overhang_v=self._marker_overhang_v(),
        )

        if self._recorder.is_recording:
            # Auto-split recording into a fresh folder if track changed (e.g. Daytona -> Spa)
            try:
                cur_track = api.read.session.track_name()
            except Exception:
                cur_track = ""
            if cur_track and self._rec_track_name and cur_track != self._rec_track_name:
                self._recorder.stop()
                self._start_recording_session()

            self._rec_seq += 1
            inp_read = api.read.inputs
            inputs_tuple = (
                inp_read.throttle_raw(),
                inp_read.brake_raw(),
                inp_read.steering(),
            )
            record = serialize_frame_record(
                seq=self._rec_seq,
                mono_t=now,
                sim_t=plr_elapsed,
                track_length=track_length,
                player=player,
                opponents=opponents,
                frame=frame,
                motion=self._motion_state,
                inputs=inputs_tuple,
                max_opp_dist=self._rec_max_opp_dist,
            )
            self._recorder.enqueue_frame(record)

        return frame, plr_elapsed

    # ------------------------------------------------------------------
    # Per-car profile & geometry management
    # ------------------------------------------------------------------

    def _marker_overhang_v(self) -> float:
        """Max normalized height a marker + class tag reaches above its roof pin.

        Mirrors the geometry in _draw_target_marker at the largest proximity scale (1.35),
        so cars whose roof dropped below the monitor keep their visible marker part.
        """
        s = self._marker_scale * 1.35
        aspect = max(self._monitor_aspect, 0.5)
        if self._marker_style == MARKER_STYLE_TRIANGLE:
            body = 0.104 * s * aspect
        else:
            body = (0.0075 * 3.8 + 0.064 + 0.044) * s * aspect
        return body + 0.06  # class tag above the body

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

    def _calibration_window_geometry(self) -> QRect:
        """Calibration window area: all monitors of the virtual desktop (fallback: profile screen)."""
        screen = _find_screen(self._cal_profile.get("screen_name", "") if self._cal_profile else "")
        if screen is not None:
            virtual = screen.virtualGeometry()
            if virtual.isValid() and virtual.contains(self._screen_geom):
                return virtual
        return QRect(self._screen_geom)

    def _window_margin_px(self) -> int:
        """Margin around quad bounding box so motion-compensated shifts/rolls never clip."""
        motion_pad = int(ceil(self._motion_cfg.max_shift_px)) + 16 if self._motion_cfg.enabled else 0
        return QUAD_PADDING_PX + motion_pad

    def _apply_screen_quad(
        self,
        profile: dict[str, Any],
        screen_quad: Sequence[Tuple[float, float]],
        full_screen: bool,
    ) -> None:
        """Compute widget geometry, base local quad, homography, clip path, and cached flat sheets."""
        self._base_camera = RearCameraParams.from_profile(
            profile, mirror_horizontal=self._radar_cfg.mirror_horizontal
        )
        self._active_camera = self._base_camera
        self._corner_radius = float(profile.get("corner_radius", 0.0))

        if full_screen:
            if self._combined_mode and self.parent() is not None:
                win_w = self.parent().width()
                win_h = self.parent().height()
                win_x, win_y = self._screen_geom.x(), self._screen_geom.y()
                self.move(0, 0)
                self.resize(win_w, win_h)
            else:
                # Span the whole virtual desktop so corners can be dragged onto a
                # neighbouring monitor (e.g. rear screen continuing on a side monitor)
                cal_geom = self._calibration_window_geometry()
                win_x = cal_geom.x()
                win_y = cal_geom.y()
                win_w = cal_geom.width()
                win_h = cal_geom.height()
                self.move(win_x, win_y)
                self.resize(win_w, win_h)
        else:
            pad = self._window_margin_px()
            xs = [p[0] for p in screen_quad]
            ys = [p[1] for p in screen_quad]
            min_x = int(min(xs)) - pad
            min_y = int(min(ys)) - pad
            max_x = int(max(xs)) + pad + 1
            max_y = int(max(ys)) + pad + 1
            win_w = max(max_x - min_x, 32)
            win_h = max(max_y - min_y, 32)
            win_x, win_y = min_x, min_y

            if self._combined_mode and self.parent() is not None:
                origin = self._screen_geom.topLeft()
                self.move(win_x - origin.x(), win_y - origin.y())
                self.resize(win_w, win_h)
            else:
                self.move(win_x, win_y)
                self.resize(win_w, win_h)

        self._win_origin = (float(win_x), float(win_y))
        self._screen_center_local = (
            self._screen_geom.x() + self._screen_geom.width() * 0.5 - win_x,
            self._screen_geom.y() + self._screen_geom.height() * 0.5 - win_y,
        )
        self._base_local_quad = [(px - win_x, py - win_y) for px, py in screen_quad]
        self._local_quad = list(self._base_local_quad)
        self._monitor_aspect = compute_monitor_aspect(self._base_local_quad)
        self._refresh_lmu_mirror_settings(monotonic(), force=True)
        self._homography = compute_quad_homography(self._local_quad)
        self._clip_path = self._build_clip_path(self._local_quad, self._corner_radius)
        self._rebuild_flat_caches_if_needed()

    def _apply_live_motion_transform(self) -> None:
        """Apply instantaneous Stabilise Horizon & G-force motion to local quad (no window moves)."""
        if not self._base_local_quad or self._calibrating:
            return
        moved_quad = apply_motion_to_quad(
            self._base_local_quad,
            self._motion_state,
            self._screen_center_local,
        )
        H = compute_quad_homography(moved_quad)
        if H is None:
            return
        self._local_quad = moved_quad
        self._homography = H
        self._clip_path = self._build_clip_path(self._local_quad, self._corner_radius)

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

    def _rebuild_flat_caches_if_needed(self) -> None:
        """Pre-render flat static distance/RTG scale sheet and LCD scanline overlay once per aspect/config."""
        sheet_w = self._lcd_width if self._lcd_enabled else 1024
        sheet_h = max(int(round(sheet_w / max(self._monitor_aspect, 0.5))), 72)
        self._lcd_size = (sheet_w, sheet_h)

        # Reusable offscreen buffer for low-res in-car LCD rasterization
        if self._lcd_enabled:
            if self._lcd_buffer is None or self._lcd_buffer.width() != sheet_w or self._lcd_buffer.height() != sheet_h:
                self._lcd_buffer = QPixmap(sheet_w, sheet_h)
        else:
            self._lcd_buffer = None

        # Subtle horizontal LCD scanline sheet (cached once per LCD size)
        if self._lcd_enabled and self._lcd_scanline_opacity > 0.005:
            if (
                self._lcd_scanline_pixmap is None
                or self._lcd_scanline_pixmap.width() != sheet_w
                or self._lcd_scanline_pixmap.height() != sheet_h
            ):
                scan = QPixmap(sheet_w, sheet_h)
                scan.fill(Qt.transparent)
                scp = QPainter(scan)
                line_col = QColor(0, 0, 0, int(round(255 * self._lcd_scanline_opacity)))
                scp.setPen(QPen(line_col, 1))
                for y in range(0, sheet_h, 2):
                    scp.drawLine(0, y, sheet_w, y)
                scp.end()
                self._lcd_scanline_pixmap = scan
        else:
            self._lcd_scanline_pixmap = None

        if not self.wcfg["show_distance_scale"] and not self.wcfg["show_rtg_scale"]:
            self._flat_scale_pixmap = None
            self._flat_scale_key = None
            return

        key = (
            sheet_w,
            sheet_h,
            self._lcd_enabled,
            self._lcd_aa,
            bool(self.wcfg["show_distance_scale"]),
            float(self.wcfg["distance_scale_maximum"]),
            float(self.wcfg["distance_scale_step"]),
            bool(self.wcfg["show_rtg_scale"]),
            float(self.wcfg["rtg_scale_maximum"]),
            float(self.wcfg["rtg_scale_step"]),
        )
        if key == self._flat_scale_key and self._flat_scale_pixmap is not None:
            return
        self._flat_scale_key = key

        sheet = QPixmap(sheet_w, sheet_h)
        sheet.fill(Qt.transparent)

        sp = QPainter(sheet)
        aa = self._lcd_aa if self._lcd_enabled else True
        sp.setRenderHint(QPainter.Antialiasing, aa)
        sp.setRenderHint(QPainter.TextAntialiasing, aa)

        scale_font = QFont(self._font_scale)
        scale_font.setPixelSize(max(int(round(sheet_h * 0.062)), 9))
        sp.setFont(scale_font)
        fm = QFontMetrics(scale_font)

        outline_w = max(sheet_h * 0.010, 1.5)
        fg_w = max(sheet_h * 0.005, 1.0)
        outline_pen = QPen(self._color_scale_outline, outline_w, Qt.SolidLine, Qt.FlatCap)
        fg_pen = QPen(self._color_scale, fg_w, Qt.SolidLine, Qt.FlatCap)

        def draw_outlined_text(x: float, y: float, text: str, align_right: bool = False) -> None:
            tw = fm.horizontalAdvance(text)
            tx = (x - tw) if align_right else x
            ty = y + fm.ascent() * 0.36
            if self._lcd_enabled:
                # Crisp simple drop-shadow text reads much cleaner at 320px LCD resolution
                sp.setPen(self._color_scale_outline)
                sp.drawText(QPointF(tx + 1.0, ty + 1.0), text)
                sp.setPen(self._color_scale)
                sp.drawText(QPointF(tx, ty), text)
            else:
                txt_path = QPainterPath()
                txt_path.addText(tx, ty, scale_font, text)
                sp.setPen(QPen(self._color_scale_outline, max(sheet_h * 0.009, 2.5), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
                sp.setBrush(Qt.NoBrush)
                sp.drawPath(txt_path)
                sp.setPen(Qt.NoPen)
                sp.setBrush(self._color_scale)
                sp.drawPath(txt_path)

        # Left scale: Distance (Meters: 0 at bottom -> max at top)
        if self.wcfg["show_distance_scale"]:
            max_d = max(float(self.wcfg["distance_scale_maximum"]), 10.0)
            step_d = max(float(self.wcfg["distance_scale_step"]), 5.0)
            tick_x0 = sheet_w * 0.012
            tick_x1 = sheet_w * 0.032
            label_x = sheet_w * 0.042
            val = 0.0
            while val <= max_d + 1e-4:
                v = DISTANCE_SCALE_ZERO_V - val * DISTANCE_SCALE_V_PER_M
                if not SCALE_MIN_V <= v <= SCALE_MAX_V:
                    val += step_d
                    continue
                y = sheet_h * v
                sp.setPen(outline_pen)
                sp.drawLine(QPointF(tick_x0, y), QPointF(tick_x1, y))
                sp.setPen(fg_pen)
                sp.drawLine(QPointF(tick_x0, y), QPointF(tick_x1, y))
                draw_outlined_text(label_x, y, f"{int(round(val))}", align_right=False)
                val += step_d
            unit_font = QFont(scale_font)
            unit_font.setPixelSize(max(int(round(sheet_h * 0.048)), 8))
            sp.setFont(unit_font)
            draw_outlined_text(tick_x0, sheet_h * 0.965, "m", align_right=False)
            sp.setFont(scale_font)

        # Right scale: RTG real time gap [s] (0 at bottom -> max at top)
        if self.wcfg["show_rtg_scale"]:
            max_t = max(float(self.wcfg["rtg_scale_maximum"]), 0.5)
            step_t = max(float(self.wcfg["rtg_scale_step"]), 0.25)
            tick_x1 = sheet_w * 0.988
            tick_x0 = sheet_w * 0.968
            label_x = sheet_w * 0.956
            val = 0.0
            while val <= max_t + 1e-4:
                v = RTG_SCALE_ZERO_V - val * RTG_SCALE_V_PER_S
                if not SCALE_MIN_V <= v <= SCALE_MAX_V:
                    val += step_t
                    continue
                y = sheet_h * v
                sp.setPen(outline_pen)
                sp.drawLine(QPointF(tick_x0, y), QPointF(tick_x1, y))
                sp.setPen(fg_pen)
                sp.drawLine(QPointF(tick_x0, y), QPointF(tick_x1, y))
                label = f"{val:.0f}" if abs(val - round(val)) < 1e-3 else f"{val:.1f}"
                draw_outlined_text(label_x, y, label, align_right=True)
                val += step_t
            unit_font = QFont(scale_font)
            unit_font.setPixelSize(max(int(round(sheet_h * 0.048)), 8))
            sp.setFont(unit_font)
            draw_outlined_text(tick_x1, sheet_h * 0.965, "RTG[s]", align_right=True)

        sp.end()
        self._flat_scale_pixmap = sheet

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
            on_toggle_debug=lambda: self._on_debug_signal(True),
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
            "horizon_offset", "target_height_offset", "opponent_half_length",
            "bumper_distance_offset", "corner_radius",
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
            # Local widget pos -> global desktop pos (window may span several monitors)
            origin_x, origin_y = self._win_origin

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
            pad = self._window_margin_px()
            screen_quad = _normalized_to_screen_quad(self._active_profile["quad"], self._screen_geom)
            xs = [p[0] for p in screen_quad]
            ys = [p[1] for p in screen_quad]
            old_bbox_x = int(min(xs)) - pad
            old_bbox_y = int(min(ys)) - pad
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
        menu.addAction("Toggle Debug Window")
        menu.addAction("Stop Recording" if self._recorder.is_recording else "Start Recording")
        menu.addAction("MARK + Crop PNG")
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
        elif action == "Toggle Debug Window":
            self._on_debug_signal(True)
        elif action in ("Start Recording", "Stop Recording"):
            self._on_record_signal(True)
        elif action == "MARK + Crop PNG":
            self._on_mark_signal(True)
        elif action == "Config":
            config_widget(self.widget_name)
        elif action == "Reload":
            reload_widget(self.widget_name)
        elif action == "Disable":
            disable_widget(self.widget_name)

    # ------------------------------------------------------------------
    # Painting (In-Car LCD Rasterizer OR Native Homography Vector Renderer)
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

        if self._lcd_enabled and self._lcd_buffer is not None:
            self._paint_lcd_mode(painter, flash_on)
        else:
            self._paint_vector_mode(painter, flash_on)

        # Tiny unobtrusive REC dot / brief MARK confirmation in top-center of monitor
        if self._show_rec_indicator and not self._calibrating:
            if now < self._rec_mark_flash_until:
                self._draw_status_pill(painter, "MARK", QColor("#CC2266CC"))
            elif self._recorder.is_recording:
                self._draw_status_pill(painter, "REC", QColor("#CCBB2222"))

        painter.restore()

        if not self._calibrating and self._show_debug_border and len(self._local_quad) == 4:
            self._draw_debug_border(painter)

        # 2. Unclipped calibration handles & quad border
        if self._calibrating:
            self._draw_calibration_handles(painter)

    def _draw_status_pill(self, painter: QPainter, label: str, bg_color: QColor) -> None:
        """Draw tiny unobtrusive REC / MARK confirmation badge near top-center of monitor."""
        pt = self._map_pt(0.50, 0.065)
        painter.save()
        font = QFont(self._font_badge)
        font.setPixelSize(10)
        painter.setFont(font)
        fm = QFontMetrics(font)
        tw = fm.horizontalAdvance(label)
        th = fm.height()
        rect = QRectF(pt.x() - tw * 0.5 - 5, pt.y() - th * 0.5 - 1, tw + 10, th + 2)
        painter.setPen(QPen(QColor("#AA000000"), 1.0))
        painter.setBrush(QBrush(bg_color))
        painter.drawRoundedRect(rect, 3.0, 3.0)
        painter.setPen(QColor("#FFFFFF"))
        painter.drawText(rect, Qt.AlignCenter, label)
        painter.restore()

    def _paint_lcd_mode(self, painter: QPainter, flash_on: bool) -> None:
        """Render flat scene onto low-res in-car LCD buffer, add subtle scanlines/tint, warp onto quad."""
        buf = self._lcd_buffer
        buf_w, buf_h = buf.width(), buf.height()
        buf.fill(Qt.transparent)

        lp = QPainter(buf)
        lp.setRenderHint(QPainter.Antialiasing, self._lcd_aa)
        lp.setRenderHint(QPainter.TextAntialiasing, self._lcd_aa)

        # Subtle cool LCD screen tint (only when not calibrating so cal grid stays clear)
        if not self._calibrating and self._lcd_tint_color.alpha() > 0:
            lp.fillRect(0, 0, buf_w, buf_h, self._lcd_tint_color)

        # Blit cached flat static scales
        if self._flat_scale_pixmap is not None:
            lp.drawPixmap(0, 0, self._flat_scale_pixmap)

        # Draw all dynamic Bosch CAS-M elements at native low-res LCD pixel grid
        map_pt = lambda u, v: QPointF(u * buf_w, v * buf_h)
        stroke_scale = max(buf_w / 460.0, 0.55)
        self._draw_dynamic_scene(lp, map_pt, flash_on, stroke_scale=stroke_scale, lcd_buf_h=buf_h)

        # Subtle horizontal LCD scanline texture over drawn elements
        if self._lcd_scanline_pixmap is not None:
            lp.drawPixmap(0, 0, self._lcd_scanline_pixmap)
        lp.end()

        # Project low-res LCD frame onto live motion-compensated 4-corner perspective quad
        painter.save()
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
        painter.setOpacity(self._lcd_brightness)
        transform = QTransform.fromScale(1.0 / buf_w, 1.0 / buf_h) * QTransform(
            *self._homography.to_qt_matrix_args()
        )
        painter.setTransform(transform, combine=True)
        painter.drawPixmap(0, 0, buf)
        painter.restore()

    def _paint_vector_mode(self, painter: QPainter, flash_on: bool) -> None:
        """Render crisp native-resolution screen-space vectors + projected static scale sheet."""
        if self._flat_scale_pixmap is not None:
            sw, sh = self._flat_scale_pixmap.width(), self._flat_scale_pixmap.height()
            painter.save()
            painter.setRenderHint(QPainter.SmoothPixmapTransform, True)
            transform = QTransform.fromScale(1.0 / sw, 1.0 / sh) * QTransform(
                *self._homography.to_qt_matrix_args()
            )
            painter.setTransform(transform, combine=True)
            painter.drawPixmap(0, 0, self._flat_scale_pixmap)
            painter.restore()

        H = self._homography
        map_pt = lambda u, v: QPointF(*H.map_point(u, v))
        self._draw_dynamic_scene(painter, map_pt, flash_on, stroke_scale=1.0, lcd_buf_h=0)

    def _draw_dynamic_scene(
        self,
        painter: QPainter,
        map_pt: Callable[[float, float], QPointF],
        flash_on: bool,
        stroke_scale: float = 1.0,
        lcd_buf_h: int = 0,
    ) -> None:
        """Draw scale pips, tracked target markers, and unified CAS-M3 left/right side arrows."""
        frame = self._frame

        if self.wcfg["show_scale_pips"] and (frame.targets or frame.rtg_markers):
            self._draw_scale_pips(painter, map_pt, frame, stroke_scale)

        for target in frame.targets:
            self._draw_target_marker(painter, map_pt, target, stroke_scale, lcd_buf_h)

        self._draw_side_arrows(painter, map_pt, frame, flash_on, stroke_scale)

    # ------------------------------------------------------------------
    # Shape & color helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _poly(map_pt: Callable[[float, float], QPointF], uv_points: Sequence[Tuple[float, float]]) -> QPolygonF:
        return QPolygonF([map_pt(u, v) for u, v in uv_points])

    def _map_pt(self, u: float, v: float) -> QPointF:
        return QPointF(*self._homography.map_point(u, v))

    def _tame_lcd_color(self, col: QColor) -> QColor:
        """Slightly desaturate & soften harsh neon class colors when LCD mode is active."""
        if not self._lcd_enabled:
            return col
        r, g, b, a = col.red(), col.green(), col.blue(), col.alpha()
        gray = int(0.299 * r + 0.587 * g + 0.114 * b)
        # Blend 22% toward luminance gray and tame peak intensity by 10%
        nr = int((r * 0.78 + gray * 0.22) * 0.90)
        ng = int((g * 0.78 + gray * 0.22) * 0.90)
        nb = int((b * 0.78 + gray * 0.22) * 0.90)
        return QColor(nr, ng, nb, a)

    def _class_style(self, class_name: str) -> Tuple[QColor, str]:
        """Resolve class color & short alias from TinyPedal's cfg.user.classes."""
        style = self.cfg.user.classes.get(class_name)
        if style is not None:
            return self._tame_lcd_color(QColor(style["color"])), str(style["alias"])
        if class_name:
            return self._tame_lcd_color(QColor(random_color_class(class_name))), class_name[:4].upper()
        return self._tame_lcd_color(QColor("#0088FF")), ""

    def _threat_color(self, threat_level: int) -> QColor:
        if threat_level == THREAT_CRITICAL:
            return self._color_critical
        if threat_level == THREAT_CAUTION:
            return self._color_caution
        return self._color_safe

    def _draw_scale_pips(
        self,
        painter: QPainter,
        map_pt: Callable[[float, float], QPointF],
        frame: RearRadarFrame,
        stroke_scale: float,
    ) -> None:
        """Draw live distance & RTG (real time gap) diamonds along left and right scales.

        Diamonds always use the car's class color (never threat color), so classes
        stay distinguishable on both scales. Distance diamonds follow the tracked
        chevron targets; RTG diamonds follow frame.rtg_markers, which reach past the
        chevron detection range.
        """
        max_d = max(float(self.wcfg["distance_scale_maximum"]), 10.0)
        max_t = max(float(self.wcfg["rtg_scale_maximum"]), 0.5)

        outline_pen = QPen(self._color_outline, max(self._outline_width * 0.65 * stroke_scale, 1.0))
        outline_pen.setJoinStyle(Qt.MiterJoin)

        def diamond(center_u: float, v_pos: float, half_u: float, half_v: float) -> QPolygonF:
            return self._poly(map_pt, (
                (center_u, v_pos - half_v),
                (center_u + half_u, v_pos),
                (center_u, v_pos + half_v),
                (center_u - half_u, v_pos),
            ))

        def draw(class_name: str, is_primary: bool, v_pos: float, on_left: bool) -> None:
            if not SCALE_MIN_V <= v_pos <= SCALE_MAX_V:
                return
            fill, _ = self._class_style(class_name)
            size_u = 0.0221 if is_primary else 0.0156
            half_u = size_u * 0.8
            half_v = size_u * self._monitor_aspect * 0.8
            center_u = (0.008 + half_u) if on_left else (0.992 - half_u)
            painter.save()
            painter.setOpacity(1.0 if is_primary else self._secondary_opacity)
            painter.setPen(outline_pen)
            painter.setBrush(QBrush(fill))
            painter.drawPolygon(diamond(center_u, v_pos, half_u, half_v))
            painter.restore()

        for target in frame.targets:
            if 0.0 <= target.distance <= max_d:
                v_pos = DISTANCE_SCALE_ZERO_V - target.distance * DISTANCE_SCALE_V_PER_M
                draw(target.vehicle_class, target.rank == 0, v_pos, on_left=True)

        # Nearest gap is drawn last (on top) and at full size
        for idx in range(len(frame.rtg_markers) - 1, -1, -1):
            marker = frame.rtg_markers[idx]
            if 0.0 <= marker.time_gap <= max_t:
                v_pos = RTG_SCALE_ZERO_V - marker.time_gap * RTG_SCALE_V_PER_S
                draw(marker.vehicle_class, idx == 0, v_pos, on_left=False)

    def _draw_target_marker(
        self,
        painter: QPainter,
        map_pt: Callable[[float, float], QPointF],
        target: TrackedTarget,
        stroke_scale: float,
        lcd_buf_h: int,
    ) -> None:
        """Draw Bosch CAS-M marker (Chevron or Triangle) anchored over the approaching car's roof."""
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

        opacity = 1.0 if is_primary else self._secondary_opacity

        painter.save()
        painter.setOpacity(opacity)

        pen_w = max(self._outline_width * stroke_scale, 1.0)
        pen_outline = QPen(border_col, pen_w, Qt.SolidLine, Qt.FlatCap, Qt.MiterJoin)

        u = target.u
        v_pin = target.v
        v_body = target.display_v

        show_badge = (
            self.wcfg["show_class_badge"]
            and self._color_mode != COLOR_MODE_PURE_THREAT
            and (target.is_faster_class or not self.wcfg["show_class_tag_only_for_faster_class"])
        )
        pin_fill = class_col if (show_badge and self._color_mode != COLOR_MODE_CLASS_FILL) else fill_col

        if self._marker_style == MARKER_STYLE_TRIANGLE:
            # Clean downward-pointing solid triangle hovering directly over the car roof
            half_w = 0.044 * s
            tri_h = 0.104 * s * aspect
            v_apex = v_body
            if v_pin - v_apex > 0.015:
                painter.setPen(QPen(self._color_outline, max(pen_w * 0.9, 1.0), Qt.SolidLine, Qt.FlatCap))
                painter.drawLine(map_pt(u, v_apex), map_pt(u, v_pin))

            tri_uv = (
                (u, v_apex),
                (u + half_w, v_apex - tri_h),
                (u - half_w, v_apex - tri_h),
            )
            painter.setPen(pen_outline)
            painter.setBrush(QBrush(fill_col))
            painter.drawPolygon(self._poly(map_pt, tri_uv))

            if show_badge and class_alias:
                self._draw_class_tag(painter, map_pt, u, v_apex - tri_h - 0.026, class_alias, class_col, lcd_buf_h)
        else:
            # Bosch CAS-M V-chevron + short vertical stem + compact roof anchor diamond
            pin_u = 0.0075 * s
            pin_v = pin_u * aspect
            half_w = 0.072 * s
            tip_v = v_body - pin_v * 3.8
            stem_top = map_pt(u, tip_v)
            stem_bot = map_pt(u, v_pin - pin_v)

            painter.setPen(QPen(self._color_outline, max(pen_w * 0.95, 1.0), Qt.SolidLine, Qt.FlatCap))
            painter.drawLine(stem_top, stem_bot)

            wing_drop = 0.064 * s * aspect
            wing_thick = 0.044 * s * aspect
            notch_drop = 0.048 * s * aspect
            chevron_uv = (
                (u, tip_v),
                (u + half_w, tip_v - wing_drop),
                (u + half_w, tip_v - wing_drop - wing_thick),
                (u, tip_v - wing_drop - wing_thick + notch_drop),
                (u - half_w, tip_v - wing_drop - wing_thick),
                (u - half_w, tip_v - wing_drop),
            )
            painter.setPen(pen_outline)
            painter.setBrush(QBrush(fill_col))
            painter.drawPolygon(self._poly(map_pt, chevron_uv))

            diamond_pin = self._poly(map_pt, (
                (u, v_pin - pin_v),
                (u + pin_u, v_pin),
                (u, v_pin + pin_v),
                (u - pin_u, v_pin),
            ))
            painter.setPen(QPen(self._color_outline, max(pen_w * 0.85, 1.0)))
            painter.setBrush(QBrush(pin_fill))
            painter.drawPolygon(diamond_pin)

            if show_badge and class_alias:
                top_v = tip_v - wing_drop - wing_thick
                self._draw_class_tag(painter, map_pt, u, top_v - 0.025, class_alias, class_col, lcd_buf_h)

        painter.restore()

    def _draw_class_tag(
        self,
        painter: QPainter,
        map_pt: Callable[[float, float], QPointF],
        u: float,
        v: float,
        alias: str,
        class_col: QColor,
        lcd_buf_h: int = 0,
    ) -> None:
        """Draw compact multiclass badge (e.g. HY, LMP2) scaled to LCD or screen resolution."""
        if not alias:
            return
        pt = map_pt(u, v)  # no clamp: the tag moves with its marker and is clipped by the bezel
        painter.save()
        if lcd_buf_h > 0:
            font = QFont(self._font_badge)
            font.setPixelSize(max(int(round(lcd_buf_h * 0.068)), 8))
            pad_x = max(int(round(lcd_buf_h * 0.018)), 2)
            pad_y = 1
            border_w = 1.0
        else:
            font = self._font_badge
            pad_x = 5
            pad_y = 1
            border_w = 1.4

        painter.setFont(font)
        fm = QFontMetrics(font)
        tw = fm.horizontalAdvance(alias)
        th = fm.height()
        rect = QRectF(
            pt.x() - tw * 0.5 - pad_x,
            pt.y() - th * 0.5 - pad_y,
            tw + pad_x * 2,
            th + pad_y * 2,
        )
        painter.setPen(QPen(self._color_outline, border_w))
        painter.setBrush(QBrush(class_col))
        if lcd_buf_h > 0:
            painter.drawRect(rect)
        else:
            painter.drawRoundedRect(rect, 3.0, 3.0)
        luma = 0.299 * class_col.red() + 0.587 * class_col.green() + 0.114 * class_col.blue()
        painter.setPen(QColor("#101010") if luma > 145 else QColor("#ECEFF4"))
        painter.drawText(rect, Qt.AlignCenter, alias)
        painter.restore()

    def _draw_side_arrows(
        self,
        painter: QPainter,
        map_pt: Callable[[float, float], QPointF],
        frame: RearRadarFrame,
        flash_on: bool,
        stroke_scale: float,
    ) -> None:
        """Draw unified left/right arrows (supports 3-wide).

        Flashing overtake color = faster car committing to a pass. Flashing side color = car
        just joined my side. Steady = car still at my side (red very close, orange further out).
        """
        sa = frame.side_arrows
        if sa.left_mode == SIDE_ARROW_NONE and sa.right_mode == SIDE_ARROW_NONE:
            return

        show_overtake = bool(self.wcfg["show_overtake_arrow"])
        show_blind = bool(self.wcfg["show_blind_spot_indicator"])
        if not show_overtake and not show_blind:
            return

        s = self._overtake_scale
        v_mid = 0.21
        half_shaft = 0.026 * s
        half_head = 0.084 * s
        head_len = 0.105 * s

        sides = (
            (OVERTAKE_LEFT, sa.left_mode, sa.left_blind_level, sa.left_class),
            (OVERTAKE_RIGHT, sa.right_mode, sa.right_blind_level, sa.right_class),
        )

        for direction, mode, blind_level, class_name in sides:
            if mode == SIDE_ARROW_NONE:
                continue

            if mode == SIDE_ARROW_OVERTAKE:
                if not show_overtake:
                    if blind_level != BLIND_NONE and show_blind:
                        mode = SIDE_ARROW_SIDE_BY_SIDE
                    else:
                        continue
            elif not show_blind:
                continue

            # Flashing for active overtake and for a car that just joined my side, steady after
            if mode in (SIDE_ARROW_OVERTAKE, SIDE_ARROW_SIDE_FLASH) and self._flash_enabled and not flash_on:
                continue

            if direction == OVERTAKE_LEFT:
                tip_u = 0.065
                tail_u = min(0.065 + 0.34 * s, 0.44)
                neck_u = min(tip_u + head_len, tail_u - 0.04)
            else:
                tip_u = 0.935
                tail_u = max(0.935 - 0.34 * s, 0.56)
                neck_u = max(tip_u - head_len, tail_u + 0.04)

            arrow_uv = (
                (tip_u, v_mid),
                (neck_u, v_mid - half_head),
                (neck_u, v_mid - half_shaft),
                (tail_u, v_mid - half_shaft),
                (tail_u, v_mid + half_shaft),
                (neck_u, v_mid + half_shaft),
                (neck_u, v_mid + half_head),
            )

            if mode == SIDE_ARROW_OVERTAKE:
                base_col = self._color_overtake
            elif blind_level == BLIND_CRITICAL:
                base_col = self._color_blind_critical
            else:
                base_col = self._color_blind_nearby

            fill_col = base_col
            border_col = self._color_outline
            if self._color_mode == COLOR_MODE_CLASS_FILL and class_name:
                fill_col, _ = self._class_style(class_name)
                border_col = base_col

            painter.save()
            pen = QPen(border_col, max(self._outline_width * 1.05 * stroke_scale, 1.1), Qt.SolidLine, Qt.FlatCap, Qt.MiterJoin)
            painter.setPen(pen)
            painter.setBrush(QBrush(fill_col))
            painter.drawPolygon(self._poly(map_pt, arrow_uv))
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

    def _draw_debug_border(self, painter: QPainter) -> None:
        """Draw temporary debug border on left, bottom and right quad edges (unclipped)."""
        # Top edge (TL->TR) is intentionally skipped: tools/fit_dash_motion.py measures
        # the real monitor top bezel edge in screenshots, and a bright line there
        # would be detected as the bezel.
        tl, tr, br, bl = (QPointF(x, y) for x, y in self._local_quad)
        painter.save()
        # Dashed: the gaps let tools/fit_dash_motion.py see the real screen edge behind the line
        pen = QPen(self._color_debug_border, 2.0, Qt.CustomDashLine)
        pen.setDashPattern([4.0, 8.0])
        painter.setPen(pen)
        painter.drawLine(bl, tl)
        painter.drawLine(br, bl)
        painter.drawLine(tr, br)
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
