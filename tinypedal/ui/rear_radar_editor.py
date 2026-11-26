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
Rear-view monitor radar per-car profile editor
"""

from __future__ import annotations

import time

from PySide2.QtCore import Qt
from PySide2.QtWidgets import (
    QCheckBox,
    QHBoxLayout,
    QHeaderView,
    QMessageBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from .. import api, app_signal, cfg, wctrl
from ..constant import CONFIG
from ..setting.default_rear_radar import new_rear_radar_profile
from ._common import BaseEditor, CompactButton, UIScaler

HEADER_PROFILES = ("Car Model", "Enabled", "Screen", "HFOV (°)", "Pitch (°)")


class RearRadarProfileEditor(BaseEditor):
    """Per-car rear-view monitor radar profile editor"""

    def __init__(self, parent):
        super().__init__(parent)
        self.set_utility_title("Rear Radar Profile Editor")
        self.setMinimumSize(UIScaler.size(40), UIScaler.size(28))

        self.profiles_temp = {
            name: new_rear_radar_profile(source=data)
            for name, data in cfg.user.rear_radar_profiles.items()
        }

        self.table_profiles = QTableWidget(self)
        self.table_profiles.setColumnCount(len(HEADER_PROFILES))
        self.table_profiles.setHorizontalHeaderLabels(HEADER_PROFILES)
        self.table_profiles.verticalHeader().setVisible(False)
        self.table_profiles.verticalHeader().setSectionResizeMode(QHeaderView.Fixed)
        self.table_profiles.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.table_profiles.horizontalHeader().setSectionResizeMode(1, QHeaderView.Fixed)
        self.table_profiles.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.table_profiles.horizontalHeader().setSectionResizeMode(3, QHeaderView.Fixed)
        self.table_profiles.horizontalHeader().setSectionResizeMode(4, QHeaderView.Fixed)
        self.table_profiles.setColumnWidth(1, UIScaler.size(5))
        self.table_profiles.setColumnWidth(3, UIScaler.size(6))
        self.table_profiles.setColumnWidth(4, UIScaler.size(6))

        self.table_profiles.cellChanged.connect(self.set_modified)
        self.refresh_table()
        self.set_unmodified()

        layout_main = QVBoxLayout()
        layout_main.addWidget(self.table_profiles)
        layout_main.addLayout(self.set_layout_button())
        layout_main.setContentsMargins(self.MARGIN, self.MARGIN, self.MARGIN, self.MARGIN)
        self.setLayout(layout_main)

    def set_layout_button(self):
        """Set button layout"""
        button_add = CompactButton("Add Car")
        button_add.clicked.connect(self.add_profile)

        button_calibrate = CompactButton("Calibrate")
        button_calibrate.clicked.connect(self.calibrate_selected)

        button_dup = CompactButton("Duplicate")
        button_dup.clicked.connect(self.duplicate_selected)

        button_delete = CompactButton("Delete")
        button_delete.clicked.connect(self.delete_profile)

        button_apply = CompactButton("Apply")
        button_apply.clicked.connect(self.applying)

        button_save = CompactButton("Save")
        button_save.clicked.connect(self.saving)

        button_close = CompactButton("Close")
        button_close.clicked.connect(self.close)

        layout_button = QHBoxLayout()
        layout_button.addWidget(button_add)
        layout_button.addWidget(button_calibrate)
        layout_button.addWidget(button_dup)
        layout_button.addWidget(button_delete)
        layout_button.addStretch(1)
        layout_button.addWidget(button_apply)
        layout_button.addWidget(button_save)
        layout_button.addWidget(button_close)
        return layout_button

    def refresh_table(self):
        """Populate table from profiles_temp"""
        self.table_profiles.blockSignals(True)
        self.table_profiles.setRowCount(0)
        for row_index, (model_name, data) in enumerate(sorted(self.profiles_temp.items())):
            self._insert_row(row_index, model_name, data)
        self.table_profiles.blockSignals(False)

    def _insert_row(self, row_index: int, model_name: str, data: dict):
        self.table_profiles.insertRow(row_index)
        self.table_profiles.setItem(row_index, 0, QTableWidgetItem(model_name))

        chk = QCheckBox()
        chk.setChecked(bool(data.get("enabled", True)))
        chk.toggled.connect(self.set_modified)
        wrapper = QWidget()
        hlay = QHBoxLayout(wrapper)
        hlay.addWidget(chk)
        hlay.setAlignment(Qt.AlignCenter)
        hlay.setContentsMargins(0, 0, 0, 0)
        self.table_profiles.setCellWidget(row_index, 1, wrapper)

        item_screen = QTableWidgetItem(str(data.get("screen_name", "")))
        item_screen.setFlags(item_screen.flags() & ~Qt.ItemIsEditable)
        self.table_profiles.setItem(row_index, 2, item_screen)

        self.table_profiles.setItem(row_index, 3, QTableWidgetItem(f"{float(data.get('cam_hfov', 70.0)):.1f}"))
        self.table_profiles.setItem(row_index, 4, QTableWidgetItem(f"{float(data.get('cam_pitch', -2.0)):.2f}"))

    def add_profile(self):
        """Add current active vehicle model (or new placeholder if offline)"""
        current_model = ""
        try:
            current_model = api.read.vehicle.vehicle_model().strip()
        except Exception:
            current_model = ""

        if current_model and not self.is_value_in_table(current_model, self.table_profiles):
            model_name = current_model
        else:
            model_name = self.new_name_increment("New Vehicle Model", self.table_profiles)

        data = new_rear_radar_profile()
        self.profiles_temp[model_name] = data
        row = self.table_profiles.rowCount()
        self.table_profiles.blockSignals(True)
        self._insert_row(row, model_name, data)
        self.table_profiles.blockSignals(False)
        self.table_profiles.setCurrentCell(row, 0)
        self.set_modified()

    def duplicate_selected(self):
        """Duplicate selected car profile"""
        row = self.table_profiles.currentRow()
        if row < 0:
            QMessageBox.warning(self, "Error", "No profile selected.")
            return
        src_name = self.table_profiles.item(row, 0).text().strip()
        self._sync_temp_from_table()
        src = self.profiles_temp.get(src_name)
        if src is None:
            return
        new_name = self.new_name_increment(f"{src_name} Copy", self.table_profiles)
        copied = new_rear_radar_profile(source=src)
        self.profiles_temp[new_name] = copied
        new_row = self.table_profiles.rowCount()
        self.table_profiles.blockSignals(True)
        self._insert_row(new_row, new_name, copied)
        self.table_profiles.blockSignals(False)
        self.table_profiles.setCurrentCell(new_row, 0)
        self.set_modified()

    def delete_profile(self):
        """Delete selected profile rows"""
        selected_rows = {data.row() for data in self.table_profiles.selectedIndexes()}
        if not selected_rows:
            QMessageBox.warning(self, "Error", "No data selected.")
            return
        if not self.confirm_operation(message="<b>Delete selected car profile(s)?</b>"):
            return
        for row_index in sorted(selected_rows, reverse=True):
            self.table_profiles.removeRow(row_index)
        self.set_modified()

    def calibrate_selected(self):
        """Save changes, ensure rear_radar widget is active, and open interactive calibration"""
        row = self.table_profiles.currentRow()
        model_name = ""
        if row >= 0 and self.table_profiles.item(row, 0) is not None:
            model_name = self.table_profiles.item(row, 0).text().strip()
        self.save_setting()

        if not cfg.user.setting["rear_radar"]["enable"]:
            cfg.user.setting["rear_radar"]["enable"] = True
            wctrl.start("rear_radar")
            cfg.save()
            app_signal.refresh.emit(True)

        widget = wctrl.active_modules.get("rear_radar")
        if widget is not None and hasattr(widget, "enter_calibration"):
            widget.enter_calibration(model_override=model_name)

    def applying(self):
        """Save & apply"""
        self.save_setting()

    def saving(self):
        """Save & close"""
        self.save_setting()
        self.accept()

    def _sync_temp_from_table(self):
        """Update profiles_temp from current table edits while preserving quad & extra camera params"""
        old_map = dict(self.profiles_temp)
        updated: dict[str, dict] = {}
        for row in range(self.table_profiles.rowCount()):
            name_item = self.table_profiles.item(row, 0)
            if name_item is None:
                continue
            model_name = name_item.text().strip()
            if not model_name:
                continue
            base = old_map.get(model_name)
            entry = new_rear_radar_profile(source=base)

            cell_w = self.table_profiles.cellWidget(row, 1)
            if cell_w is not None:
                chk = cell_w.findChild(QCheckBox)
                if chk is not None:
                    entry["enabled"] = chk.isChecked()

            try:
                entry["cam_hfov"] = max(float(self.table_profiles.item(row, 3).text()), 10.0)
            except (AttributeError, ValueError):
                pass
            try:
                entry["cam_pitch"] = float(self.table_profiles.item(row, 4).text())
            except (AttributeError, ValueError):
                pass

            updated[model_name] = entry
        self.profiles_temp = updated

    def save_setting(self):
        """Persist profiles to rear_radar_profiles.json and reload rear_radar widget"""
        self._sync_temp_from_table()
        cfg.user.rear_radar_profiles = {
            name: new_rear_radar_profile(source=data)
            for name, data in self.profiles_temp.items()
        }
        cfg.save(0, config_type=CONFIG.TYPE_REAR_RADAR)
        while cfg.is_saving:
            time.sleep(0.01)
        if "rear_radar" in wctrl.active_modules:
            wctrl.reload("rear_radar")
        self.set_unmodified()
