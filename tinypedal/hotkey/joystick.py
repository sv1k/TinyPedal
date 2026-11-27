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
Steering wheel / joystick / button-box hotkey reader (Windows winmm.dll)

Supports up to 16 connected HID/DirectInput game controllers, 32 buttons
and 4-way POV hat (funky switch / D-pad) per controller with zero external
dependencies.
"""

from __future__ import annotations

import ctypes
from typing import Iterable, Tuple

from ..constant import PLATFORM

# Disjoint virtual code range above Windows VK codes (0..255)
JOY_CODE_BASE = 0x10000
JOY_DEVICE_STRIDE = 0x100
JOY_MAX_DEVICES = 16
JOY_MAX_BUTTONS = 32
JOY_POV_OFFSET = 32
JOY_POV_NAMES: Tuple[str, ...] = ("up", "right", "down", "left")

# Windows winmm constants
JOYERR_NOERROR = 0
JOY_RETURNPOV = 0x00000040
JOY_RETURNBUTTONS = 0x00000080
JOY_RETURN_BTN_POV = JOY_RETURNBUTTONS | JOY_RETURNPOV
JOY_POVCENTERED = 65535


def is_joy_code(code: int) -> bool:
    """Return True if key code belongs to the joystick / steering wheel range."""
    return code >= JOY_CODE_BASE


def encode_joy_button(joy_id: int, btn_idx: int) -> int:
    """Encode 0-based joy_id (0..15) and 0-based btn_idx (0..31) into virtual code."""
    return JOY_CODE_BASE + joy_id * JOY_DEVICE_STRIDE + btn_idx


def encode_joy_pov(joy_id: int, pov_idx: int) -> int:
    """Encode 0-based joy_id (0..15) and POV index (0=up, 1=right, 2=down, 3=left)."""
    return JOY_CODE_BASE + joy_id * JOY_DEVICE_STRIDE + JOY_POV_OFFSET + pov_idx


def decode_joy_code(code: int) -> Tuple[int, int]:
    """Decode virtual code back into (joy_id, input_idx), where 0..31=button, 32..35=POV."""
    offset = code - JOY_CODE_BASE
    return offset // JOY_DEVICE_STRIDE, offset % JOY_DEVICE_STRIDE


def joy_input_name(joy_id: int, input_idx: int) -> str:
    """Return canonical shortcut key name such as 'joy1_btn5' or 'joy1_pov_up'."""
    dev = joy_id + 1
    if 0 <= input_idx < JOY_MAX_BUTTONS:
        return f"joy{dev}_btn{input_idx + 1}"
    pov_idx = input_idx - JOY_POV_OFFSET
    if 0 <= pov_idx < len(JOY_POV_NAMES):
        return f"joy{dev}_pov_{JOY_POV_NAMES[pov_idx]}"
    return ""


def joy_keymap_general() -> dict[str, int]:
    """Generate canonical name -> virtual code map for all steering wheel / joystick inputs."""
    mapping: dict[str, int] = {}
    for joy_id in range(JOY_MAX_DEVICES):
        for btn_idx in range(JOY_MAX_BUTTONS):
            mapping[joy_input_name(joy_id, btn_idx)] = encode_joy_button(joy_id, btn_idx)
        for pov_idx in range(len(JOY_POV_NAMES)):
            mapping[joy_input_name(joy_id, JOY_POV_OFFSET + pov_idx)] = encode_joy_pov(joy_id, pov_idx)
    return mapping


def pov_to_mask(dw_pov: int) -> int:
    """Convert Windows dwPOV (hundredths of degree, 65535=centered) into 4-bit U/R/D/L mask."""
    if dw_pov >= 36000 or dw_pov == JOY_POVCENTERED:
        return 0
    # 4 cardinal 90-degree sectors (diagonals set adjacent bits cleanly)
    mask = 0
    if dw_pov <= 4500 or dw_pov >= 31500:
        mask |= 1 << 0  # up
    if 4500 <= dw_pov <= 13500:
        mask |= 1 << 1  # right
    if 13500 <= dw_pov <= 22500:
        mask |= 1 << 2  # down
    if 22500 <= dw_pov <= 31500:
        mask |= 1 << 3  # left
    return mask


# Windows winmm ctypes structures
class _JOYINFOEX(ctypes.Structure):
    _fields_ = [
        ("dwSize", ctypes.c_uint32),
        ("dwFlags", ctypes.c_uint32),
        ("dwXpos", ctypes.c_uint32),
        ("dwYpos", ctypes.c_uint32),
        ("dwZpos", ctypes.c_uint32),
        ("dwRpos", ctypes.c_uint32),
        ("dwUpos", ctypes.c_uint32),
        ("dwVpos", ctypes.c_uint32),
        ("dwButtons", ctypes.c_uint32),
        ("dwButtonNumber", ctypes.c_uint32),
        ("dwPOV", ctypes.c_uint32),
        ("dwReserved1", ctypes.c_uint32),
        ("dwReserved2", ctypes.c_uint32),
    ]


class _JOYCAPSW(ctypes.Structure):
    _fields_ = [
        ("wMid", ctypes.c_uint16),
        ("wPid", ctypes.c_uint16),
        ("szPname", ctypes.c_wchar * 32),
        ("wXmin", ctypes.c_uint32),
        ("wXmax", ctypes.c_uint32),
        ("wYmin", ctypes.c_uint32),
        ("wYmax", ctypes.c_uint32),
        ("wZmin", ctypes.c_uint32),
        ("wZmax", ctypes.c_uint32),
        ("wNumButtons", ctypes.c_uint32),
        ("wPeriodMin", ctypes.c_uint32),
        ("wPeriodMax", ctypes.c_uint32),
        ("wRmin", ctypes.c_uint32),
        ("wRmax", ctypes.c_uint32),
        ("wUmin", ctypes.c_uint32),
        ("wUmax", ctypes.c_uint32),
        ("wVmin", ctypes.c_uint32),
        ("wVmax", ctypes.c_uint32),
        ("wCaps", ctypes.c_uint32),
        ("wMaxAxes", ctypes.c_uint32),
        ("wNumAxes", ctypes.c_uint32),
        ("wMaxButtons", ctypes.c_uint32),
        ("szRegKey", ctypes.c_wchar * 32),
        ("szOEMVxD", ctypes.c_wchar * 260),
    ]


class WinJoystickReader:
    """Polls Windows game controllers (steering wheels / button boxes) via winmm.dll."""

    def __init__(self, poll_fn=None, max_devices: int | None = None) -> None:
        self._poll_fn = poll_fn
        self._winmm = None
        self._info = _JOYINFOEX()
        self._info.dwSize = ctypes.sizeof(_JOYINFOEX)
        self._info.dwFlags = JOY_RETURN_BTN_POV

        if poll_fn is None and PLATFORM.WINDOWS:
            try:
                self._winmm = ctypes.windll.winmm
                num_devs = int(self._winmm.joyGetNumDevs())
                self._max_devices = min(max(num_devs, 0), JOY_MAX_DEVICES)
            except (AttributeError, OSError):
                self._winmm = None
                self._max_devices = 0
        elif max_devices is not None:
            self._max_devices = min(max(max_devices, 0), JOY_MAX_DEVICES)
        else:
            self._max_devices = 0

        # Cached state per joy_id: (buttons_32bit_mask, pov_4bit_mask)
        self._state: dict[int, Tuple[int, int]] = {}
        self._prev_state: dict[int, Tuple[int, int]] = {}

    def _read_raw_device(self, joy_id: int) -> Tuple[int, int] | None:
        """Read (buttons_mask, pov_mask) for one device, or None if disconnected."""
        if self._poll_fn is not None:
            return self._poll_fn(joy_id)
        if self._winmm is None:
            return None
        info = self._info
        info.dwFlags = JOY_RETURN_BTN_POV
        res = self._winmm.joyGetPosEx(joy_id, ctypes.byref(info))
        if res != JOYERR_NOERROR:
            return None
        return int(info.dwButtons), pov_to_mask(int(info.dwPOV))

    def poll_devices(self, joy_ids: Iterable[int] | None = None) -> None:
        """Poll selected devices (or all connected devices) and update previous state for edge detection."""
        ids = range(self._max_devices) if joy_ids is None else joy_ids
        for joy_id in ids:
            if not (0 <= joy_id < JOY_MAX_DEVICES):
                continue
            prev = self._state.get(joy_id, (0, 0))
            self._prev_state[joy_id] = prev
            raw = self._read_raw_device(joy_id)
            if raw is None:
                self._state[joy_id] = (0, 0)
            else:
                self._state[joy_id] = raw

    def snapshot_baseline(self) -> None:
        """Capture current held buttons as baseline so already-ON toggle switches won't trigger."""
        self.poll_devices()
        self._prev_state = dict(self._state)

    def is_pressed(self, code: int) -> bool:
        """Return True if joystick button/POV code is currently pressed in cached poll state."""
        joy_id, input_idx = decode_joy_code(code)
        btns, pov = self._state.get(joy_id, (0, 0))
        if input_idx < JOY_MAX_BUTTONS:
            return bool(btns & (1 << input_idx))
        pov_idx = input_idx - JOY_POV_OFFSET
        if 0 <= pov_idx < len(JOY_POV_NAMES):
            return bool(pov & (1 << pov_idx))
        return False

    def is_just_pressed(self, code: int) -> bool:
        """Return True only on rising edge (OFF -> ON) since the previous poll."""
        joy_id, input_idx = decode_joy_code(code)
        btns, pov = self._state.get(joy_id, (0, 0))
        p_btns, p_pov = self._prev_state.get(joy_id, (0, 0))
        if input_idx < JOY_MAX_BUTTONS:
            bit = 1 << input_idx
            return bool((btns & bit) and not (p_btns & bit))
        pov_idx = input_idx - JOY_POV_OFFSET
        if 0 <= pov_idx < len(JOY_POV_NAMES):
            bit = 1 << pov_idx
            return bool((pov & bit) and not (p_pov & bit))
        return False

    def detect_new_press_name(self) -> str:
        """Poll all devices and return the canonical key name of any newly pressed wheel button/POV."""
        self.poll_devices()
        for joy_id in range(self._max_devices):
            btns, pov = self._state.get(joy_id, (0, 0))
            p_btns, p_pov = self._prev_state.get(joy_id, (0, 0))
            rising_btns = btns & ~p_btns
            if rising_btns:
                for btn_idx in range(JOY_MAX_BUTTONS):
                    if rising_btns & (1 << btn_idx):
                        return joy_input_name(joy_id, btn_idx)
            rising_pov = pov & ~p_pov
            if rising_pov:
                for pov_idx in range(len(JOY_POV_NAMES)):
                    if rising_pov & (1 << pov_idx):
                        return joy_input_name(joy_id, JOY_POV_OFFSET + pov_idx)
        return ""

    def list_connected_devices(self) -> list[Tuple[int, str]]:
        """Return [(joy_id, device_name), ...] for every currently connected game controller."""
        devices: list[Tuple[int, str]] = []
        if self._winmm is None:
            return devices
        caps = _JOYCAPSW()
        caps_size = ctypes.sizeof(_JOYCAPSW)
        for joy_id in range(self._max_devices):
            if self._read_raw_device(joy_id) is None:
                continue
            name = f"Controller {joy_id + 1}"
            try:
                if self._winmm.joyGetDevCapsW(joy_id, ctypes.byref(caps), caps_size) == JOYERR_NOERROR:
                    raw_name = caps.szPname.strip()
                    if raw_name:
                        name = raw_name
            except Exception:
                pass
            devices.append((joy_id, name))
        return devices
