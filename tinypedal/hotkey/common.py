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
Hotkey function
"""

from __future__ import annotations

from itertools import chain
from typing import Callable, Iterable, Mapping

from ..constant import PLATFORM
from .joystick import WinJoystickReader, decode_joy_code, is_joy_code
from .keymap import KEYMAP


class InputStateReader:
    """Unified keyboard (GetAsyncKeyState) + steering wheel/joystick (winmm) reader."""

    def __init__(self, key_fn: Callable[[int], int], joystick: WinJoystickReader) -> None:
        self._key_fn = key_fn
        self.joystick = joystick

    def __call__(self, code: int) -> int:
        if is_joy_code(code):
            return 1 if self.joystick.is_pressed(code) else 0
        return self._key_fn(code)

    def poll_joysticks(self, key_codes: Iterable[int]) -> None:
        """Poll only the unique joystick device IDs referenced by active bindings."""
        joy_ids = {decode_joy_code(code)[0] for code in key_codes if is_joy_code(code)}
        if joy_ids:
            self.joystick.poll_devices(joy_ids)

    def is_joy_rising_edge(self, key_codes: Iterable[int]) -> bool:
        """Return True if any joystick code in key_codes transitioned OFF -> ON this tick."""
        return any(self.joystick.is_just_pressed(code) for code in key_codes if is_joy_code(code))

    def snapshot_joysticks(self) -> None:
        """Record currently held wheel/joystick buttons so always-ON switches won't falsely trigger."""
        self.joystick.snapshot_baseline()

    def detect_new_joy_press(self) -> str:
        """Poll all connected controllers and return canonical name of any freshly pressed button/POV."""
        return self.joystick.detect_new_press_name()

    def list_connected_joysticks(self) -> list[tuple[int, str]]:
        """List connected Windows game controllers (steering wheels, button boxes, gamepads)."""
        return self.joystick.list_connected_devices()


def sort_key_codes(
    available_commands: Iterable[tuple[int, ...]],
    key_modifier: Mapping[str, int] = KEYMAP.MODIFIER,
) -> tuple[int, ...]:
    """Sort available key codes in order - modifiers > keys"""
    all_keys = set(chain(*(_keys for _keys in available_commands)))
    all_modifiers = set(key_modifier.values())
    keys_only = tuple(all_keys - all_modifiers)
    modifiers_only = tuple(
        _mod for _mod in key_modifier.values()
        if _mod in all_keys
    )
    return modifiers_only + keys_only


def format_hotkey_name(name: str, notset: str = "", delimiter: str = "+") -> str:
    """Format hotkey name for display"""
    return name.replace("_", " ").replace("+", delimiter).title() if name else notset


def modifier_priority(key: str) -> int:
    """Get modifier key priority - 0=ctrl, 1=shift, 2=alt"""
    if "ctrl" in key:
        return 0
    if "shift" in key:
        return 1
    if "alt" in key:
        return 2
    return 0


def get_key_state_function() -> InputStateReader:
    """Platform specific unified keyboard + steering wheel 'get key state' reader"""
    if PLATFORM.WINDOWS:
        from ctypes import windll

        return InputStateReader(windll.user32.GetAsyncKeyState, WinJoystickReader())
    return InputStateReader(_get_key_state_linux, WinJoystickReader())


def refresh_keystate(get_key_state: Callable[[int], int]) -> None:
    """Refresh and clean up key & joystick state"""
    if PLATFORM.WINDOWS:
        _refresh_keystate_win(get_key_state)
    else:
        _refresh_keystate_linux(get_key_state)
    if isinstance(get_key_state, InputStateReader):
        get_key_state.snapshot_joysticks()


def validate_hotkey(
    key_string: str,
    key_general: Mapping[str, int] = KEYMAP.GENERAL,
    key_modifier: Mapping[str, int] = KEYMAP.MODIFIER,
    delimiter: str = "+",
) -> str:
    """Validate hotkey from string - ex. 'ctrl+alt+space' is valid"""
    if not key_string:
        return key_string
    key_split = key_string.split(delimiter)
    max_index = len(key_split) - 1
    output_combo = []
    for idx, key in enumerate(key_split):
        if idx < max_index:  # get modifier (optional)
            if key not in key_modifier:
                continue
        else:  # get general key (invalid if not found)
            if key not in key_general:
                return ""
        output_combo.append(key)
    return "+".join(output_combo)


def load_hotkey(
    key_string: str,
    key_general: Mapping[str, int] = KEYMAP.GENERAL,
    key_modifier: Mapping[str, int] = KEYMAP.MODIFIER,
    delimiter: str = "+",
) -> tuple[int, ...]:
    """Load hotkey string and export as key code sequence"""
    if not key_string:
        return ()
    key_split = key_string.split(delimiter)
    max_index = len(key_split) - 1
    output_combo = []
    for idx, key in enumerate(key_split):
        if idx < max_index:
            code = key_modifier.get(key)
            if code is None:
                continue
        else:
            code = key_general.get(key)
            if code is None:  # invalid combo
                return ()
        output_combo.append(code)
    return tuple(output_combo)


def set_hotkey_win(
    get_key_state: Callable[[int], int],
    key_general: Mapping[str, int] = KEYMAP.GENERAL,
    key_modifier: Mapping[str, int] = KEYMAP.MODIFIER,
) -> tuple[str, ...]:
    """Set hotkey string (supports keyboard keys, modifiers, and steering wheel / joystick buttons)"""
    key_combo = [""] * 4  # Ctrl, Shift, Alt, Key/WheelButton
    # Key state: 0=off, 1=pressed, <1=down
    # Assign mod key
    for key, code in key_modifier.items():
        priority = modifier_priority(key)
        if get_key_state(code) != 0:
            key_combo[priority] = key
        else:  # remove if not pressed
            key_combo[priority] = ""
    # Check fresh steering wheel / joystick button or POV press first (rising-edge only!)
    if isinstance(get_key_state, InputStateReader):
        joy_key = get_key_state.detect_new_joy_press()
        if joy_key:
            key_combo[-1] = joy_key
            return tuple(key_combo)
    # Assign common keyboard key
    for key, code in key_general.items():
        if is_joy_code(code):
            continue
        if get_key_state(code) != 0:
            key_combo[-1] = key
            return tuple(key_combo)
    return ()


# Private
def _get_key_state_linux(key_code: int) -> int:
    """Get key state - Linux (placeholder)"""
    return 0


def _refresh_keystate_win(get_key_state: Callable[[int], int]) -> None:
    """Refresh and clean up key state - Windows"""
    for idx in range(255):
        get_key_state(idx)


def _refresh_keystate_linux(get_key_state: Callable[[int], int]) -> None:
    """Refresh and clean up key state - Linux (placeholder)"""
