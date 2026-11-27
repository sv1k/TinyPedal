"""
Unit tests for steering wheel / joystick hotkey encoding, POV decoding,
rising-edge detection, stuck toggle-switch immunity, and hotkey validation/loading.
"""

from __future__ import annotations

import sys
import unittest

sys.path.append(".")
sys.path.append("thirdparty")

from tinypedal.hotkey.common import (
    InputStateReader,
    format_hotkey_name,
    load_hotkey,
    set_hotkey_win,
    validate_hotkey,
)
from tinypedal.hotkey.joystick import (
    JOY_POVCENTERED,
    WinJoystickReader,
    decode_joy_code,
    encode_joy_button,
    encode_joy_pov,
    is_joy_code,
    joy_input_name,
    joy_keymap_general,
    pov_to_mask,
)
from tinypedal.hotkey.keymap import _win_keymap_general, _win_keymap_modifier


class TestJoystickHotkeys(unittest.TestCase):
    """Verify wheel/joystick button encoding, POV hats, rising-edge, and shortcut parsing."""

    def test_encode_decode_and_keymap_disjoint_from_vk(self):
        keymap = joy_keymap_general()
        self.assertEqual(len(keymap), 16 * 36)
        self.assertIn("joy1_btn1", keymap)
        self.assertIn("joy1_btn32", keymap)
        self.assertIn("joy16_pov_left", keymap)

        code_b = encode_joy_button(0, 4)  # joy1_btn5
        self.assertTrue(is_joy_code(code_b))
        self.assertFalse(is_joy_code(65))  # keyboard 'A'
        self.assertEqual(decode_joy_code(code_b), (0, 4))
        self.assertEqual(joy_input_name(0, 4), "joy1_btn5")
        self.assertEqual(keymap["joy1_btn5"], code_b)

        code_p = encode_joy_pov(2, 1)  # joy3_pov_right
        self.assertEqual(decode_joy_code(code_p), (2, 33))
        self.assertEqual(joy_input_name(2, 33), "joy3_pov_right")
        self.assertEqual(keymap["joy3_pov_right"], code_p)

    def test_pov_hat_decoding(self):
        self.assertEqual(pov_to_mask(JOY_POVCENTERED), 0)
        self.assertEqual(pov_to_mask(0), 1 << 0)       # up
        self.assertEqual(pov_to_mask(9000), 1 << 1)    # right
        self.assertEqual(pov_to_mask(18000), 1 << 2)   # down
        self.assertEqual(pov_to_mask(27000), 1 << 3)   # left
        self.assertEqual(pov_to_mask(4500), (1 << 0) | (1 << 1))  # up+right

    def test_validate_and_load_wheel_hotkeys(self):
        gen = _win_keymap_general()
        mod = _win_keymap_modifier()

        self.assertEqual(validate_hotkey("joy1_btn12", gen, mod), "joy1_btn12")
        self.assertEqual(validate_hotkey("ctrl+joy2_pov_up", gen, mod), "ctrl+joy2_pov_up")
        self.assertEqual(validate_hotkey("joy99_btn1", gen, mod), "")

        self.assertEqual(load_hotkey("joy1_btn12", gen, mod), (encode_joy_button(0, 11),))
        self.assertEqual(
            load_hotkey("ctrl+joy2_pov_up", gen, mod),
            (mod["ctrl"], encode_joy_pov(1, 0)),
        )
        self.assertEqual(format_hotkey_name("joy1_btn12"), "Joy1 Btn12")
        self.assertEqual(format_hotkey_name("joy1_pov_up"), "Joy1 Pov Up")

    def test_rising_edge_and_stuck_toggle_switch_immunity(self):
        # Simulate wheel 0 with toggle switch btn1 stuck ON, and button 5 tapped later
        hw_state = {0: (1 << 0, 0)}  # btn1 already held ON when dialog opens

        reader = WinJoystickReader(poll_fn=lambda jid: hw_state.get(jid), max_devices=2)
        reader.snapshot_baseline()

        # Always-ON toggle switch must NOT trigger binding or rising edge
        self.assertEqual(reader.detect_new_press_name(), "")
        self.assertFalse(reader.is_just_pressed(encode_joy_button(0, 0)))

        # User taps btn5 while btn1 stays ON -> detects ONLY joy1_btn5
        hw_state[0] = ((1 << 0) | (1 << 4), 0)
        self.assertEqual(reader.detect_new_press_name(), "joy1_btn5")
        self.assertTrue(reader.is_just_pressed(encode_joy_button(0, 4)))

        # Next tick while btn5 is still held -> rising edge is False (no double-fire!)
        self.assertEqual(reader.detect_new_press_name(), "")
        self.assertFalse(reader.is_just_pressed(encode_joy_button(0, 4)))
        self.assertTrue(reader.is_pressed(encode_joy_button(0, 4)))

        # Release btn5, press POV down -> detects joy1_pov_down cleanly
        hw_state[0] = (1 << 0, 1 << 2)
        self.assertEqual(reader.detect_new_press_name(), "joy1_pov_down")

    def test_set_hotkey_win_captures_wheel_button_via_unified_reader(self):
        gen = _win_keymap_general()
        mod = _win_keymap_modifier()
        hw_state = {0: (0, 0)}
        joy = WinJoystickReader(poll_fn=lambda jid: hw_state.get(jid), max_devices=2)
        joy.snapshot_baseline()
        input_reader = InputStateReader(lambda vk: 0, joy)

        self.assertEqual(set_hotkey_win(input_reader, gen, mod), ())

        hw_state[0] = (1 << 7, 0)  # btn8 on joy1
        combo = set_hotkey_win(input_reader, gen, mod)
        self.assertEqual(combo, ("", "", "", "joy1_btn8"))


if __name__ == "__main__":
    unittest.main()
