"""
Unit tests for Bosch CAS-M rear-view monitor radar math, 3D kinematics,
homography projection, threat state machine, hysteresis, blind-spot handoff,
hairpin ghost rejection, and profile validation.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import unittest

sys.path.append(".")
sys.path.append("thirdparty")

from tinypedal.process.rear_radar import (
    BLIND_CRITICAL,
    BLIND_NEARBY,
    BLIND_NONE,
    IDENTITY_MAT3,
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
    THREAT_MODE_DISTANCE_TTC,
    THREAT_MODE_SPEED_DELTA,
    THREAT_SAFE,
    CockpitMotionCompensator,
    MotionCompensationConfig,
    MotionCompensationState,
    RearCameraParams,
    RearRadarConfig,
    RearRadarTracker,
    VehicleSample,
    apply_lmu_mirror_compensation,
    apply_motion_to_quad,
    compute_monitor_aspect,
    compute_quad_homography,
    extract_pitch_roll,
    generate_demo_frame,
    is_convex_quad,
    is_faster_vehicle_class,
    local_to_camera_frame,
    make_orientation_matrix_ypr,
    overtake_distance_limit,
    mat3_mul_vec,
    mat3_t_mul_vec,
    project_to_monitor,
    read_lmu_mirror_settings,
    real_time_gap_behind,
)
from tinypedal.setting.default_rear_radar import (
    DEFAULT_QUAD,
    new_rear_radar_profile,
    validate_rear_radar_profiles,
)
from tinypedal.setting.default_widget import WIDGET_DEFAULT
from tinypedal.userfile.rear_radar_log import (
    RearRadarSessionRecorder,
    load_rear_radar_log,
    serialize_frame_record,
)
from tools.analyze_rear_radar_log import analyze_session, replay_frames


def _make_vehicle(
    slot_id: int = 0,
    driver: str = "Driver",
    veh_class: str = "GT3",
    is_player: bool = False,
    in_pit: int = 0,
    t: float = 10.0,
    pos: tuple[float, float, float] = (0.0, 0.0, 0.0),
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    local_vel: tuple[float, float, float] = (0.0, 0.0, -50.0),
    lap_dist: float = 1000.0,
    est_laptime: float = 120.0,
    has_local_vel: bool = True,
    local_rot: tuple[float, float, float] = (0.0, 0.0, 0.0),
    local_accel: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> VehicleSample:
    ori = make_orientation_matrix_ypr(yaw, pitch, roll)
    speed = math.hypot(*local_vel)
    return VehicleSample(
        slot_id=slot_id,
        driver_name=driver,
        vehicle_class=veh_class,
        is_player=is_player,
        in_pit=in_pit,
        elapsed_time=t,
        pos_xyz=pos,
        ori_matrix=ori,
        local_vel=local_vel,
        speed=speed,
        lap_distance=lap_dist,
        estimated_laptime=est_laptime,
        has_local_vel=has_local_vel,
        local_rot=local_rot,
        local_accel=local_accel,
    )


class TestRearRadar3DMathAndHomography(unittest.TestCase):
    """Verify 3D orientation transforms, camera projection, and exact quad homography."""

    def test_orientation_matrix_four_cardinal_headings(self):
        # Local +X = left, +Y = up, +Z = rear (-Z = forward).
        for yaw_deg in (0.0, 90.0, 180.0, -90.0, 37.5):
            m = make_orientation_matrix_ypr(math.radians(yaw_deg))
            # Opponent 20m directly behind and 3m to the player's left in player local space
            v_local = (3.0, 0.5, 20.0)
            v_world = mat3_mul_vec(m, v_local)
            recovered = mat3_t_mul_vec(m, v_world)
            for a, b in zip(v_local, recovered):
                self.assertAlmostEqual(a, b, places=9)

    def test_mirror_flip_left_maps_to_left_of_monitor(self):
        cam = RearCameraParams(
            cam_hfov=70.0, cam_pitch=0.0, cam_yaw=0.0, horizon_offset=0.0, mirror_horizontal=True
        )
        # Car 4m to player's LEFT (+X_left = +4) at 20m behind (+Z_rear = +20)
        x_cam, y_cam, z_cam = local_to_camera_frame(4.0, 0.0, 20.0, cam)
        self.assertLess(x_cam, 0.0)
        u, v, in_fov = project_to_monitor(x_cam, y_cam, z_cam, cam)
        self.assertTrue(in_fov)
        self.assertLess(u, 0.5)
        self.assertAlmostEqual(v, 0.5, places=6)

        # Car 4m to player's RIGHT (-X_left = -4) maps to RIGHT side (u > 0.5)
        x_cam_r, y_cam_r, z_cam_r = local_to_camera_frame(-4.0, 0.0, 20.0, cam)
        u_r, _, _ = project_to_monitor(x_cam_r, y_cam_r, z_cam_r, cam)
        self.assertGreater(u_r, 0.5)
        self.assertAlmostEqual(u + u_r, 1.0, places=6)

    def test_elevation_and_pitch_affect_vertical_projection(self):
        cam = RearCameraParams(cam_hfov=70.0, cam_pitch=0.0, mirror_horizontal=True)
        # Car higher up on a crest (+3m vertical at 20m behind) appears HIGHER (smaller v)
        x_hi, y_hi, z_hi = local_to_camera_frame(0.0, 3.0, 20.0, cam)
        _, v_hi, _ = project_to_monitor(x_hi, y_hi, z_hi, cam)
        # Car lower down in a valley (-3m vertical at 20m behind) appears LOWER (larger v)
        x_lo, y_lo, z_lo = local_to_camera_frame(0.0, -3.0, 20.0, cam)
        _, v_lo, _ = project_to_monitor(x_lo, y_lo, z_lo, cam)
        self.assertLess(v_hi, 0.5)
        self.assertGreater(v_lo, 0.5)

        # Tilting camera DOWN (-5 deg) moves a level car UP in frame (smaller v)
        cam_down = RearCameraParams(cam_hfov=70.0, cam_pitch=-5.0, mirror_horizontal=True)
        xc, yc, zc = local_to_camera_frame(0.0, 0.0, 20.0, cam_down)
        _, v_down, _ = project_to_monitor(xc, yc, zc, cam_down)
        self.assertLess(v_down, 0.5)

    def test_closed_form_homography_trapezoid_exact_corners(self):
        # Angled cockpit monitor trapezoid (like Corvette/Ferrari tilted dash screen)
        quad = (
            (1210.0, 740.0),  # TL
            (1660.0, 765.0),  # TR
            (1690.0, 995.0),  # BR
            (1195.0, 960.0),  # BL
        )
        self.assertTrue(is_convex_quad(quad))
        H = compute_quad_homography(quad)
        self.assertIsNotNone(H)
        assert H is not None

        for (u, v), (ex, ey) in zip(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), quad):
            mx, my = H.map_point(u, v)
            self.assertAlmostEqual(mx, ex, places=7)
            self.assertAlmostEqual(my, ey, places=7)

        # Center point (0.5, 0.5) must lie strictly inside bounding box
        cx, cy = H.map_point(0.5, 0.5)
        self.assertTrue(1210.0 < cx < 1660.0)
        self.assertTrue(765.0 < cy < 960.0)

        # Non-convex bowtie quad must be rejected by is_convex_quad
        bowtie = ((0.0, 0.0), (100.0, 100.0), (100.0, 0.0), (0.0, 100.0))
        self.assertFalse(is_convex_quad(bowtie))

        aspect = compute_monitor_aspect(quad)
        self.assertTrue(1.5 < aspect < 2.5)

    def test_lmu_mirror_size_compensation_and_settings_reader(self):
        base = RearCameraParams(cam_hfov=38.0, cam_vfov=0.0)
        # Exact 64x14 baseline -> unchanged
        same = apply_lmu_mirror_compensation(base, 64.0, 14.0, 64.0, 14.0, monitor_aspect=1.815)
        self.assertAlmostEqual(same.cam_hfov, 38.0, places=4)

        # Height 28 (double height, same width 64) -> widens HFOV to ~69 deg (matching Daytona/Spa!)
        wide = apply_lmu_mirror_compensation(base, 64.0, 28.0, 64.0, 14.0, monitor_aspect=1.815)
        self.assertTrue(66.0 < wide.cam_hfov < 74.0)
        self.assertGreater(wide.cam_vfov, 38.0)

        # Width 96, Height 11 -> wider horizontally than 38 deg, narrower vertically than 21 deg
        stretched = apply_lmu_mirror_compensation(base, 96.0, 11.0, 64.0, 14.0, independent=True, monitor_aspect=1.815)
        self.assertGreater(stretched.cam_hfov, 42.0)
        self.assertLess(stretched.cam_vfov, 19.0)

        # Parse LMU Settings.JSON safely
        with tempfile.TemporaryDirectory() as tmpdir:
            player_dir = os.path.join(tmpdir, "player")
            os.makedirs(player_dir, exist_ok=True)
            with open(os.path.join(player_dir, "Settings.JSON"), "w", encoding="utf-8") as fp:
                fp.write('{"Graphic Options": {"Rearview Width": 64.0, "Rearview Height": 14.0, "Rearview Independent": true}}')
            parsed = read_lmu_mirror_settings(tmpdir, "player")
            self.assertEqual(parsed, (64.0, 14.0, True))

    def test_projection_latency_lead_advances_marker_during_corner_yaw(self):
        cam = RearCameraParams(cam_hfov=38.0, cam_yaw=0.0, cam_offset_x=0.0, cam_offset_z=0.5, horizon_offset=0.0)
        plr = _make_vehicle(
            slot_id=0, is_player=True, pos=(0.0, 0.0, 0.0),
            local_vel=(0.0, 0.0, -40.0), local_rot=(0.0, 0.45, 0.0), t=10.0,
        )
        opp = _make_vehicle(
            slot_id=1, driver="Behind", pos=(0.0, 0.0, 16.0), local_vel=(0.0, 0.0, -40.0), t=10.0,
        )
        f_nolead = RearRadarTracker(RearRadarConfig(projection_latency_lead=0.0)).update(plr, [opp], cam, now_time=10.0)
        f_lead = RearRadarTracker(RearRadarConfig(projection_latency_lead=0.04)).update(plr, [opp], cam, now_time=10.0)
        # Turning right (wy > 0) swings dead-behind car toward RIGHT (higher u) -> lead predicts ahead!
        self.assertGreater(f_lead.targets[0].u, f_nolead.targets[0].u + 0.015)


class TestRearRadarTrackerStateMachine(unittest.TestCase):
    """Verify CAS-M threat levels, overtake arrows, hysteresis, blind-spot, and filtering."""

    def setUp(self) -> None:
        self.cfg = RearRadarConfig()
        self.cam = RearCameraParams(
            cam_hfov=78.0,
            cam_pitch=0.0,
            cam_yaw=0.0,
            cam_offset_x=0.0,
            cam_offset_y=1.0,
            cam_offset_z=0.5,
            horizon_offset=0.0,
            target_height_offset=0.6,
            opponent_half_length=0.0,
            bumper_distance_offset=4.0,
        )

    def test_front_bumper_distance_and_safe_caution_critical_progression(self):
        cfg = RearRadarConfig(velocity_smoothing_tau=0.0, threat_mode=THREAT_MODE_SPEED_DELTA)
        tracker = RearRadarTracker(cfg)
        plr = _make_vehicle(slot_id=0, is_player=True, pos=(0.0, 0.0, 0.0), local_vel=(0.0, 0.0, -50.0), t=10.0)

        # Opponent CG at z=+44m -> bumper_distance_offset=4.0m -> distance = 40.0m
        # +9.0 km/h (+2.5 m/s) < 10 km/h -> THREAT_SAFE (Green)
        opp_safe = _make_vehicle(slot_id=1, driver="Opp1", pos=(0.0, 0.0, 44.0), local_vel=(0.0, 0.0, -52.5), t=10.0)
        frame = tracker.update(plr, [opp_safe], self.cam, now_time=10.0)
        self.assertEqual(len(frame.targets), 1)
        t0 = frame.targets[0]
        self.assertAlmostEqual(t0.distance, 40.0, places=3)
        self.assertEqual(t0.threat_level, THREAT_SAFE)

        # +14.4 km/h (+4.0 m/s) in [10..19.9 km/h] -> THREAT_CAUTION (Yellow)
        opp_caut = _make_vehicle(slot_id=1, driver="Opp1", pos=(0.0, 0.0, 44.0), local_vel=(0.0, 0.0, -54.0), t=10.5)
        frame = tracker.update(plr, [opp_caut], self.cam, now_time=10.5)
        self.assertEqual(frame.targets[0].threat_level, THREAT_CAUTION)

        # +19.4 km/h (+5.4 m/s) still < 20 km/h -> THREAT_CAUTION (Yellow)
        opp_caut_hi = _make_vehicle(slot_id=1, driver="Opp1", pos=(0.0, 0.0, 38.0), local_vel=(0.0, 0.0, -55.4), t=11.0)
        frame = tracker.update(plr, [opp_caut_hi], self.cam, now_time=11.0)
        self.assertEqual(frame.targets[0].threat_level, THREAT_CAUTION)

        # +21.6 km/h (+6.0 m/s) >= 20 km/h within 25m red range -> THREAT_CRITICAL (Red)
        opp_crit = _make_vehicle(slot_id=1, driver="Opp1", pos=(0.0, 0.0, 26.0), local_vel=(0.0, 0.0, -56.0), t=11.5)
        frame = tracker.update(plr, [opp_crit], self.cam, now_time=11.5)
        self.assertEqual(frame.targets[0].threat_level, THREAT_CRITICAL)

        # Distance & TTC optional mode still behaves as expected
        tracker_ttc = RearRadarTracker(RearRadarConfig(velocity_smoothing_tau=0.0, threat_mode=THREAT_MODE_DISTANCE_TTC))
        opp_ttc_caut = _make_vehicle(slot_id=2, driver="Opp2", pos=(0.0, 0.0, 44.0), local_vel=(0.0, 0.0, -65.0), t=10.0)
        f_ttc = tracker_ttc.update(plr, [opp_ttc_caut], self.cam, now_time=10.0)
        self.assertEqual(f_ttc.targets[0].threat_level, THREAT_CAUTION)

    def test_speed_delta_threat_is_capped_by_distance(self):
        """Regression: same-class car far behind closing fast under my braking is not a red/yellow threat."""
        cfg = RearRadarConfig(velocity_smoothing_tau=0.0, hysteresis_hold_time=0.0, hysteresis_margin=0.0)
        plr = _make_vehicle(slot_id=0, is_player=True, pos=(0.0, 0.0, 0.0), local_vel=(0.0, 0.0, -50.0), t=10.0)

        def threat(dist: float, veh_class: str = "GT3", est: float = 120.0) -> int:
            # +40 km/h closing (11.1 m/s), well above the 20 km/h red threshold
            opp = _make_vehicle(
                slot_id=1, driver="Far", veh_class=veh_class, est_laptime=est,
                pos=(0.0, 0.0, dist + 4.0), local_vel=(0.0, 0.0, -61.1), t=10.0,
            )
            return RearRadarTracker(cfg).update(plr, [opp], self.cam, now_time=10.0).targets[0].threat_level

        # Same class: red within 25m, yellow within 40m, green beyond (50m and 80m were red before)
        self.assertEqual(threat(20.0), THREAT_CRITICAL)
        self.assertEqual(threat(35.0), THREAT_CAUTION)
        self.assertEqual(threat(50.0), THREAT_SAFE)
        self.assertEqual(threat(78.0), THREAT_SAFE)

        # Faster class closes quicker: double range (red within 50m, yellow within 80m)
        self.assertEqual(threat(45.0, "Hypercar", 100.0), THREAT_CRITICAL)
        self.assertEqual(threat(70.0, "Hypercar", 100.0), THREAT_CAUTION)
        self.assertEqual(threat(90.0, "Hypercar", 100.0), THREAT_SAFE)

        # Red latched up close drops once the car is out of red range (no stuck red at distance)
        tracker = RearRadarTracker(cfg)
        near = _make_vehicle(slot_id=1, driver="Far", pos=(0.0, 0.0, 24.0), local_vel=(0.0, 0.0, -61.1), t=10.0)
        self.assertEqual(tracker.update(plr, [near], self.cam, now_time=10.0).targets[0].threat_level, THREAT_CRITICAL)
        away = _make_vehicle(slot_id=1, driver="Far", pos=(0.0, 0.0, 36.0), local_vel=(0.0, 0.0, -61.1), t=10.5)
        self.assertEqual(tracker.update(plr, [away], self.cam, now_time=10.5).targets[0].threat_level, THREAT_CAUTION)

    def test_hysteresis_prevents_flicker_on_deescalation(self):
        cfg = RearRadarConfig(hysteresis_hold_time=0.40, velocity_smoothing_tau=0.0)
        tracker = RearRadarTracker(cfg)
        plr = _make_vehicle(slot_id=0, is_player=True, pos=(0.0, 0.0, 0.0), local_vel=(0.0, 0.0, -50.0), t=1.0)

        # Escalate to CRITICAL immediately at t=1.0
        opp_crit = _make_vehicle(slot_id=1, driver="Opp1", pos=(0.0, 0.0, 12.0), local_vel=(0.0, 0.0, -65.0), t=1.0)
        frame1 = tracker.update(plr, [opp_crit], self.cam, now_time=1.0)
        self.assertEqual(frame1.targets[0].threat_level, THREAT_CRITICAL)

        # At t=1.2 (within 0.4s hold), opponent backs off to 45m same speed -> still held CRITICAL
        opp_far = _make_vehicle(slot_id=1, driver="Opp1", pos=(0.0, 0.0, 25.0), local_vel=(0.0, 0.0, -50.0), t=1.2)
        frame2 = tracker.update(plr, [opp_far], self.cam, now_time=1.2)
        self.assertEqual(frame2.targets[0].threat_level, THREAT_CRITICAL)

        # At t=1.6 (after hold expires and well outside margin), cleanly drops to SAFE
        opp_far2 = _make_vehicle(slot_id=1, driver="Opp1", pos=(0.0, 0.0, 35.0), local_vel=(0.0, 0.0, -50.0), t=1.6)
        frame3 = tracker.update(plr, [opp_far2], self.cam, now_time=1.6)
        self.assertEqual(frame3.targets[0].threat_level, THREAT_SAFE)

    def test_overtake_left_and_right_dive_bomb_arrows(self):
        cfg = RearRadarConfig(velocity_smoothing_tau=0.0, overtake_confirm_time=0.12)
        tracker = RearRadarTracker(cfg)
        plr = _make_vehicle(slot_id=0, is_player=True, pos=(0.0, 0.0, 0.0), local_vel=(0.0, 0.0, -50.0), t=5.0)

        # Hypercar 16m behind (CG z=20), 1.2m to player's LEFT (+X=1.2) moving further LEFT (vx_left=+1.5)
        opp_left = _make_vehicle(
            slot_id=2,
            driver="HyperLeft",
            veh_class="Hypercar",
            pos=(1.2, 0.0, 20.0),
            local_vel=(1.5, 0.0, -70.0),
            est_laptime=100.0,
            t=5.0,
        )
        # First tick enters debounce (blocks single-frame spikes)
        frame_deb = tracker.update(plr, [opp_left], self.cam, now_time=5.0)
        self.assertEqual(frame_deb.primary_overtake_dir, OVERTAKE_NONE)
        self.assertIn("debounce", frame_deb.targets[0].overtake_reason)

        # After 0.15s sustained lateral commit -> fires OVERTAKE_LEFT
        frame_l = tracker.update(plr, [opp_left], self.cam, now_time=5.15)
        self.assertEqual(frame_l.primary_overtake_dir, OVERTAKE_LEFT)
        self.assertTrue(frame_l.targets[0].is_faster_class)

        # Separate tracker with zero debounce: Hypercar committing to player's RIGHT (-X=-1.4, vx_left=-1.2)
        cfg_instant = RearRadarConfig(velocity_smoothing_tau=0.0, overtake_confirm_time=0.0)
        tracker_r = RearRadarTracker(cfg_instant)
        opp_right = _make_vehicle(
            slot_id=3,
            driver="HyperRight",
            veh_class="Hypercar",
            pos=(-1.4, 0.0, 20.0),
            local_vel=(-1.2, 0.0, -70.0),
            est_laptime=100.0,
            t=5.0,
        )
        frame_r = tracker_r.update(plr, [opp_right], self.cam, now_time=5.0)
        self.assertEqual(frame_r.primary_overtake_dir, OVERTAKE_RIGHT)

        # Dead-center slipstream -> critical chevron, NO horizontal overtake arrow
        tracker_c = RearRadarTracker(cfg_instant)
        opp_center = _make_vehicle(
            slot_id=4,
            driver="Center",
            pos=(0.0, 0.0, 14.0),
            local_vel=(0.0, 0.0, -70.0),
            t=5.0,
        )
        frame_c = tracker_c.update(plr, [opp_center], self.cam, now_time=5.0)
        self.assertEqual(frame_c.targets[0].threat_level, THREAT_CRITICAL)
        self.assertEqual(frame_c.primary_overtake_dir, OVERTAKE_NONE)

    def test_slow_corner_entry_needs_nose_at_bumper_for_overtake_arrow(self):
        """Regression: slow corner entry (~55 km/h) must not flash for a car 8m back drifting wide."""
        # Predictive arrow for same-class cars (faster-class-only mode off) to exercise the slow gate
        cfg = RearRadarConfig(
            velocity_smoothing_tau=0.0, overtake_confirm_time=0.0, overtake_arrow_faster_class_only=False,
        )
        # Player braked to 55 km/h for a hairpin; car behind 8m back, 1.2m left, moving left, closing fast
        plr = _make_vehicle(slot_id=0, is_player=True, pos=(0.0, 0.0, 0.0), local_vel=(0.0, 0.0, -15.3), t=5.0)
        opp = _make_vehicle(slot_id=1, driver="Late", pos=(1.2, 0.0, 12.0), local_vel=(1.5, 0.0, -21.0), t=5.0)
        frame = RearRadarTracker(cfg).update(plr, [opp], self.cam, now_time=5.0)
        self.assertEqual(frame.primary_overtake_dir, OVERTAKE_NONE)
        self.assertIn("d>3.5m", frame.targets[0].overtake_reason)

        # Same move with its nose at the rear bumper (2.5m) still flashes
        opp_close = _make_vehicle(slot_id=1, driver="Late", pos=(1.2, 0.0, 6.5), local_vel=(1.5, 0.0, -21.0), t=5.0)
        frame_close = RearRadarTracker(cfg).update(plr, [opp_close], self.cam, now_time=5.0)
        self.assertEqual(frame_close.primary_overtake_dir, OVERTAKE_LEFT)

        # At speed (180 km/h) the same 8m move keeps flashing as before
        plr_fast = _make_vehicle(slot_id=0, is_player=True, pos=(0.0, 0.0, 0.0), local_vel=(0.0, 0.0, -50.0), t=5.0)
        opp_fast = _make_vehicle(slot_id=1, driver="Late", pos=(1.2, 0.0, 12.0), local_vel=(1.5, 0.0, -55.7), t=5.0)
        frame_fast = RearRadarTracker(cfg).update(plr_fast, [opp_fast], self.cam, now_time=5.0)
        self.assertEqual(frame_fast.primary_overtake_dir, OVERTAKE_LEFT)

        # Limit ramps 3.5m -> 32m between 70 and 90 km/h; 0 disables the slow gate
        self.assertAlmostEqual(overtake_distance_limit(cfg, 70.0 / 3.6), 3.5)
        self.assertAlmostEqual(overtake_distance_limit(cfg, 80.0 / 3.6), 17.75)
        self.assertAlmostEqual(overtake_distance_limit(cfg, 90.0 / 3.6), 32.0)
        self.assertAlmostEqual(overtake_distance_limit(RearRadarConfig(overtake_slow_speed_kph=0.0), 5.0), 32.0)

    def test_real_time_gap_behind_wraps_lap_and_reaches_target(self):
        self.assertAlmostEqual(real_time_gap_behind(50.0, 48.8, 120.0), 1.2, places=6)
        # Car behind still on previous lap side of start/finish line
        self.assertAlmostEqual(real_time_gap_behind(0.5, 119.0, 120.0), 1.5, places=6)
        self.assertEqual(real_time_gap_behind(10.0, 9.0, 0.0), float("inf"))

        plr = _make_vehicle(slot_id=0, is_player=True, pos=(0.0, 0.0, 0.0), t=10.0)
        opp = _make_vehicle(slot_id=1, driver="Gap", pos=(0.0, 0.0, 30.0), t=10.0)
        opp = VehicleSample(**{**opp.__dict__, "time_gap_behind": 0.62})
        frame = RearRadarTracker(self.cfg).update(plr, [opp], self.cam, now_time=10.0)
        self.assertAlmostEqual(frame.targets[0].time_gap, 0.62, places=6)

    def test_rtg_markers_reach_past_chevron_detection_range(self):
        """RTG diamonds show every car within the scale's time span, even 150-200m back with no chevron."""
        cfg = RearRadarConfig(max_tracked_vehicles=3, rtg_max_vehicles=3, rtg_scale_max=3.0)
        plr = _make_vehicle(slot_id=0, is_player=True, pos=(0.0, 0.0, 0.0), t=10.0)

        def car(slot: int, z: float, gap: float, in_pit: int = 0) -> VehicleSample:
            base = _make_vehicle(slot_id=slot, driver=f"D{slot}", pos=(0.0, 0.0, z), in_pit=in_pit, t=10.0)
            return VehicleSample(**{**base.__dict__, "time_gap_behind": gap})

        opps = [
            car(1, 30.0, 0.55),            # in chevron range
            car(2, 150.0, 2.4),            # beyond the 80m chevron range, inside the 3s scale
            car(3, 195.0, 2.95),           # ~200m back, still on the scale
            car(4, 240.0, 3.6),            # past the scale
            car(5, 60.0, 1.1, in_pit=1),   # pit lane traffic is ignored
            car(6, 110.0, 1.8),
        ]
        frame = RearRadarTracker(cfg).update(plr, opps, self.cam, now_time=10.0)
        self.assertEqual([t.slot_id for t in frame.targets], [1])
        # Nearest gap first, capped to rtg_max_vehicles (own cap, chevrons keep theirs)
        self.assertEqual([m.slot_id for m in frame.rtg_markers], [1, 6, 2])
        self.assertAlmostEqual(frame.rtg_markers[2].time_gap, 2.4)

        frame5 = RearRadarTracker(RearRadarConfig(max_tracked_vehicles=1)).update(plr, opps, self.cam, now_time=10.0)
        self.assertEqual(len(frame5.targets), 1)
        self.assertEqual([m.slot_id for m in frame5.rtg_markers], [1, 6, 2, 3])

    def test_rtg_marker_glides_between_scoring_updates(self):
        """Stepped ~5 Hz scoring gap glides at 60 Hz, snaps on a big jump, and passes through when disabled."""
        tick, step_interval, close_rate = 1.0 / 60.0, 0.2, 0.2  # gap closing 0.2 s per second
        raw_step = close_rate * step_interval

        def run(cfg: RearRadarConfig, gaps_at) -> list[tuple[float, float]]:
            tracker = RearRadarTracker(cfg)
            out = []
            for i in range(int(3.0 / tick)):
                now = 10.0 + i * tick
                raw = gaps_at(i * tick)
                plr = _make_vehicle(slot_id=0, is_player=True, pos=(0.0, 0.0, 0.0), t=now)
                base = _make_vehicle(slot_id=1, driver="D1", pos=(0.0, 0.0, 150.0), t=now)
                opp = VehicleSample(**{**base.__dict__, "time_gap_behind": raw})
                frame = tracker.update(plr, [opp], self.cam, now_time=now)
                self.assertEqual(len(frame.rtg_markers), 1)
                out.append((raw, frame.rtg_markers[0].time_gap))
            return out

        def stepped(t: float) -> float:
            return 2.5 - close_rate * step_interval * math.floor(t / step_interval)

        out = run(RearRadarConfig(rtg_smoothing_time=0.25), stepped)
        self.assertAlmostEqual(out[0][1], out[0][0])  # first sample snaps
        deltas = [b[1] - a[1] for a, b in zip(out, out[1:])]
        self.assertTrue(all(d <= 1e-9 for d in deltas))  # monotone glide toward the closing gap
        self.assertLess(max(-d for d in deltas), raw_step / 4.0)
        self.assertLess(out[-1][1] - (2.5 - close_rate * 3.0), 0.08)  # bounded lag behind the true gap

        # Raw jump > 0.5 s (lap wrap / slot reuse) snaps instead of gliding
        out = run(RearRadarConfig(rtg_smoothing_time=0.25), lambda t: 0.6 if t < 1.0 else 2.4)
        jump_idx = next(i for i, (raw, _) in enumerate(out) if raw == 2.4)
        self.assertAlmostEqual(out[jump_idx][1], 2.4)

        # Smoothing time 0 passes the raw value through
        out = run(RearRadarConfig(rtg_smoothing_time=0.0), stepped)
        self.assertTrue(all(abs(raw - shown) < 1e-12 for raw, shown in out))

    def test_roof_below_monitor_kept_while_marker_overhang_visible(self):
        """Regression: cresting a hill drops the car behind below the monitor bottom; keep its chevron."""
        plr = _make_vehicle(slot_id=0, is_player=True, pos=(0.0, 0.0, 0.0), t=10.0)
        # 10m behind and 5m lower (dip behind the crest): roof pin lands just below the monitor (v ~ 1.12)
        opp = _make_vehicle(slot_id=1, driver="Low", pos=(0.0, -5.0, 10.0), t=10.0)

        culled = RearRadarTracker(self.cfg).update(plr, [opp], self.cam, now_time=10.0)
        self.assertEqual(len(culled.targets), 0)

        kept = RearRadarTracker(self.cfg).update(plr, [opp], self.cam, now_time=10.0, marker_overhang_v=0.3)
        self.assertEqual(len(kept.targets), 1)
        self.assertGreater(kept.targets[0].v, 1.08)

        # Far below (marker fully off screen) is still culled
        opp_deep = _make_vehicle(slot_id=1, driver="Low", pos=(0.0, -12.0, 10.0), t=10.0)
        deep = RearRadarTracker(self.cfg).update(plr, [opp_deep], self.cam, now_time=10.0, marker_overhang_v=0.3)
        self.assertEqual(len(deep.targets), 0)

    def test_matched_speed_straight_staggered_never_triggers_false_overtake(self):
        """Regression: car 8m behind at same speed staggered 1.2m left must NOT trigger dive arrow."""
        # Predictive arrow for same-class cars (faster-class-only mode off) to exercise the predictor
        cfg = RearRadarConfig(velocity_smoothing_tau=0.0, overtake_confirm_time=0.0, overtake_arrow_faster_class_only=False)
        tracker = RearRadarTracker(cfg)
        plr = _make_vehicle(slot_id=0, is_player=True, pos=(0.0, 0.0, 0.0), local_vel=(0.0, 0.0, -70.0), t=10.0)
        opp = _make_vehicle(
            slot_id=1,
            driver="SameSpeed",
            pos=(1.2, 0.0, 12.0),  # 8.0m bumper-to-cam, staggered 1.2m left
            local_vel=(0.0, 0.0, -70.0),  # exact same speed -> v_close == 0
            t=10.0,
        )
        frame = tracker.update(plr, [opp], self.cam, now_time=10.0)
        self.assertEqual(len(frame.targets), 1)
        t0 = frame.targets[0]
        # Matched speed (0 km/h delta < 10 km/h) -> Green safe, NO Overtake Arrow
        self.assertEqual(t0.threat_level, THREAT_SAFE)
        self.assertEqual(t0.overtake_dir, OVERTAKE_NONE)
        self.assertEqual(frame.primary_overtake_dir, OVERTAKE_NONE)
        self.assertIn("vc<", t0.overtake_reason)

    def test_coriolis_cancels_curved_sweeper_phantom_lateral_velocity(self):
        """Two cars following the exact same turn radius R at 70 m/s have zero apparent lateral velocity."""
        cfg = RearRadarConfig(velocity_smoothing_tau=0.0, overtake_confirm_time=0.0)
        tracker = RearRadarTracker(cfg)
        speed = 70.0
        radius = 350.0
        omega_y = speed / radius  # +0.2 rad/s right turn
        z_behind = 20.0
        # Player at origin moving along -Z with yaw rate +omega_y
        plr = _make_vehicle(
            slot_id=0,
            is_player=True,
            pos=(0.0, 0.0, 0.0),
            local_vel=(0.0, 0.0, -speed),
            local_rot=(0.0, omega_y, 0.0),
            t=10.0,
        )
        # Opponent 24m CG-to-CG behind on same circular arc: heading is rotated by -cg_z/R so world V_x ≈ +omega_y * cg_z
        cg_behind = z_behind + 4.0
        arc_angle = cg_behind / radius
        opp = _make_vehicle(
            slot_id=1,
            driver="Follower",
            pos=(0.0, 0.0, cg_behind),  # 20m bumper-to-bumper, 24m CG-to-CG
            yaw=-arc_angle,
            local_vel=(0.0, 0.0, -speed),
            t=10.0,
        )
        frame = tracker.update(plr, [opp], self.cam, now_time=10.0)
        t0 = frame.targets[0]
        # Raw velocity has huge ~4 m/s phantom lateral velocity, but Coriolis-corrected is near 0!
        self.assertGreater(abs(t0.raw_lateral_speed), 3.0)
        self.assertLess(abs(t0.corr_lateral_speed), 0.35)
        self.assertEqual(t0.overtake_dir, OVERTAKE_NONE)

    def test_retreating_car_and_wide_hairpin_never_trigger_overtake_arrow(self):
        """Cars retreating back toward centerline or >5.5m wide in a hairpin must not fire arrows."""
        cfg = RearRadarConfig(
            velocity_smoothing_tau=0.0,
            overtake_confirm_time=0.0,
            lateral_velocity_source="Coriolis Corrected",
            overtake_arrow_faster_class_only=False,
        )
        plr = _make_vehicle(slot_id=0, is_player=True, pos=(0.0, 0.0, 0.0), local_vel=(0.0, 0.0, -50.0), t=10.0)

        # Car on RIGHT (+3.2m screen -> -3.2m local X) retreating LEFT back toward center (vx_left = +1.5 -> v_lat = -1.5)
        tracker1 = RearRadarTracker(cfg)
        opp_retreat = _make_vehicle(
            slot_id=21, driver="Retreat", pos=(-3.2, 0.0, 14.0), local_vel=(1.5, 0.0, -65.0), t=10.0
        )
        f1 = tracker1.update(plr, [opp_retreat], self.cam, now_time=10.0)
        self.assertEqual(f1.primary_overtake_dir, OVERTAKE_NONE)

        # Car 11m off to the right in a tight hairpin -> blocked by overtake_max_lateral_offset (5.5m)
        tracker2 = RearRadarTracker(cfg)
        opp_wide = _make_vehicle(
            slot_id=22, driver="HairpinWide", pos=(-11.0, 0.0, 22.0), local_vel=(0.0, 0.0, -68.0), t=10.0
        )
        f2 = tracker2.update(plr, [opp_wide], self.cam, now_time=10.0)
        self.assertEqual(f2.primary_overtake_dir, OVERTAKE_NONE)

    def test_blind_spot_overlap_zero_dead_zone(self):
        tracker = RearRadarTracker(RearRadarConfig(side_entry_flash_time=0.0))
        plr = _make_vehicle(slot_id=0, is_player=True, pos=(0.0, 0.0, 0.0), t=10.0)
        # Car directly alongside on player's LEFT (+X=2.1m, z=0.0m -> invisible to rear cam!)
        opp_side_left = _make_vehicle(slot_id=5, driver="SideLeft", pos=(2.1, 0.0, 0.0), t=10.0)
        # Car alongside on player's RIGHT (-X=-3.5m -> nearby steady side arrow)
        opp_side_right = _make_vehicle(slot_id=6, driver="SideRight", pos=(-3.5, 0.0, -1.0), t=10.0)

        frame = tracker.update(plr, [opp_side_left, opp_side_right], self.cam, now_time=10.0)
        self.assertEqual(frame.blind_spot.left_level, BLIND_CRITICAL)
        self.assertEqual(frame.blind_spot.right_level, BLIND_NEARBY)
        # Unified CAS-M3 3-wide: BOTH left and right steady side-by-side arrows active simultaneously!
        self.assertEqual(frame.side_arrows.left_mode, SIDE_ARROW_SIDE_BY_SIDE)
        self.assertEqual(frame.side_arrows.right_mode, SIDE_ARROW_SIDE_BY_SIDE)

    def test_blind_spot_zone_is_measured_between_car_bodies(self):
        """Zone limits are gaps between bodies: centre offset minus the assumed car size."""
        cfg = RearRadarConfig(
            side_entry_flash_time=0.0,
            blind_spot_vehicle_length=5.0, blind_spot_vehicle_width=2.0,
            blind_spot_ahead_gap=0.5, blind_spot_behind_gap=1.0,
            blind_spot_side_gap=3.0, blind_spot_critical_side_gap=1.5,
            blind_spot_max_side_overlap=0.9,
        )
        plr = _make_vehicle(slot_id=0, is_player=True, pos=(0.0, 0.0, 0.0), t=10.0)

        def level(x, z):
            opp = _make_vehicle(slot_id=5, driver="Side", pos=(x, 0.0, z), t=10.0)
            return RearRadarTracker(cfg).update(plr, [opp], self.cam, now_time=10.0).blind_spot.left_level

        # Side: centres 3.4 m apart = 1.4 m body gap (red), 3.6 m = 1.6 m gap (orange), 5.1 m = out
        self.assertEqual(level(3.4, 0.0), BLIND_CRITICAL)
        self.assertEqual(level(3.6, 0.0), BLIND_NEARBY)
        self.assertEqual(level(5.1, 0.0), BLIND_NONE)
        # Widths overlap by 1.0 m (> 0.9): the car is in line with me, not beside
        self.assertEqual(level(1.0, 0.0), BLIND_NONE)
        # Behind: nose 0.9 m off my tail is inside, 1.1 m is outside
        self.assertEqual(level(3.0, 5.9), BLIND_CRITICAL)
        self.assertEqual(level(3.0, 6.1), BLIND_NONE)
        # Ahead: tail 0.4 m past my nose is inside, 0.6 m is outside
        self.assertEqual(level(3.0, -5.4), BLIND_CRITICAL)
        self.assertEqual(level(3.0, -5.6), BLIND_NONE)

    def test_three_wide_simultaneous_overtake_and_side_by_side_arrows(self):
        """3-wide: car overtaking on LEFT (flashing) + car side-by-side on RIGHT (steady) show both arrows."""
        cfg = RearRadarConfig(
            velocity_smoothing_tau=0.0, overtake_confirm_time=0.0,
            overtake_arrow_faster_class_only=False, side_entry_flash_time=0.0,
        )
        tracker = RearRadarTracker(cfg)
        plr = _make_vehicle(slot_id=0, is_player=True, pos=(0.0, 0.0, 0.0), local_vel=(0.0, 0.0, -50.0), t=10.0)
        opp_diver_left = _make_vehicle(
            slot_id=31, driver="DiverLeft", pos=(1.3, 0.0, 16.0), local_vel=(1.2, 0.0, -64.0), t=10.0
        )
        opp_alongside_right = _make_vehicle(
            slot_id=32, driver="RightSide", pos=(-2.4, 0.0, 0.5), local_vel=(0.0, 0.0, -50.0), t=10.0
        )
        frame = tracker.update(plr, [opp_diver_left, opp_alongside_right], self.cam, now_time=10.0)
        self.assertEqual(frame.side_arrows.left_mode, SIDE_ARROW_OVERTAKE)
        self.assertEqual(frame.side_arrows.right_mode, SIDE_ARROW_SIDE_BY_SIDE)

        # Car drafting straight behind rear bumper (|x|=0.5m, cg_rear=4.8m) must NOT falsely trigger side-by-side
        tracker_draft = RearRadarTracker(cfg)
        opp_draft = _make_vehicle(slot_id=33, driver="Draft", pos=(0.5, 0.0, 4.8), local_vel=(0.0, 0.0, -50.0), t=10.0)
        f_draft = tracker_draft.update(plr, [opp_draft], self.cam, now_time=10.0)
        self.assertEqual(f_draft.side_arrows.left_mode, SIDE_ARROW_NONE)
        self.assertEqual(f_draft.side_arrows.right_mode, SIDE_ARROW_NONE)

    def test_side_entry_flash_then_steady_arrow(self):
        """Side monitor: a car joining my side flashes 1.5s, then steady red (close) or orange (further out)."""
        cfg = RearRadarConfig(velocity_smoothing_tau=0.0, overtake_confirm_time=0.0)
        plr = _make_vehicle(slot_id=0, is_player=True, pos=(0.0, 0.0, 0.0), local_vel=(0.0, 0.0, -50.0), t=10.0)

        def side(x_left: float, z_rear: float, slot: int = 1) -> VehicleSample:
            return _make_vehicle(slot_id=slot, driver=f"GT3-{slot}", pos=(x_left, 0.0, z_rear), local_vel=(0.0, 0.0, -50.0), t=10.0)

        # Same-class GT3 diving left 12m back: no predictive flash, it is not at my side yet
        gt3_dive = _make_vehicle(slot_id=1, driver="GT3-1", pos=(1.3, 0.0, 16.0), local_vel=(1.2, 0.0, -64.0), t=10.0)
        tracker = RearRadarTracker(cfg)
        f = tracker.update(plr, [gt3_dive], self.cam, now_time=10.0)
        self.assertEqual(f.side_arrows.left_mode, SIDE_ARROW_NONE)
        self.assertEqual(f.targets[0].overtake_reason, "class:side_alert_only")

        # Its nose reaches my rear bumper on the left: flash, and keep flashing at any depth alongside
        f = tracker.update(plr, [side(2.0, 4.6)], self.cam, now_time=11.0)
        self.assertEqual(f.side_arrows.left_mode, SIDE_ARROW_SIDE_FLASH)
        self.assertEqual(f.side_arrows.left_blind_level, BLIND_CRITICAL)
        f = tracker.update(plr, [side(2.0, 0.5)], self.cam, now_time=12.0)
        self.assertEqual(f.side_arrows.left_mode, SIDE_ARROW_SIDE_FLASH)
        f = tracker.update(plr, [side(2.0, -3.0)], self.cam, now_time=12.4)
        self.assertEqual(f.side_arrows.left_mode, SIDE_ARROW_SIDE_FLASH)

        # After 1.5s the arrow stays steady: red while very close, orange once it is further out
        f = tracker.update(plr, [side(2.0, -3.0)], self.cam, now_time=12.6)
        self.assertEqual(f.side_arrows.left_mode, SIDE_ARROW_SIDE_BY_SIDE)
        self.assertEqual(f.side_arrows.left_blind_level, BLIND_CRITICAL)
        f = tracker.update(plr, [side(4.0, -3.0)], self.cam, now_time=13.0)
        self.assertEqual(f.side_arrows.left_mode, SIDE_ARROW_SIDE_BY_SIDE)
        self.assertEqual(f.side_arrows.left_blind_level, BLIND_NEARBY)

        # A short dropout at the zone edge does not flash again; a second car joining does
        f = tracker.update(plr, [side(4.8, -3.0)], self.cam, now_time=13.3)
        f = tracker.update(plr, [side(4.0, -3.0)], self.cam, now_time=13.8)
        self.assertEqual(f.side_arrows.left_mode, SIDE_ARROW_SIDE_BY_SIDE)
        f = tracker.update(plr, [side(4.0, -3.0), side(2.2, 4.5, slot=2)], self.cam, now_time=14.0)
        self.assertEqual(f.side_arrows.left_mode, SIDE_ARROW_SIDE_FLASH)

        # I catch a car: it appears at my side from the front on the right -> flash too
        tracker2 = RearRadarTracker(cfg)
        f = tracker2.update(plr, [side(-2.2, -9.0)], self.cam, now_time=20.0)
        self.assertEqual(f.side_arrows.right_mode, SIDE_ARROW_NONE)
        f = tracker2.update(plr, [side(-2.2, -4.5)], self.cam, now_time=20.5)
        self.assertEqual(f.side_arrows.right_mode, SIDE_ARROW_SIDE_FLASH)
        # It leaves for good and comes back later: flash again
        tracker2.update(plr, [side(-2.2, -9.0)], self.cam, now_time=23.0)
        f = tracker2.update(plr, [side(-2.2, -4.5)], self.cam, now_time=25.0)
        self.assertEqual(f.side_arrows.right_mode, SIDE_ARROW_SIDE_FLASH)

        # Flash time is adjustable; 0 gives the steady arrow right away
        f = RearRadarTracker(RearRadarConfig(side_entry_flash_time=0.0)).update(plr, [side(2.0, 3.0)], self.cam, now_time=10.0)
        self.assertEqual(f.side_arrows.left_mode, SIDE_ARROW_SIDE_BY_SIDE)
        short = RearRadarTracker(RearRadarConfig(side_entry_flash_time=0.5))
        short.update(plr, [side(2.0, 3.0)], self.cam, now_time=10.0)
        f = short.update(plr, [side(2.0, 3.0)], self.cam, now_time=10.6)
        self.assertEqual(f.side_arrows.left_mode, SIDE_ARROW_SIDE_BY_SIDE)

        # Faster-class Hypercar on the same dive keeps the predictive flashing overtake arrow
        hyper_dive = _make_vehicle(
            slot_id=2, driver="Hyper", veh_class="Hypercar", pos=(1.3, 0.0, 16.0),
            local_vel=(1.2, 0.0, -64.0), est_laptime=100.0, t=10.0,
        )
        f = RearRadarTracker(cfg).update(plr, [hyper_dive], self.cam, now_time=10.0)
        self.assertEqual(f.side_arrows.left_mode, SIDE_ARROW_OVERTAKE)
        self.assertEqual(f.primary_overtake_dir, OVERTAKE_LEFT)

    def test_switcheroo_immediately_cancels_old_side_and_flips_to_new_side(self):
        """Opponent sets up RIGHT then sweeps hard LEFT: RIGHT arrow clears immediately and flips to LEFT."""
        cfg = RearRadarConfig(
            velocity_smoothing_tau=0.0,
            overtake_confirm_time=0.12,
            overtake_hold_time=0.45,
            lateral_velocity_source="Coriolis Corrected",
            overtake_arrow_faster_class_only=False,
        )
        tracker = RearRadarTracker(cfg)
        plr = _make_vehicle(slot_id=0, is_player=True, pos=(0.0, 0.0, 0.0), local_vel=(0.0, 0.0, -50.0), t=10.0)

        # Phase 1: Opponent sets up on RIGHT (-X=-1.6m -> screen +1.6m) closing at +10 m/s
        for dt in (0.0, 0.08, 0.16):
            opp_r = _make_vehicle(
                slot_id=40, driver="Switcheroo", pos=(-1.6, 0.0, 16.0 - 10.0 * dt),
                local_vel=(-0.5, 0.0, -60.0), t=10.0 + dt,
            )
            f = tracker.update(plr, [opp_r], self.cam, now_time=10.0 + dt)
        self.assertEqual(f.side_arrows.right_mode, SIDE_ARROW_OVERTAKE)
        self.assertEqual(f.primary_overtake_dir, OVERTAKE_RIGHT)

        # Phase 2: Immediately starts sweeping hard LEFT (vx_left=+2.8 -> v_lat=-2.8 m/s) while still at +1.1m right!
        # Old RIGHT arrow MUST cancel immediately (NOT stay stuck for 0.45s hold!)
        opp_sweep1 = _make_vehicle(
            slot_id=40, driver="Switcheroo", pos=(-1.1, 0.0, 13.5),
            local_vel=(2.8, 0.0, -60.0), t=10.22,
        )
        f_sweep1 = tracker.update(plr, [opp_sweep1], self.cam, now_time=10.22)
        self.assertNotEqual(f_sweep1.primary_overtake_dir, OVERTAKE_RIGHT)
        self.assertEqual(f_sweep1.side_arrows.right_mode, SIDE_ARROW_NONE)

        # Phase 3: Continues sweeping across centerline to LEFT -> LEFT overtake arrow fires cleanly!
        opp_sweep2 = _make_vehicle(
            slot_id=40, driver="Switcheroo", pos=(-0.4, 0.0, 12.2),
            local_vel=(2.8, 0.0, -60.0), t=10.35,
        )
        f_sweep2 = tracker.update(plr, [opp_sweep2], self.cam, now_time=10.35)
        self.assertEqual(f_sweep2.primary_overtake_dir, OVERTAKE_LEFT)
        self.assertEqual(f_sweep2.side_arrows.left_mode, SIDE_ARROW_OVERTAKE)
        self.assertEqual(f_sweep2.side_arrows.right_mode, SIDE_ARROW_NONE)

    def test_hairpin_ghost_and_pit_garage_filtering(self):
        tracker = RearRadarTracker(self.cfg)
        plr = _make_vehicle(slot_id=0, is_player=True, pos=(0.0, 0.0, 0.0), lap_dist=1000.0, t=10.0)

        # Car 25m behind in 3D space, but 350m away along track (parallel hairpin road!)
        opp_hairpin = _make_vehicle(slot_id=7, driver="HairpinGhost", pos=(0.0, 0.0, 29.0), lap_dist=1350.0, t=10.0)
        # Car in garage (in_pit=2)
        opp_garage = _make_vehicle(slot_id=8, driver="GarageCar", in_pit=2, pos=(0.0, 0.0, 20.0), lap_dist=980.0, t=10.0)
        # Car in pit lane (in_pit=1) while player is on track (in_pit=0)
        opp_pitlane = _make_vehicle(slot_id=9, driver="PitCar", in_pit=1, pos=(0.0, 0.0, 20.0), lap_dist=980.0, t=10.0)
        # Genuine car behind on track
        opp_real = _make_vehicle(slot_id=10, driver="RealCar", in_pit=0, pos=(0.0, 0.0, 24.0), lap_dist=976.0, t=10.0)

        frame = tracker.update(
            plr, [opp_hairpin, opp_garage, opp_pitlane, opp_real], self.cam, track_length=5000.0, now_time=10.0
        )
        self.assertEqual([t.slot_id for t in frame.targets], [10])

    def test_multi_car_priority_cap_z_order_and_deconfliction(self):
        cfg = RearRadarConfig(max_tracked_vehicles=3, velocity_smoothing_tau=0.0)
        tracker = RearRadarTracker(cfg)
        plr = _make_vehicle(slot_id=0, is_player=True, pos=(0.0, 0.0, 0.0), local_vel=(0.0, 0.0, -50.0), t=10.0)

        opps = [
            _make_vehicle(slot_id=11, driver="Far1", pos=(-2.0, 0.0, 68.0), local_vel=(0.0, 0.0, -50.0), t=10.0),
            _make_vehicle(slot_id=12, driver="Mid2", pos=(0.1, 0.0, 32.0), local_vel=(0.0, 0.0, -58.0), t=10.0),
            _make_vehicle(slot_id=13, driver="Urgent", veh_class="Hypercar", pos=(0.0, 0.0, 18.0), local_vel=(0.0, 0.0, -72.0), est_laptime=100.0, t=10.0),
            _make_vehicle(slot_id=14, driver="Far4", pos=(3.0, 0.0, 74.0), local_vel=(0.0, 0.0, -50.0), t=10.0),
        ]
        frame = tracker.update(plr, opps, self.cam, now_time=10.0)
        self.assertEqual(len(frame.targets), 3)
        # Painter's order: nearest car (#0) MUST be LAST so it renders on top
        self.assertEqual(frame.targets[-1].slot_id, 13)
        self.assertEqual(frame.targets[-1].rank, 0)
        # Mid2 is nearly aligned behind Urgent (u ~ 0.5) -> de-conflicted display_v nudged up
        mid = next(t for t in frame.targets if t.slot_id == 12)
        urgent = frame.targets[-1]
        self.assertLess(mid.display_v, urgent.display_v)

    def test_tracking_follows_order_behind_not_threat_urgency(self):
        """Regression: the car right behind must be marked even when cars further back close faster."""
        cfg = RearRadarConfig(max_tracked_vehicles=3, velocity_smoothing_tau=0.0)
        plr = _make_vehicle(slot_id=0, is_player=True, pos=(0.0, 0.0, 0.0), local_vel=(0.0, 0.0, -50.0), t=10.0)
        opps = [
            # Two cars right behind at matched speed (green)
            _make_vehicle(slot_id=21, driver="Next", pos=(0.5, 0.0, 14.5), local_vel=(0.0, 0.0, -50.0), t=10.0),
            _make_vehicle(slot_id=22, driver="Second", pos=(-1.0, 0.0, 16.0), local_vel=(0.0, 0.0, -50.0), t=10.0),
            # Three cars further back, all closing fast (they brake later than me)
            _make_vehicle(slot_id=23, driver="Third", pos=(1.5, 0.0, 28.0), local_vel=(0.0, 0.0, -58.0), t=10.0),
            _make_vehicle(slot_id=24, driver="Fourth", pos=(-2.0, 0.0, 42.0), local_vel=(0.0, 0.0, -60.0), t=10.0),
            _make_vehicle(slot_id=25, driver="Fifth", pos=(2.5, 0.0, 57.0), local_vel=(0.0, 0.0, -62.0), t=10.0),
        ]
        frame = RearRadarTracker(cfg).update(plr, opps, self.cam, now_time=10.0)
        # Painter's order is furthest first: third, second, next
        self.assertEqual([t.slot_id for t in frame.targets], [23, 22, 21])
        self.assertEqual([t.rank for t in frame.targets], [2, 1, 0])
        # Diagnostics list keeps the same nearest-first order
        self.assertEqual([t.slot_id for t in frame.debug_targets], [21, 22, 23, 24, 25])

    def test_faster_class_detection_laptime_and_fallback(self):
        self.assertTrue(is_faster_vehicle_class("Hypercar", 102.0, "GT3", 120.0))
        self.assertFalse(is_faster_vehicle_class("GT3", 119.0, "GT3", 120.0))
        # Out-lap fallback when both still report default 120s estimated laptime
        self.assertTrue(is_faster_vehicle_class("LMP2", 120.0, "GT3", 120.0))
        self.assertFalse(is_faster_vehicle_class("GT3", 120.0, "Hypercar", 120.0))

    def test_demo_frame_generates_targets_and_blind_spot(self):
        f_early = generate_demo_frame(2.0, self.cfg)
        self.assertGreaterEqual(len(f_early.targets), 2)
        f_overtake = generate_demo_frame(7.5, self.cfg)
        self.assertEqual(f_overtake.primary_overtake_dir, OVERTAKE_LEFT)
        f_blind = generate_demo_frame(9.2, self.cfg)
        self.assertEqual(f_blind.blind_spot.left_level, BLIND_CRITICAL)


class TestRearRadarProfilesAndConfig(unittest.TestCase):
    """Verify profile validation, deep-copy safety, and tunable wcfg mapping."""

    def test_profile_validator_repairs_corrupt_entries(self):
        profiles = {
            "Valid Car": new_rear_radar_profile(screen_name="DP-1"),
            "Corrupt Quad": {"enabled": "yes", "quad": [[0.1, 0.2]], "cam_hfov": "bad"},
            "Non Dict": "broken",
        }
        modified = validate_rear_radar_profiles(profiles)
        self.assertTrue(modified)
        self.assertEqual(len(profiles["Corrupt Quad"]["quad"]), 4)
        self.assertIsInstance(profiles["Corrupt Quad"]["enabled"], bool)
        self.assertIsInstance(profiles["Corrupt Quad"]["cam_hfov"], float)
        self.assertIsInstance(profiles["Non Dict"], dict)
        # Re-validating repaired dict must report no further modifications
        self.assertFalse(validate_rear_radar_profiles(profiles))

    def test_default_widget_config_maps_cleanly_to_radar_config(self):
        wcfg = WIDGET_DEFAULT["rear_radar"]
        rcfg = RearRadarConfig.from_wcfg(wcfg)
        self.assertEqual(rcfg.max_detection_distance, wcfg["maximum_detection_distance"])
        self.assertEqual(rcfg.caution_distance, wcfg["caution_distance_threshold"])
        self.assertEqual(rcfg.critical_ttc, wcfg["critical_ttc_threshold"])
        self.assertEqual(rcfg.max_tracked_vehicles, wcfg["maximum_tracked_vehicles"])
        # Ensure new_rear_radar_profile does not alias DEFAULT_QUAD lists
        p1 = new_rear_radar_profile()
        p2 = new_rear_radar_profile()
        p1["quad"][0][0] = 0.123
        self.assertEqual(p2["quad"][0][0], DEFAULT_QUAD[0][0])


class TestCockpitMotionCompensator(unittest.TestCase):
    """Verify LMU Stabilise Horizon pitch/roll tracking, hill settling, and off-center quad rotation."""

    def test_extract_pitch_roll_accuracy(self):
        pitch_in = math.radians(-4.5)
        roll_in = math.radians(3.2)
        m = make_orientation_matrix_ypr(math.radians(42.0), pitch_in, roll_in)
        pitch_out, roll_out = extract_pitch_roll(m)
        self.assertAlmostEqual(pitch_out, pitch_in, places=7)
        self.assertAlmostEqual(roll_out, roll_in, places=7)

    def test_horizon_lock_responds_to_braking_pitch_and_settles_on_hill(self):
        cfg = MotionCompensationConfig(
            enabled=True,
            cockpit_vfov=50.0,
            horizon_pitch_gain=0.25,
            horizon_roll_gain=0.25,
            horizon_filter_time=0.40,
            max_shift_px=35.0,
        )
        comp = CockpitMotionCompensator(cfg)
        # Initialize level at t=0
        st0 = comp.update(IDENTITY_MAT3, (0.0, 0.0, 0.0), 1080.0, now_time=0.0)
        self.assertEqual(st0.dy_px, 0.0)

        # Sudden nose-down pitch (-3 deg) + roll (+2 deg) on braking/kerb -> dashboard drops (+dy)
        m_brake = make_orientation_matrix_ypr(0.0, math.radians(-3.0), math.radians(2.0))
        st_brake = comp.update(m_brake, (0.0, 0.0, 20.0), 1080.0, now_time=0.02)
        self.assertGreater(st_brake.dy_px, 2.0)
        self.assertLess(st_brake.roll_deg, -0.2)

        # Hold sustained +8 deg uphill slope for several seconds -> high-pass delta decays back near 0
        m_hill = make_orientation_matrix_ypr(0.0, math.radians(8.0), 0.0)
        t = 0.04
        st_hill = st_brake
        for _ in range(150):
            t += 0.02
            st_hill = comp.update(m_hill, (0.0, 0.0, 0.0), 1080.0, now_time=t)
        self.assertLess(abs(st_hill.dy_px), 0.5)

    def test_default_motion_model_matches_screenshot_fit(self):
        """Fitted model: pitch lag shifts the dash down/up, camber turns part of it sideways, no dash roll."""
        cfg = MotionCompensationConfig.from_wcfg(WIDGET_DEFAULT["rear_radar"])
        self.assertAlmostEqual(cfg.cockpit_vfov, 32.3)
        self.assertAlmostEqual(cfg.horizon_pitch_gain, 0.8)
        self.assertAlmostEqual(cfg.horizon_roll_gain, 0.0)
        self.assertAlmostEqual(cfg.horizon_filter_time, 0.20)
        self.assertAlmostEqual(cfg.max_shift_px, 90.0)

        # Values stored by older builds must not mask the fitted constants
        stale = MotionCompensationConfig.from_wcfg(
            {"cockpit_vertical_fov": 50.0, "motion_pitch_gain": 1.6, "motion_roll_gain": 0.25, "motion_filter_time": 0.15}
        )
        self.assertEqual(stale, MotionCompensationConfig())

        def crest(config: MotionCompensationConfig, roll_deg: float) -> MotionCompensationState:
            # Nose pitches down at 6 deg/s on a 1440p screen while the car sits on constant camber
            comp = CockpitMotionCompensator(config)
            roll = math.radians(roll_deg)
            comp.update(make_orientation_matrix_ypr(0.0, 0.0, roll), (0.0, 0.0, 0.0), 1440.0, now_time=0.0)
            state = MotionCompensationState()
            for i in range(1, 91):
                t = i / 60.0
                ori = make_orientation_matrix_ypr(0.0, math.radians(-6.0 * t), roll)
                state = comp.update(ori, (0.0, 0.0, 0.0), 1440.0, now_time=t)
            return state

        focal = 720.0 / math.tan(math.radians(32.3 / 2.0))
        flat = crest(cfg, 0.0)
        # Steady lag = rate * filter time = 1.2 deg -> ~41.7 px down at 0.8 * 2486 px/rad
        self.assertTrue(39.0 < flat.dy_px < 43.0, flat.dy_px)
        self.assertAlmostEqual(flat.dx_px, 0.0, places=6)
        self.assertEqual(flat.roll_deg, 0.0)

        # Cambered slow corner with a dip (La Source, Corkscrew): the same lag also moves the dash sideways
        camber = crest(cfg, 5.0)
        self.assertAlmostEqual(camber.dx_px, camber.dy_px * math.sin(math.radians(5.0)), places=6)
        self.assertGreater(camber.dx_px, 3.0)
        self.assertLess(crest(cfg, -5.0).dx_px, -3.0)
        self.assertEqual(camber.roll_deg, 0.0)

        # Perspective: an off-centre monitor (929 px right, 535 px below centre) moves ~8% of dy sideways
        self.assertAlmostEqual(flat.persp_xy, flat.dy_px / (focal * focal), places=9)
        quad = [(2059.0, 1155.0), (2359.0, 1155.0), (2359.0, 1355.0), (2059.0, 1355.0)]
        moved = apply_motion_to_quad(quad, flat, screen_center=(1280.0, 720.0))
        mid_dx = sum(m[0] - q[0] for m, q in zip(moved, quad)) / 4.0
        self.assertTrue(0.070 < mid_dx / flat.dy_px < 0.090, mid_dx / flat.dy_px)
        for (mx, my), (qx, qy) in zip(moved, quad):
            self.assertAlmostEqual(my - qy, flat.dy_px, places=6)
        # A monitor centred under the screen centre gets no perspective side shift
        centred = [(1130.0, 1155.0), (1430.0, 1155.0), (1430.0, 1355.0), (1130.0, 1355.0)]
        moved_c = apply_motion_to_quad(centred, flat, screen_center=(1280.0, 720.0))
        self.assertAlmostEqual(sum(m[0] - q[0] for m, q in zip(moved_c, centred)) / 4.0, 0.0, places=6)

        # User trims scale the fitted model; side trim 0 restores vertical-only compensation
        half = crest(MotionCompensationConfig(pitch_trim=0.5), 5.0)
        self.assertAlmostEqual(half.dy_px, camber.dy_px * 0.5, places=6)
        no_side = crest(MotionCompensationConfig(side_trim=0.0), 5.0)
        self.assertAlmostEqual(no_side.dy_px, camber.dy_px, places=6)
        self.assertEqual(no_side.dx_px, 0.0)
        self.assertEqual(no_side.persp_xy, 0.0)

        # A spin/crash is still bounded by the shift limit
        comp = CockpitMotionCompensator(cfg)
        comp.update(IDENTITY_MAT3, (0.0, 0.0, 0.0), 1440.0, now_time=0.0)
        st_crash = comp.update(make_orientation_matrix_ypr(0.0, math.radians(-30.0), 0.0), (0.0, 0.0, 0.0), 1440.0, now_time=0.02)
        self.assertAlmostEqual(st_crash.dy_px, 90.0)
        self.assertLessEqual(abs(st_crash.persp_xy), 90.0 / (focal * focal) + 1e-12)

    def test_apply_motion_rotates_off_center_monitor_around_screen_center(self):
        # Right-side cockpit monitor offset to the right of screen center (960, 540)
        quad = [(1200.0, 680.0), (1560.0, 680.0), (1560.0, 880.0), (1200.0, 880.0)]
        motion = MotionCompensationState(dx_px=0.0, dy_px=5.0, roll_deg=2.0, zoom_scale=1.0)
        moved = apply_motion_to_quad(quad, motion, screen_center=(960.0, 540.0))
        # Positive clockwise roll moves a right-side screen DOWN (+y) in addition to +5px dy
        self.assertGreater(moved[0][1], quad[0][1] + 5.0)
        self.assertGreater(moved[1][1], moved[0][1])  # right edge dropped further than left edge


class TestRearRadarRecorderAndAnalyzer(unittest.TestCase):
    """Verify async .jsonl.gz recording, MARK metadata, offline replay, and ground-truth scoring."""

    def test_record_load_replay_and_ground_truth_pass_analysis(self):
        wcfg = dict(WIDGET_DEFAULT["rear_radar"])
        wcfg["velocity_smoothing_time"] = 0.0
        wcfg["overtake_confirm_time"] = 0.05
        profile = new_rear_radar_profile(screen_name="DP-1")
        rcfg = RearRadarConfig.from_wcfg(wcfg)
        cam = RearCameraParams.from_profile(profile, mirror_horizontal=True)
        tracker = RearRadarTracker(rcfg)

        with tempfile.TemporaryDirectory() as tmpdir:
            rec = RearRadarSessionRecorder(tmpdir)
            session_dir = rec.start(
                track_name="Spa-Francorchamps",
                car_model="Porsche 911 GT3 R LMGT3",
                api_name="Le Mans Ultimate",
                profile=profile,
                wcfg=wcfg,
                screen_geom=(0, 0, 1920, 1080),
            )

            # Simulate a 3.2s overtake where a Hypercar closes at +15 m/s from 32m behind
            # and pulls 2.2m to the player's LEFT to complete a clean pass.
            dt = 0.05
            for step in range(65):
                t = step * dt
                plr_z = -50.0 * t
                opp_z = 32.0 - 65.0 * t  # relative z_rear = 32 - 15*t (crosses 0 at t=2.13s)
                # Pulls left (+X) starting at t=0.4s
                opp_x = min(2.2, max(0.0, (t - 0.4) * 1.8))
                vx_left = 1.8 if 0.4 <= t <= 1.62 else 0.0

                plr = _make_vehicle(
                    slot_id=0, is_player=True, veh_class="GT3",
                    pos=(0.0, 0.0, plr_z), local_vel=(0.0, 0.0, -50.0), t=t,
                )
                opp = _make_vehicle(
                    slot_id=7, driver="HyperPass", veh_class="Hypercar",
                    pos=(opp_x, 0.0, opp_z), local_vel=(vx_left, 0.0, -65.0),
                    est_laptime=100.0, t=t,
                )
                out = tracker.update(plr, [opp], cam, now_time=t)
                frame_dict = serialize_frame_record(
                    seq=step + 1,
                    mono_t=t,
                    sim_t=t,
                    track_length=7004.0,
                    player=plr,
                    opponents=[opp],
                    frame=out,
                    motion=MotionCompensationState(),
                    inputs=(1.0, 0.0, 0.0),
                )
                rec.enqueue_frame(frame_dict)
                if step == 20:
                    rec.enqueue_mark(
                        mark_id=1,
                        burst_index=0,
                        seq=step + 1,
                        mono_t=t,
                        sim_t=t,
                        crop_rect=(1150, 660, 540, 320),
                        quad_in_crop=[(40.0, 40.0), (500.0, 40.0), (500.0, 280.0), (40.0, 280.0)],
                        qimage=None,
                        note="test_mark",
                    )

            rec.stop()
            self.assertTrue(os.path.exists(os.path.join(session_dir, "telemetry.jsonl.gz")))

            header, frames, marks = load_rear_radar_log(session_dir)
            self.assertEqual(header["track_name"], "Spa-Francorchamps")
            self.assertEqual(len(frames), 65)
            self.assertEqual(len(marks), 1)
            self.assertEqual(marks[0]["seq"], 21)

            # Analyze recorded session: must detect 1 true pass on LEFT with TRUE_POS arrow & blind spot
            report = analyze_session(header, frames, marks)
            self.assertEqual(len(report.actual_passes), 1)
            self.assertEqual(report.actual_passes[0].pass_side, OVERTAKE_LEFT)
            self.assertTrue(report.actual_passes[0].arrow_correct_side)
            self.assertTrue(report.actual_passes[0].blind_spot_triggered)
            self.assertGreater(report.actual_passes[0].arrow_lead_s, 0.5)
            self.assertTrue(any(ep.verdict == "TRUE_POS" for ep in report.arrow_episodes))

            # Offline A/B replay reproduces the exact same pass detection & arrow outcome
            replayed = replay_frames(header, frames, radar_cfg=rcfg, camera=cam)
            rep_report = analyze_session(header, replayed, marks)
            self.assertEqual(len(rep_report.actual_passes), 1)
            self.assertEqual(len(rep_report.arrow_episodes), len(report.arrow_episodes))


if __name__ == "__main__":
    unittest.main()
