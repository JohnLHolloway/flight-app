#!/usr/bin/env python3
"""Regression tests for the panel app's trust-critical behavior."""

import argparse
import asyncio
import socket
import time
import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

import panel_app
import radar_data as data
import radar_ui as ui
import radar_3d
import interactive_aircraft
from aircraft_models import MODELS, visible, shade
from build_aircraft_mesh import read_ac


def args(**overrides):
    base = dict(range=60.0, probe_input=False, fps=20.0, style="dark",
                refresh_location=False, preview=None, icon="information",
                lat=None, lon=None, offline=True, view="path", select=None)
    base.update(overrides)
    return argparse.Namespace(**base)


class RouteGeometryTests(unittest.TestCase):
    def setUp(self):
        self.route = data.Route("TEST", origin_lat=0, origin_lon=0,
                                dest_lat=0, dest_lon=10)

    def test_progress_is_along_track(self):
        self.assertAlmostEqual(self.route.progress(0, 5), 0.5, places=2)
        # Off-track displacement must not inflate progress as radial-distance
        # division did in the old implementation.
        self.assertAlmostEqual(self.route.progress(3, 5), 0.5, places=2)

    def test_credibility_uses_finite_leg(self):
        self.assertLess(self.route.off_track_nm(0, 5), 1)
        self.assertGreater(self.route.off_track_nm(0, 20), 500)

    def test_ete(self):
        contact = data.Contact("abc", lat=0, lon=5, spd=300, alt=30000)
        self.assertEqual(ui._ete(self.route, contact, 0.5), "1h00")
        contact.gnd = True
        self.assertEqual(ui._ete(self.route, contact, 0.5), "--")

    def test_drawn_route_is_anchored_at_live_aircraft(self):
        contact = data.Contact("abc", lat=1.0, lon=5.0)
        points, split = ui._route_points_through_contact(self.route, contact)
        self.assertAlmostEqual(points[split][0], contact.lat)
        self.assertAlmostEqual(points[split][1], contact.lon)


class AppStateTests(unittest.TestCase):
    def test_small_tilt_starts_motion_from_level_on_each_axis(self):
        import math
        self.app.view = "model"
        for horizontal,vertical in ((1,0),(-1,0),(0,1),(0,-1)):
            self.app.model_angle,self.app.model_pitch = 0,27
            self.app.model_zoom = 1
            lens=panel_app.ModelTiltLens()
            self.app.set_model_tilt(0,False,now=100,accel=(0,0,1))
            lens.update(0,0,100)
            small=math.sin(math.radians(2))
            for i in range(1,9):
                now=100+i*.02
                x,y=horizontal*small,vertical*small
                east,north,active=lens.update(x,y,now)
                self.app.set_model_tilt(east,active,now=now,north=north,
                                        accel=(x,y,math.cos(math.radians(2))))
                self.app.advance_model_rotation(.02,now=now)
            yaw=((self.app.model_angle+60)%120-60)*3
            if horizontal:
                self.assertGreater(yaw*horizontal,.2)
            else:
                self.assertGreater((self.app.model_pitch-27)*vertical,.2)
                self.assertEqual(self.app.model_zoom,1)
            self.assertFalse(self.app.model_level)

    def test_model_snapshot_skips_unneeded_feed_predictions(self):
        self.app.view = "model"
        with patch.object(self.app,"filters") as filters:
            state = self.app.snapshot()
            filters.get.assert_not_called()
        self.assertEqual(state.sel.hex,self.app.selected_hex)
        self.assertEqual(len(state.contacts),1)

    def test_measured_flat_table_bias_starts_return(self):
        self.app.view = 'model'
        self.app.model_angle,self.app.model_pitch = 8,40
        # Physical sample measured flat: y bias around -0.022 g.
        self.app.set_model_tilt(.4,True,now=100,north=.3,accel=(.0054,-.0217,.992))
        self.app.advance_model_rotation(.02,now=100)
        self.assertTrue(self.app.model_level)
        self.assertIsNotNone(self.app.model_return_origin)
        self.assertEqual(self.app.model_return_duration,4)

    def test_raw_level_starts_slow_return_before_filter_tail(self):
        self.app.view = "model"
        self.app.model_angle,self.app.model_pitch = 8,40
        # Filter still reports a substantial tilt when raw sensor is level.
        for i in range(50):
            now=100+i*.02
            self.app.set_model_tilt(.7,True,now=now,north=.6,accel=(.005,.007,.99))
            self.app.advance_model_rotation(.02,now=now)
        # Four-second easing has started, but does not snap to home.
        self.assertGreater(self.app.model_angle,7)
        self.assertLess(self.app.model_angle,8)
        self.assertGreater(self.app.model_pitch,38)
        self.assertEqual(self.app.model_return_duration,4)
        # Small level jitter must not keep restarting the trajectory.
        origin = self.app.model_return_origin
        self.app.set_model_tilt(.1,True,now=101,accel=(.018,.006,.99))
        self.assertEqual(self.app.model_return_origin,origin)
        self.app.set_model_tilt(.5,True,now=101.02,accel=(.2,.02,.97))
        self.assertIsNone(self.app.model_return_origin)

    def test_active_tilt_controls_speed_not_absolute_angle(self):
        self.app.view = "model"
        self.app.set_model_tilt(1,True,now=100,north=1)
        self.app.advance_model_rotation(.1,now=100)
        self.assertGreater(self.app.model_angle,0)
        self.assertAlmostEqual(self.app.model_angle*3,3.6)
        self.assertAlmostEqual(self.app.model_pitch,30.6)
        self.assertAlmostEqual(self.app.model_zoom,1)
        self.app.model_angle,self.app.model_pitch = 8,40
        self.app.model_motion_velocity = (0,0)
        for i in range(10):
            now=101+i*.02
            self.app.set_model_tilt(.05,True,now=now,north=.05)
            self.app.advance_model_rotation(.02,now=now)
        self.assertGreater(self.app.model_angle,8)
        self.assertLess(self.app.model_angle,25/3)

    def test_sensor_to_rotation_starts_without_angle_snapping(self):
        self.app.view = "model"
        lens = panel_app.ModelTiltLens()
        for i in range(5):
            now=100+i*.02
            east,north,active=lens.update(.3,.3,now)
            self.app.set_model_tilt(east,active,now=now,north=north,accel=(.3,.3,.9))
            self.app.advance_model_rotation(.02,now=now)
            if i == 0:
                self.assertGreater(self.app.model_angle,0)
                self.assertLess(self.app.model_angle,lens._axis(.3)*25/3)
        self.assertGreater(self.app.model_angle,0)
        self.assertLess(self.app.model_angle*3,3.6)

    def test_model_rotation_continues_between_sensor_samples(self):
        self.app.view = "model"
        self.app.set_model_tilt(.8,True,now=100,north=.6)
        self.app.advance_model_rotation(.04,now=100.04)
        self.assertAlmostEqual(self.app.model_angle,.8*12*.04)
        self.assertAlmostEqual(self.app.model_pitch,27+.6*36*.04)
        self.assertAlmostEqual(self.app.model_zoom,1)
        previous = self.app.model_angle
        for i in range(10):
            self.app.advance_model_rotation(.01,now=100.05+i*.01)
            self.assertAlmostEqual(self.app.model_angle-previous,.8*12*.01)
            previous = self.app.model_angle

    def test_soft_limits_are_tick_independent_and_release_on_reversal(self):
        step = self.app._bounded_model_step
        position=0
        for i in range(100):
            position=step(position,36,.01,-25,25,6)
        self.assertAlmostEqual(position,step(0,36,1,-25,25,6))
        speeds=[]
        for i in range(20):
            after=step(position,36,.02,-25,25,6)
            speeds.append((after-position)/.02)
            self.assertLessEqual(after,25)
            position=after
        self.assertTrue(all(b<=a for a,b in zip(speeds,speeds[1:])))
        self.assertAlmostEqual(position-step(position,-36,.02,-25,25,6),.72)

    def test_tab_switch_reuses_last_presented_frame_when_unchanged(self):
        self.app.view = 'path'
        self.app._payload = b'presented frame'
        self.app.changed = False
        with patch.object(panel_app.ui, 'render') as render:
            self.app.set_view('list')
        render.assert_not_called()
        self.assertEqual(self.app.wipe_old, b'presented frame')

    def test_tab_switch_renders_outgoing_frame_if_state_changed(self):
        self.app.view = 'path'
        self.app._payload = b'stale frame'
        self.app.changed = True
        with patch.object(panel_app.ui, 'render', return_value=b'current frame') as render:
            self.app.set_view('list')
        render.assert_called_once()
        self.assertEqual(self.app.wipe_old, b'current frame')

    def test_moving_map_renders_each_request_within_fps_interval(self):
        self.app.view = 'map'
        self.app.camera.target(self.app.camera.lat + .01,
                               self.app.camera.lon, self.app.camera.zoom)
        self.app.changed = False
        self.app._payload = b'old'
        self.app.last_render = 100.0
        with patch.object(panel_app.time, 'monotonic', return_value=100.029), \
             patch.object(panel_app.ui, 'render', return_value=b'new') as render:
            self.assertEqual(self.app.frame(), b'new')
            render.assert_called_once()

    def test_tab_wipe_renders_every_panel_request_even_inside_fps_interval(self):
        self.app.view = 'list'
        self.app.wipe = .2
        self.app.wipe_from = 'path'
        self.app.changed = False
        self.app._payload = b'old'
        self.app.last_render = 100.0
        with patch.object(panel_app.time, 'monotonic', return_value=100.029), \
             patch.object(panel_app.ui, 'render', return_value=b'new') as render:
            self.assertEqual(self.app.frame(), b'new')
            self.assertEqual(render.call_count, 2)  # page + slide

    def test_tab_wipe_freezes_incoming_page_and_reuses_it(self):
        self.app.view = 'list'
        self.app.wipe = .2
        self.app.wipe_from = 'path'
        self.app.wipe_old = bytes(panel_app.FRAME_BYTES)
        self.app.changed = False
        self.app._payload = b'old'
        self.app.last_render = 100.0
        with patch.object(panel_app.time, 'monotonic', side_effect=[100.029] * 100), \
             patch.object(panel_app.ui, 'render', wraps=panel_app.ui.render) as render:
            first = self.app.frame()
            self.assertEqual(render.call_count, 2)  # new page + slide
            self.assertIsNotNone(self.app.wipe_new)
            second = self.app.frame()
            self.assertEqual(render.call_count, 3)  # slide only
            self.assertEqual(first, second)
        self.app.wipe_new = None
        self.app.tick(panel_app.WIPE_SECONDS)
        self.assertIsNone(self.app.wipe_new)

    def test_wipe_freezes_camera_until_slide_finishes(self):
        self.app.view = 'map'
        self.app.camera.jump(37.0, -122.0, 8.0)
        self.app.camera.target(38.0, -123.0, 8.0)
        old = (self.app.camera.lat, self.app.camera.lon)
        self.app.wipe = .2
        self.app.wipe_t = .5
        self.app.tick(.02)
        self.assertEqual((self.app.camera.lat, self.app.camera.lon), old)
        self.app.tick(panel_app.WIPE_SECONDS)
        self.app.tick(.02)
        self.assertNotEqual((self.app.camera.lat, self.app.camera.lon), old)

    def test_set_view_without_wipe_cancels_existing_slide(self):
        self.app.set_view('list')
        self.assertGreater(self.app.wipe, 0)
        self.app.set_view('detail', wipe=False)
        self.assertEqual(self.app.wipe, 0)
        self.assertIsNone(self.app.wipe_old)
        self.assertIsNone(self.app.wipe_new)

    def test_model_renders_changed_pose_on_each_panel_request(self):
        self.app.view = "model"
        self.app._payload = b"old"
        self.app.last_render = panel_app.time.monotonic()
        self.app.changed = True
        with patch.object(panel_app.ui,"render",return_value=b"new"):
            self.assertEqual(self.app.frame(),b"new")

    def test_large_table_return_respects_speed_cap(self):
        self.app.view = "model"
        self.app.model_angle, self.app.model_pitch = 60,-80
        self.app.model_tilt_at = 101
        previous = (60,-80)
        for i in range(750):
            now = 101+i*.02
            self.app.set_model_tilt(0,False,now=now,accel=(0,0,1))
            self.app.advance_model_rotation(.02,now=now)
            yaw_step = abs((self.app.model_angle-previous[0]+60)%120-60)*3
            pitch_step = abs(self.app.model_pitch-previous[1])
            self.assertLessEqual(max(yaw_step,pitch_step)/.02,25.01)
            previous = (self.app.model_angle,self.app.model_pitch)
        self.assertGreaterEqual(self.app.model_return_duration,13.5)
        self.assertEqual(previous,(0,27))

    def test_table_return_is_slow_ease_in_out_and_cancellable(self):
        self.app.view = "model"
        self.app.model_angle, self.app.model_pitch = 6,12
        for i in range(50):
            self.app.set_model_tilt(0,False,now=100+i*.02,accel=(0,0,1))
        self.app.set_model_tilt(0,False,now=101,accel=(0,0,1))
        self.app.advance_model_rotation(.02,now=101)
        self.assertGreater(self.app.model_angle,5.99)
        for i in range(1,50):
            now=101+i*.02
            self.app.set_model_tilt(0,False,now=now,accel=(0,0,1))
            self.app.advance_model_rotation(.02,now=now)
        self.assertGreater(self.app.model_angle,3)  # Not even halfway after 1 s.
        self.app.set_model_tilt(1,True,now=102,accel=(.3,0,.95))
        angle = self.app.model_angle
        self.app.advance_model_rotation(.02,now=102)
        # Taking over preserves momentum instead of abruptly reversing it.
        for i in range(1,20):
            self.app.set_model_tilt(1,True,now=102+i*.02)
            self.app.advance_model_rotation(.02,now=102+i*.02)
        self.assertGreater(self.app.model_angle,angle)
        self.assertIsNone(self.app.model_return_origin)

    def test_table_rest_eases_to_default_including_zoom(self):
        self.app.view = "model"
        self.app.model_angle, self.app.model_pitch, self.app.model_zoom = 118, 12, 1.5
        for i in range(50):
            now = 100+i*.02
            self.app.set_model_tilt(0,False,now=now,accel=(0,0,1))
            self.app.advance_model_rotation(.02,now=now)
        self.assertGreater(self.app.model_angle,118)
        self.assertLess(self.app.model_angle,119)
        self.app.set_model_tilt(0,False,now=101,accel=(0,0,1))
        self.app.advance_model_rotation(.02,now=101)
        self.assertGreater(self.app.model_angle,118)  # Short path across zero.
        self.assertGreater(self.app.model_pitch,12)
        for i in range(1,750):
            now=101+i*.02
            self.app.set_model_tilt(0,False,now=now,accel=(0,0,1))
            self.app.advance_model_rotation(.02,now=now)
        self.assertEqual((self.app.model_angle,self.app.model_pitch),(0,27))
        self.assertEqual(self.app.model_zoom,1.0)

    def test_held_tilt_gently_reaches_limits(self):
        self.app.view = "model"
        for side in (1,-1):
            for i in range(250):
                now = 100+i*.02
                self.app.set_model_tilt(side,True,now=now,north=side)
                self.app.advance_model_rotation(.02,now=now)
                yaw = (self.app.model_angle+60)%120-60
                self.assertLessEqual(abs(yaw)*3,25.00001)
                self.assertTrue(12<=self.app.model_pitch<=42)
            self.assertAlmostEqual(yaw,side*25/3)
            self.assertEqual(self.app.model_pitch,27+side*15)
            self.assertAlmostEqual(self.app.model_zoom,1)
            previous = (self.app.model_angle,self.app.model_pitch)
            self.app.set_model_tilt(side,True,now=106,north=side)
            self.app.advance_model_rotation(.02,now=106)
            self.assertEqual(previous,(self.app.model_angle,self.app.model_pitch))

    def setUp(self):
        self.app = panel_app.App(args())
        self.app.home = (37.3, -122.0)
        self.app.camera.jump(*self.app.home, self.app.map_zoom())
        self.app.contacts = [
            data.Contact("a", cs="ONE", lat=37.4, lon=-122.1, dst=10),
            data.Contact("b", cs="TWO", lat=37.5, lon=-122.2, dst=20),
        ]
        self.app.selected_hex = "a"

    def test_range_changes_visible_scale(self):
        self.app.view = "map"
        self.app._cam_key = None
        self.app.sync_camera(jump=True)
        z60 = self.app.map_zoom()
        self.app.adjust_range(1)
        self.assertEqual(self.app.zoom_nm, 100.0)
        self.assertEqual(self.app.range_nm, 60.0)
        self.assertLess(self.app.camera.t_zoom, z60)

    def test_range_changes_path_autofit_scale(self):
        self.app.view = "path"
        self.app.route = data.Route(
            "TEST", origin_lat=37.0, origin_lon=-122.2,
            dest_lat=38.0, dest_lon=-122.2)
        self.app._cam_key = None
        self.app.sync_camera(jump=True)
        z60 = self.app.camera.t_zoom
        self.app.adjust_range(-1)
        self.assertEqual(self.app.zoom_nm, 25.0)
        self.assertGreater(self.app.camera.t_zoom, z60)
        self.assertAlmostEqual(self.app.camera.t_lat, self.app.sel.lat)
        self.assertAlmostEqual(self.app.camera.t_lon, self.app.sel.lon)

    def test_close_path_zoom_is_absolute_not_route_dependent(self):
        self.app.view = "path"
        self.app.zoom_nm = 5.0
        self.app.route = data.Route(
            "LONG", origin_lat=34.0, origin_lon=-118.0,
            dest_lat=51.5, dest_lon=-0.1)
        big, _mini = self.app.camera_targets()
        self.assertAlmostEqual(big[0], self.app.sel.lat)
        self.assertAlmostEqual(big[1], self.app.sel.lon)
        self.assertAlmostEqual(big[2], self.app.map_zoom())

    def test_directional_zoom_uses_presets_and_stops_at_edges(self):
        self.app.next_fetch = 1234.0
        self.app.adjust_range(-1)
        self.assertEqual(self.app.zoom_nm, 25.0)
        self.assertEqual(self.app.next_fetch, 1234.0)
        self.app.adjust_range(-1)
        self.assertEqual(self.app.zoom_nm, 10.0)
        self.app.adjust_range(-1)
        self.assertEqual(self.app.zoom_nm, 5.0)
        self.app.adjust_range(-1)
        self.assertEqual(self.app.zoom_nm, 5.0)
        self.app.adjust_range(1)
        self.assertEqual(self.app.zoom_nm, 10.0)
        self.assertEqual(self.app.range_nm, 60.0)

    def test_list_buttons_change_feed_range_without_changing_zoom(self):
        self.app.view = "list"
        self.app.adjust_range(1)
        self.assertEqual(self.app.range_nm, 100.0)
        self.assertEqual(self.app.zoom_nm, 60.0)

    def test_list_shows_and_navigates_only_aircraft_inside_range(self):
        self.app.view = "list"
        self.app.range_nm = 15.0
        state = self.app.snapshot()
        self.assertEqual([c.hex for c in state.contacts], ["a"])
        self.app.move(1)
        self.assertEqual(self.app.selected_hex, "a")

    def test_close_zoom_keeps_sixty_nm_feed_coverage(self):
        self.app.zoom_nm = 5.0
        self.assertEqual(self.app.fetch_range(), 60.0)
        self.app.range_nm = 100.0
        self.assertEqual(self.app.fetch_range(), 100.0)

    def test_close_traffic_zoom_follows_selected_aircraft(self):
        self.app.view = "map"
        self.app.zoom_nm = 5.0
        self.app.sync_camera(jump=True)
        self.assertAlmostEqual(self.app.camera.lat, self.app.sel.lat)
        self.assertAlmostEqual(self.app.camera.lon, self.app.sel.lon)

        self.app.zoom_nm = 60.0
        self.app.sync_camera(jump=True)
        self.assertAlmostEqual(self.app.camera.lat, self.app.home[0])
        self.assertAlmostEqual(self.app.camera.lon, self.app.home[1])

    def test_location_move_discards_old_area_traffic(self):
        self.app.filters["a"] = object()
        self.app.tracks["a"] = [(37.4, -122.1)]
        self.app.update_location(40.7, -74.0, "New York")
        self.assertEqual(self.app.home, (40.7, -74.0))
        self.assertEqual(self.app.place, "New York")
        self.assertEqual(self.app.contacts, [])
        self.assertEqual(self.app.filters, {})
        self.assertEqual(self.app.tracks, {})
        self.assertEqual(self.app.next_fetch, 0.0)

    def test_directional_tilt_keeps_chart_fixed_and_recenters_when_level(self):
        self.app.view = "map"
        fixed = (self.app.camera.lat, self.app.camera.lon)
        self.app.set_tilt_pan(0.6, -0.4, True)
        self.assertTrue(self.app.tilt_follow)
        self.assertEqual(self.app.tilt_pan, (0.0, 0.0))
        self.assertEqual(self.app.tilt_anchor, fixed)
        self.assertAlmostEqual(self.app.camera.t_lat, fixed[0])
        self.assertAlmostEqual(self.app.camera.t_lon, fixed[1])
        self.app.set_tilt_pan(0.0, 0.0, False)
        self.assertAlmostEqual(self.app.camera.t_lat, self.app.sel.lat)
        self.assertAlmostEqual(self.app.camera.t_lon, self.app.sel.lon)

    def test_directional_tilt_selects_once_until_device_is_level(self):
        self.app.view = "map"
        target = self.app.contacts[1]
        # Contact b is north-west (above-left) of selected contact a.
        self.app.set_tilt_pan(-0.7, 0.7, True)
        self.app.update_tilt_target(10.0)
        self.assertEqual(self.app.tilt_hover_hex, target.hex)
        self.assertEqual(self.app.selected_hex, "a")
        self.app.update_tilt_target(10.31)
        self.assertEqual(self.app.selected_hex, target.hex)
        self.assertEqual(self.app.tilt_locked_hex, target.hex)
        self.app.update_tilt_target(11.0)
        self.assertEqual(self.app.selected_hex, target.hex)
        self.app.set_tilt_pan(0.0, 0.0, False)
        self.assertIsNone(self.app.tilt_locked_hex)

    def test_cached_apply_restores_track_without_refreshing_age(self):
        cached = data.Contact("a", cs="ONE", lat=37.4, lon=-122.1,
                              track=[[37.1, -122.2], [37.2, -122.15]])
        self.app.last_ok = 123.0
        self.app._apply([cached], live=False)
        self.assertEqual(len(self.app.contacts[0].track), 3)
        self.assertEqual(self.app.last_ok, 123.0)
        self.assertFalse(self.app.seen_alert)

    def test_ground_contacts_are_excluded_from_cached_and_live_views(self):
        airborne = data.Contact("air", cs="AIR", lat=37.4, lon=-122.1)
        grounded = data.Contact("gnd", cs="GROUND", lat=37.4, lon=-122.1,
                                gnd=True)
        self.app._apply([grounded, airborne], live=False)
        self.assertEqual([c.hex for c in self.app.contacts], ["air"])

    def test_every_airborne_contact_gets_an_independent_kalman_filter(self):
        contacts = [
            data.Contact("fast", lat=37.4, lon=-122.1, spd=450, trk=90),
            data.Contact("slow", lat=37.5, lon=-122.2, spd=0.7, trk=0),
            data.Contact("unknown", lat=37.6, lon=-122.3, spd=None, trk=None),
        ]
        self.app._apply(contacts, live=False)
        self.assertEqual(set(self.app.filters), {"fast", "slow", "unknown"})
        self.assertEqual(len({id(f) for f in self.app.filters.values()}), 3)

    def test_selection_clears_old_enrichment(self):
        self.app.route = data.Route("OLD")
        self.app.airframe = data.Airframe("a")
        self.app.photo = Image.new("1", (2, 2), 1)
        self.app.move(1)
        self.assertEqual(self.app.sel.hex, "b")
        self.assertIsNone(self.app.route)
        self.assertIsNone(self.app.airframe)
        self.assertIsNone(self.app.photo)

    def test_jump_applies_even_for_same_key(self):
        self.app.view = "map"
        self.app.sync_camera(jump=True)
        self.app.camera.lat += 1
        self.app.sync_camera(jump=True)
        self.assertAlmostEqual(self.app.camera.lat, self.app.camera.t_lat)

    def test_navigation_does_not_wrap(self):
        self.app.view = "path"
        self.app.apply("view_left")
        self.assertEqual(self.app.view, "path")
        self.app.view = "detail"
        self.app.apply("view_right")
        self.assertEqual(self.app.view, "model")
        self.app.apply("view_right")
        self.assertEqual(self.app.view, "stats")
        self.app.apply("view_right")
        self.assertEqual(self.app.view, "stats")
        self.app.apply("view_left")
        self.assertEqual(self.app.view, "model")
        self.app.apply("view_left")
        self.assertEqual(self.app.view, "detail")

    def test_hiding_clears_the_monitor(self):
        # The sink holds the last frame for its heartbeat, so a hidden app would
        # otherwise leave a stale radar picture on the external display.
        class Recorder:
            def __init__(self):
                self.sent = []
            def publish(self, payload):
                self.sent.append(payload)
                return True
        recorder = Recorder()
        self.app.monitor = recorder
        self.app.apply("hide_app")
        self.assertEqual(recorder.sent, [bytes(panel_app.FRAME_BYTES)])

    def test_up_hold_toggles_back_on_when_the_app_is_hidden(self):
        # Reported from use: holding Up used to both close AND reopen. A hold
        # begins with a press, and when hidden that press is the "open" action,
        # so the hold's tail must not immediately hide it again.
        self.app.apply("hide_app") if self.app.window_enabled else None
        self.assertFalse(self.app.window_enabled)
        self.app.apply("zoom_out")        # the press that starts the hold
        self.assertTrue(self.app.window_enabled)
        self.app.apply("hide_app")        # the hold itself, ~0.5 s later
        self.assertTrue(self.app.window_enabled, "the hold re-hid the app")

    def test_up_hold_still_hides_a_visible_app(self):
        # The toggle must not break the ordinary case: visible + hold = hide.
        self.assertTrue(self.app.window_enabled)
        self.app.apply("zoom_out")
        self.app.apply("hide_app")
        self.assertFalse(self.app.window_enabled)

    def test_up_or_down_opens_hidden_app_before_zooming(self):
        self.app.window_enabled = False
        original_range = self.app.range_nm
        original_zoom = self.app.zoom_nm
        self.app.apply("zoom_in")
        self.assertTrue(self.app.window_enabled)
        self.assertEqual(self.app.range_nm, original_range)
        self.assertEqual(self.app.zoom_nm, original_zoom)

    def test_up_hold_hides_without_changing_range(self):
        # The hold that hides is on Up: apply("hide_app") undoes the zoom its
        # own press caused, and that press is zoom_out (Up). The old name said
        # "down" after the README's error, while the body already used zoom_out.
        original_range = self.app.range_nm
        original_zoom = self.app.zoom_nm
        self.app.apply("zoom_out")       # Pressed arrives before LongPress
        self.assertNotEqual(self.app.zoom_nm, original_zoom)
        self.app.apply("hide_app")
        self.assertFalse(self.app.window_enabled)
        self.assertEqual(self.app.range_nm, original_range)
        self.assertEqual(self.app.zoom_nm, original_zoom)

        self.app.window_enabled = False
        self.app.apply("zoom_out")
        self.assertTrue(self.app.window_enabled)
        self.assertEqual(self.app.range_nm, original_range)
        self.assertEqual(self.app.zoom_nm, original_zoom)

    def test_model_zoom_is_independent_and_bounded(self):
        self.app.view = "model"
        original = (self.app.range_nm, self.app.zoom_nm, self.app.selected_hex)
        self.app.apply("zoom_in")
        self.assertEqual(self.app.model_zoom, 1.25)
        for _ in range(10):
            self.app.apply("zoom_in")
        self.assertEqual(self.app.model_zoom, 2.0)
        for _ in range(10):
            self.app.apply("zoom_out")
        self.assertEqual(self.app.model_zoom, .75)
        self.assertEqual((self.app.range_nm, self.app.zoom_nm, self.app.selected_hex), original)
        self.app.view = "list"
        self.app.apply("zoom_in")
        self.assertEqual(self.app.model_zoom, .75)

    def test_model_zoom_hold_and_reopen_preserve_scale(self):
        self.app.view = "model"
        self.app.model_zoom = 1.5
        self.app.apply("zoom_out")
        self.assertEqual(self.app.model_zoom, 1.25)
        self.app.apply("hide_app")
        self.assertEqual(self.app.model_zoom, 1.5)
        self.app.apply("zoom_in")
        self.assertTrue(self.app.window_enabled)
        self.assertEqual(self.app.model_zoom, 1.5)

    def test_model_rotation_has_no_automatic_spin(self):
        self.app.view = "model"
        self.app.model_angle = 23.5
        self.app.advance_model_rotation(.1, now=100)
        self.assertEqual(self.app.model_angle, 23.5)
        self.assertEqual(self.app.snapshot().model_frame, 23.5)

    def test_model_card_tilt_tracks_both_directions_without_selecting(self):
        self.app.view = "model"
        selected = self.app.selected_hex
        self.app.model_angle = 119.5
        self.app.set_model_tilt(1, True, now=100)
        self.app.advance_model_rotation(.1, now=100.1)
        self.assertGreater(self.app.model_angle,0)
        self.assertLessEqual(self.app.model_angle,25/3)
        self.app.set_model_tilt(-1, True, now=100.2)
        self.app.advance_model_rotation(.1, now=100.25)
        for i in range(15):
            now=100.26+i*.02
            self.app.set_model_tilt(-1,True,now=now)
            self.app.advance_model_rotation(.02,now=now)
        self.assertGreaterEqual(self.app.model_angle,120-25/3)
        previous = self.app.model_angle
        self.app.set_model_tilt(0, False, now=100.6)
        self.app.advance_model_rotation(.1, now=100.7)
        # Inertia can continue briefly on release, then smoothly returns.
        for i in range(500):
            now=101+i*.02
            self.app.set_model_tilt(0,False,now=now)
            self.app.advance_model_rotation(.02,now=now)
        self.assertLess(abs((self.app.model_angle+60)%120-60),.01)
        self.assertEqual(self.app.selected_hex, selected)

    def test_model_tilt_stops_on_stale_sensor_hidden_or_other_tab(self):
        for view, visible, enabled, now in (("model",True,True,101),
                ("model",False,True,100.1), ("model",True,False,100.1),
                ("map",True,True,100.1), ("list",True,True,100.1)):
            self.app.view, self.app.visible, self.app.window_enabled = view, visible, enabled
            self.app.model_angle = 30
            self.app.set_model_tilt(1, True, now=100)
            self.app.advance_model_rotation(.1, now=now)
            self.assertEqual(self.app.model_angle, 30)
            self.assertEqual(self.app.model_tilt_velocity, 0)

    def test_tab_switch_clears_sensor_motion_but_keeps_model_angle(self):
        self.app.view = "map"
        self.app.set_tilt_pan(1, 0, True)
        self.app.model_angle = 42
        self.app.set_view("model", wipe=False)
        self.assertFalse(self.app.tilt_active)
        self.assertEqual(self.app.model_angle, 42)
        self.app.set_model_tilt(1, True)
        self.app.set_view("map", wipe=False)
        self.assertEqual(self.app.model_tilt_velocity, 0)
        self.assertFalse(self.app.tilt_active)

    def test_model_vertical_rotation_is_bounded_and_does_not_zoom(self):
        self.app.view = "model"
        self.app.set_model_tilt(.1, True, now=100, north=.5)
        self.app.advance_model_rotation(.01, now=100.01)
        self.assertGreater(self.app.model_pitch,27)
        self.assertLess(self.app.model_pitch,28)
        self.assertEqual(self.app.model_zoom,1)
        self.assertGreater(self.app.snapshot().model_frame, 0)
        self.assertLess(self.app.snapshot().model_frame, 1)
        self.app.model_pitch = 41.99
        self.app.advance_model_rotation(.1, now=100.02)
        self.assertTrue(41.99<self.app.model_pitch<=42)
        self.app.set_model_tilt(0,True,now=100.03,north=-1)
        self.app.model_pitch = 12.01
        self.app.advance_model_rotation(.1,now=100.04)
        self.assertTrue(12<=self.app.model_pitch<12.01)
        pitch=self.app.model_pitch
        self.app.set_model_tilt(0,False,now=100.05)
        self.app.advance_model_rotation(.1,now=100.06)
        self.assertGreater(self.app.model_pitch,pitch)
        self.assertEqual(self.app.model_zoom,1)

    def test_vertical_tilt_keeps_zoom_map_range_and_completed_frame_key(self):
        self.app.view="model"
        key=self.app.model_frame_key()
        limits=(self.app.range_nm,self.app.zoom_nm)
        self.app.set_model_tilt(0,True,now=100,north=1)
        self.app.advance_model_rotation(.1,now=100.1)
        self.assertGreater(self.app.model_pitch,27)
        self.assertEqual(self.app.model_zoom,1)
        self.assertEqual(self.app.model_frame_key(),key)
        self.assertEqual((self.app.range_nm,self.app.zoom_nm),limits)

    def test_buttons_step_to_adjacent_preset_after_tilt_zoom(self):
        self.app.view="model"
        self.app.model_zoom=1.1
        self.app.adjust_range(1)
        self.assertEqual(self.app.model_zoom,1)
        self.app.model_zoom=1.1
        self.app.adjust_range(-1)
        self.assertEqual(self.app.model_zoom,1.25)

    def test_default_zoom_return_is_slow_both_ways_and_cancellable(self):
        self.app.view="model"
        for start in (.75,2):
            self.app.model_zoom=start
            self.app.model_return_origin=None
            for i in range(200):
                now=100+i*.02
                self.app.set_model_tilt(0,False,now=now)
                self.app.advance_model_rotation(.02,now=now)
                if i == 49:
                    # At one second, smootherstep is one quarter through
                    # the four-second trajectory (10.3515625% returned).
                    self.assertAlmostEqual(self.app.model_zoom,
                                           start+(1-start)*.103515625)
            self.assertAlmostEqual(self.app.model_zoom,1)
        self.app.model_zoom=1.8
        self.app.model_return_origin=None
        self.app.set_model_tilt(0,False,now=200)
        self.app.advance_model_rotation(.1,now=200)
        self.app.set_model_tilt(0,True,now=200.1,north=1)
        before=self.app.model_zoom
        self.app.advance_model_rotation(.02,now=200.1)
        self.assertEqual(self.app.model_zoom,before)
        self.assertIsNone(self.app.model_return_origin)

    def test_zoom_button_restarts_return_from_new_scale(self):
        self.app.view="model"
        self.app.set_model_tilt(0,False,now=100)
        self.app.advance_model_rotation(.1,now=100)
        self.app.adjust_range(-1)
        self.assertEqual(self.app.model_zoom,1.25)
        self.app.advance_model_rotation(.02,now=100.02)
        self.assertGreater(self.app.model_zoom,1.249)


class WindowStartupTests(unittest.TestCase):
    def test_default_icon_matches_window_manager(self):
        # The daemon now advertises "info", not the former "information".
        self.assertEqual(panel_app.parse_args([]).icon, "info")


class HiddenNetworkTests(unittest.IsolatedAsyncioTestCase):
    async def test_hidden_window_does_not_start_any_network_worker(self):
        app = panel_app.App(args())
        app.contacts = [data.Contact("hidden-test", cs="TEST123", lat=37.4,
                                     lon=-122.1, dst=10)]
        app.selected_hex = "hidden-test"
        app.visible = False
        app.window_enabled = True
        app.next_fetch = 0.0
        # Even a legacy configuration cannot override the hidden-app policy.
        app.watchlist.config['background_monitoring'] = True
        with (patch.object(data, 'fetch_contacts') as fetch,
              patch.object(data, 'locate') as locate,
              patch.object(data, 'get_route') as route,
              patch.object(data, 'get_airframe') as airframe,
              patch.object(app.map, 'work') as map_work):
            tasks = [asyncio.create_task(loop()) for loop in
                     (app.fetch_loop, app.location_loop,
                      app.enrich_loop, app.map_loop)]
            try:
                await asyncio.sleep(.08)
                for call in (fetch, locate, route, airframe, map_work):
                    call.assert_not_called()
            finally:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

    async def test_hidden_during_tile_build_skips_network(self):
        import radar_tiles as tiles
        app = panel_app.App(args())
        app.visible = False
        with patch.object(app.map.store, 'fetch') as fetch:
            tiles.build_canvas(app.map.store, 37.3, -122.0, 4, 10, 10,
                               margin=0, network_allowed=app.map.network_allowed)
            fetch.assert_not_called()

    async def test_startup_location_is_cache_only(self):
        app = panel_app.App(args())
        with patch.object(data, '_get_json') as network:
            await app.start()
            network.assert_not_called()

    async def test_new_window_is_visible_before_first_frame_request(self):
        from unittest.mock import AsyncMock
        import knob_input
        app = panel_app.App(args())
        seen = []
        async def create(*_):
            return object(), unittest.mock.Mock(), 'test-window'
        async def serve(instance, sock):
            seen.append(instance.visible)
            instance.window_enabled = False
            raise RuntimeError('stop after first frame')
        async def idle(*_):
            await asyncio.sleep(60)
        try:
            with (patch.object(panel_app, 'App', return_value=app),
                  patch.object(app, 'start', new=AsyncMock()),
                  patch.object(panel_app, 'create_window', new=create),
                  patch.object(panel_app, 'subscribe_input', new=idle),
                  patch.object(panel_app, 'serve', new=serve),
                  patch.object(knob_input, 'knob_loop', new=idle),
                  patch.object(app, 'fetch_loop', new=idle),
                  patch.object(app, 'enrich_loop', new=idle),
                  patch.object(app, 'map_loop', new=idle),
                  patch.object(app, 'location_loop', new=idle),
                  patch.object(panel_app, 'imu_loop', new=idle),
                  patch.object(app, 'model_render_loop', new=idle)):
                # Stop the run loop after its first failed serving attempt.
                async def pause(_):
                    raise RuntimeError('stop run')
                with patch.object(panel_app.asyncio, 'sleep', side_effect=pause):
                    with self.assertRaisesRegex(RuntimeError, 'stop run'):
                        await panel_app.run(args())
            self.assertEqual(seen, [True])
            self.assertFalse(app.visible)
        finally:
            tasks = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def test_hidden_window_does_not_evaluate_watchlist_on_late_sweep(self):
        app = panel_app.App(args())
        app.visible = False
        app.watchlist.config['background_monitoring'] = True
        with patch.object(app.watchlist, 'evaluate') as evaluate:
            app._apply([data.Contact("hidden-test", lat=37.4, lon=-122.1)], live=True)
            evaluate.assert_not_called()


class SocketReadinessTests(unittest.IsolatedAsyncioTestCase):
    async def test_waits_for_incoming_frame_without_polling(self):
        reader, writer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        reader.setblocking(False)
        writer.setblocking(False)
        try:
            task = asyncio.create_task(panel_app._wait_socket(reader))
            await asyncio.sleep(.01)
            self.assertFalse(task.done())
            writer.send(b'frame')
            await asyncio.wait_for(task, .2)
            self.assertEqual(reader.recv(5), b'frame')
        finally:
            reader.close()
            writer.close()

    async def test_cancel_removes_readiness_watch(self):
        reader, writer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        reader.setblocking(False)
        try:
            task = asyncio.create_task(panel_app._wait_socket(reader))
            await asyncio.sleep(0)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertFalse(asyncio.get_running_loop().remove_reader(reader.fileno()))
        finally:
            reader.close()
            writer.close()


class FrameOrInputTests(unittest.IsolatedAsyncioTestCase):
    async def test_control_wakes_idle_panel(self):
        reader, writer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        reader.setblocking(False)
        try:
            app = panel_app.App(args())
            with patch.object(app, 'apply') as apply:
                task = asyncio.create_task(panel_app._wait_frame_or_input(app, reader))
                await asyncio.sleep(.01)
                app.queue.put_nowait(('test', 1))
                await asyncio.wait_for(task, .2)
                apply.assert_called_once_with(('test', 1))
            self.assertFalse(asyncio.get_running_loop().remove_reader(reader.fileno()))
        finally:
            reader.close()
            writer.close()

    async def test_frame_wakes_without_consuming_later_control(self):
        reader, writer = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        reader.setblocking(False)
        try:
            app = panel_app.App(args())
            with patch.object(app, 'apply') as apply:
                task = asyncio.create_task(panel_app._wait_frame_or_input(app, reader))
                await asyncio.sleep(.01)
                writer.send(b'frame')
                await asyncio.wait_for(task, .2)
                apply.assert_not_called()
            self.assertEqual(reader.recv(5), b'frame')
        finally:
            reader.close()
            writer.close()


class ModelWorkerTests(unittest.IsolatedAsyncioTestCase):
    async def test_imu_claim_uses_milliseconds_and_propagates_errors(self):
        from unittest.mock import AsyncMock
        from types import SimpleNamespace
        bus=SimpleNamespace(call=AsyncMock(return_value=SimpleNamespace(
            message_type=panel_app.MessageType.METHOD_RETURN,body=[123])))
        self.assertEqual(await panel_app.claim_imu(bus,2),123)
        message=bus.call.call_args.args[0]
        self.assertEqual((message.member,message.signature,message.body),
                         ("ClaimSensor","u",[2]))
        bus.call.return_value=SimpleNamespace(message_type=panel_app.MessageType.ERROR,
                                             body=["unavailable"])
        with self.assertRaisesRegex(RuntimeError,"unavailable"):
            await panel_app.claim_imu(bus,2)

    async def test_worker_does_not_block_event_loop_or_queue_renders(self):
        import threading
        app = panel_app.App(args())
        app.view = "model"
        entered,release = threading.Event(),threading.Event()
        calls = []
        def render(snapshot):
            calls.append(snapshot)
            entered.set()
            release.wait(2)
            return b"worker-frame"
        with patch.object(panel_app.ui,"render",side_effect=render):
            task = asyncio.create_task(app.model_render_loop())
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait,1))
                ticks = 0
                for i in range(10):
                    await asyncio.sleep(.002)
                    app.set_model_tilt(.3,True)
                    ticks += 1
                self.assertEqual(ticks,10)
                self.assertEqual(len(calls),1)
                release.set()
                await asyncio.wait_for(app.model_frame_ready.wait(),1)
                self.assertEqual(await app.panel_frame(),b"worker-frame")
            finally:
                release.set()
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

    async def test_worker_discards_results_from_previous_view_generation(self):
        import threading
        app = panel_app.App(args())
        app.view = "model"
        entered,release = threading.Event(),threading.Event()
        def render(snapshot):
            entered.set()
            release.wait(2)
            return b"obsolete"
        with patch.object(panel_app.ui,"render",side_effect=render):
            task = asyncio.create_task(app.model_render_loop())
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait,1))
                app.set_view("list",wipe=False)
                release.set()
                await asyncio.sleep(.04)
                self.assertIsNone(app.model_frame_result)
                self.assertFalse(app.model_frame_ready.is_set())
            finally:
                release.set()
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

    async def test_missing_worker_does_not_hang_display_protocol(self):
        app = panel_app.App(args())
        app.view = "model"
        self.assertEqual(await asyncio.wait_for(app.panel_frame(),.5),
                         bytes(panel_app.FRAME_BYTES))


class InputTests(unittest.TestCase):
    def test_fast_imu_claim_is_only_for_visible_model(self):
        app=panel_app.App(args())
        for view,visible,enabled,expected in (
                ("model",True,True,2),("model",False,True,50),
                ("model",True,False,50),("map",True,True,50),
                ("list",True,True,50),("path",True,True,50)):
            app.view,app.visible,app.window_enabled=view,visible,enabled
            self.assertEqual(panel_app.imu_claim_interval(app),expected)

    def test_fresh_sensor_metric_keeps_slow_refresh_intervals(self):
        timing=panel_app.MotionTiming()
        timing.interval("sensor_fresh",1,max_gap=3)
        timing.interval("sensor_fresh",1.9,max_gap=3)
        self.assertAlmostEqual(timing.samples["sensor_fresh"][0],900)

    def test_movement_trace_is_rate_limited_bounded_and_flushed(self):
        import json
        import io
        timing=panel_app.MotionTiming()
        for i in range(2000):
            timing.movement(i*.02,(.01,.02,1),(.1,.2),(0,0),(35,27),None,"level")
        self.assertLessEqual(len(timing.motion),60)
        self.assertTrue(all(b[0]-a[0]>=199 for a,b in zip(timing.motion,list(timing.motion)[1:])))
        timing.report(0)
        output=io.StringIO()
        with patch("motion_filter.sys.stderr",output):
            timing.report(40)
        trace=next(line for line in output.getvalue().splitlines() if line.startswith("MODEL motion: "))
        payload=json.loads(trace[len("MODEL motion: "):])
        self.assertEqual(len(payload["columns"]),13)
        self.assertEqual(len(payload["rows"][-1]),13)
        self.assertEqual(payload["rows"][-1][-3:],[None,None,"level"])
        self.assertFalse(timing.motion)

    def test_movement_trace_includes_sent_pose(self):
        timing=panel_app.MotionTiming()
        timing.movement(1,(.03,0,.999),(.1,0),(.1,0),(36,27),(35.5,27),"tilt")
        self.assertEqual(timing.motion[-1][-3:],[35.5,27,"tilt"])

    def test_model_speed_filter_responds_faster_without_changing_integration(self):
        lens = panel_app.ModelTiltLens()
        current = lens.axis_filters[0]
        previous = panel_app.OneEuro()
        for i in range(100):
            current.update(0,i*.02)
            previous.update(0,i*.02)
        new_samples,old_samples=[],[]
        for i in range(15):
            new_samples.append(current.update(.05,2+i*.02))
            old_samples.append(previous.update(.05,2+i*.02))
        new_at=next(i for i,x in enumerate(new_samples) if x>=.045)
        old_at=next(i for i,x in enumerate(old_samples) if x>=.045)
        self.assertLess(new_at,old_at)
        self.assertLessEqual((new_at+1)*.02,.08)
        self.assertTrue(all(0<=x<=.05 for x in new_samples))

    def test_one_euro_matches_equations_at_irregular_intervals(self):
        import math
        f = panel_app.OneEuro(min_cutoff=1.5,beta=8,derivative_cutoff=1)
        value = raw = speed = 0.0
        previous = None
        for now,x in ((0,0),(.02,.3),(.055,.4),(.065,-.2),(.11,.1)):
            dt = .02 if previous is None else now-previous
            a = 2*math.pi*dt/(1+2*math.pi*dt)
            speed = a*((x-raw)/dt)+(1-a)*speed
            cutoff = 1.5+8*abs(speed)
            a = 2*math.pi*cutoff*dt/(1+2*math.pi*cutoff*dt)
            value = a*x+(1-a)*value
            self.assertAlmostEqual(f.update(x,now),value)
            previous,raw = now,x

    def test_one_euro_ignores_invalid_and_out_of_order_samples(self):
        f = panel_app.OneEuro()
        previous = f.update(.4,1)
        for x,now in ((.8,1),(.8,.9),(float("nan"),2),(.8,float("inf"))):
            self.assertEqual(f.update(x,now),previous)
        self.assertTrue(0<=f.update(.2,3)<=.4)

    def test_one_euro_speed_adaptation_reduces_ramp_lag(self):
        adaptive, fixed = panel_app.OneEuro(),panel_app.OneEuro(beta=0)
        for i in range(51):
            value=i/50
            fast=adaptive.update(value,i*.02)
            slow=fixed.update(value,i*.02)
        self.assertLess(1-fast,.04)
        self.assertLess(1-fast,(1-slow)/2)

    def test_motion_timing_is_bounded_and_reports(self):
        timing = panel_app.MotionTiming()
        for i in range(1000):
            timing.interval("sensor",i*.02)
        self.assertEqual(len(timing.samples["sensor"]),512)
        timing.report(0)
        with patch("motion_filter.sys.stderr") as output:
            timing.report(10)
            self.assertTrue(output.write.called)
        self.assertFalse(timing.samples)

    def test_model_adaptive_filter_rejects_small_jitter_but_follows_movement(self):
        lens = panel_app.ModelTiltLens()
        for i in range(100):
            lens.update(.10,0,i*.02)
        outputs,inputs = [],[]
        for i in range(100):
            raw = .10+(.001 if i%2 else -.001)
            east,north,_ = lens.update(raw,0,2+i*.02)
            outputs.append(east)
            inputs.append(lens._axis(raw))
            self.assertEqual(north,0)
        self.assertLess(max(outputs)-min(outputs),.3*(max(inputs)-min(inputs)))
        # A deliberate larger movement responds on the very next sample.
        before = lens.east
        east,_,_ = lens.update(.18,0,4)
        target = lens._axis(.18)
        self.assertGreater(east-before,.65*(target-before))

    def test_model_tilt_responds_quickly_on_both_axes(self):
        lens = panel_app.ModelTiltLens()
        self.assertTrue(lens.update(.3,.3,1.0)[2])
        east,north,active = lens.update(.3,.3,1.061)
        self.assertTrue(active)
        self.assertGreater(east,.4)
        self.assertGreater(north,.4)
        released = lens.update(0,0,1.08)
        self.assertGreater(released[0],0)
        self.assertLess(released[0],east)
        self.assertEqual(panel_app.TiltLens.HOLD_SECONDS,.3)

    def test_model_filter_is_time_based_and_soft_at_dead_zone(self):
        a,b = panel_app.ModelTiltLens(),panel_app.ModelTiltLens()
        a.update(.3,0,0)
        b.update(.3,0,0)
        for i in range(1,51):
            a.update(.3,0,i*.02)
        for i in range(1,26):
            b.update(.3,0,i*.04)
        self.assertAlmostEqual(a.east,b.east)
        self.assertEqual(a._axis(.0119),0)
        self.assertLess(a._axis(.01201),1e-6)

    def test_tilt_requires_deliberate_hold_and_has_neutral_dead_zone(self):
        lens = panel_app.TiltLens()
        self.assertEqual(lens.update(0.05, 0.03, 0.0), (0.0, 0.0, False))
        self.assertFalse(lens.update(0.30, 0.0, 1.0)[2])
        self.assertFalse(lens.update(0.30, 0.0, 1.29)[2])
        east, north, active = lens.update(0.30, 0.0, 1.31)
        self.assertTrue(active)
        self.assertGreater(east, 0)
        self.assertAlmostEqual(north, 0)
        self.assertEqual(lens.update(0.02, 0.02, 1.4), (0.0, 0.0, False))

    def test_forward_tilt_moves_cursor_up(self):
        lens = panel_app.TiltLens()
        lens.update(0.0, 0.4, 10.0)
        _east, north, active = lens.update(0.0, 0.4, 10.31)
        self.assertTrue(active)
        self.assertGreater(north, 0)

    def test_hardware_mount_matrix_maps_all_four_screen_directions(self):
        matrix = panel_app.parse_mount_matrix("0, 1, 0; 1, 0, 0; 0, 0, -1")
        right = panel_app.mounted_accel((0.0, 0.3, -0.95), matrix)
        left = panel_app.mounted_accel((0.0, -0.3, -0.95), matrix)
        up = panel_app.mounted_accel((-0.3, 0.0, -0.95), matrix)
        down = panel_app.mounted_accel((0.3, 0.0, -0.95), matrix)
        self.assertGreater(right[0], 0)
        self.assertLess(left[0], 0)
        self.assertGreater(-up[1], 0)
        self.assertLess(-down[1], 0)

    def test_buttons_zoom_while_fingerprint_swipes_select(self):
        queue = asyncio.Queue()
        inp = panel_app.Input(queue)
        inp.handle_button("Pressed", [panel_app.KEY_UP])
        self.assertEqual(queue.get_nowait(), "zoom_in")
        inp.handle_button("Pressed", [panel_app.KEY_DOWN])
        self.assertEqual(queue.get_nowait(), "zoom_out")
        inp.handle_gesture("Up", "navigation")
        self.assertEqual(queue.get_nowait(), "prev")

    def test_swipes_survive_firmware_source_and_case_variations(self):
        queue = asyncio.Queue()
        inp = panel_app.Input(queue)
        inp.handle_gesture("DOWN", "NavigationGesture")
        self.assertEqual(queue.get_nowait(), "next")
        inp.handle_gesture("left", "fingerprint")
        self.assertEqual(queue.get_nowait(), "view_left")

    def test_down_hold_runs_near_me_and_fingerprint_holds_are_ignored(self):
        queue = asyncio.Queue()
        inp = panel_app.Input(queue)
        inp.handle_gesture("LongPress", "fingerprint")
        self.assertTrue(queue.empty())

        inp.handle_button("LongPress", [[panel_app.KEY_UP]])  # physical Down: measured code 103
        self.assertEqual(queue.get_nowait(), "near_me")

    def test_up_hold_hides_the_app(self):
        queue = asyncio.Queue()
        inp = panel_app.Input(queue)
        inp.handle_button("Pressed", [panel_app.KEY_DOWN])    # physical Up
        inp.handle_button("LongPress", [panel_app.KEY_DOWN])
        self.assertEqual(queue.get_nowait(), "zoom_out")
        self.assertEqual(queue.get_nowait(), "hide_app")


class DataValidationTests(unittest.TestCase):
    def test_us_location_uses_state_initials(self):
        self.assertEqual(data.short_us_place("San Bruno", "California"),
                         "San Bruno, CA")
        self.assertEqual(data.compact_cached_place("New York, New York"),
                         "New York, NY")

    def test_malformed_sweep_preserves_last_good_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "last_scan.json"
            with (patch.object(data, "STATE_DIR", Path(tmp)),
                  patch.object(data, "LAST_SCAN_FILE", path)):
                data.save_scan([data.Contact("abc")])
                previous = path.read_bytes()
                for payload in ([], {"error": "temporarily unavailable"},
                                {"ac": None}, {"ac": {}}, {"ac": "bad"}):
                    with (self.subTest(payload=payload),
                          patch.object(data, "_get_json", return_value=payload)):
                        with self.assertRaises(ValueError):
                            data.fetch_contacts(0, 0, 60)
                        self.assertEqual(path.read_bytes(), previous)

    def test_valid_empty_sweep_is_saved(self):
        with (patch.object(data, "_get_json", return_value={"ac": []}),
              patch.object(data, "save_scan") as save):
            self.assertEqual(data.fetch_contacts(0, 0, 60), [])
            save.assert_called_once_with([])

    def test_invalid_direction_falls_back_to_bearing(self):
        old_get, old_save = data._get_json, data.save_scan
        data._get_json = lambda _url: {"ac": [{
            "hex": "abc", "lat": 1, "lon": 1, "dir": "bad", "type": 42,
        }]}
        data.save_scan = lambda _contacts: None
        try:
            contacts = data.fetch_contacts(0, 0, 60)
        finally:
            data._get_json, data.save_scan = old_get, old_save
        self.assertEqual(len(contacts), 1)
        self.assertIsInstance(contacts[0].dir, float)

    def test_dead_reckoning_advances_along_reported_track(self):
        lat, lon = data.extrapolate_position(0, 0, 360, 90, 10)
        self.assertAlmostEqual(lat, 0, places=4)
        self.assertAlmostEqual(data.haversine_nm(0, 0, lat, lon), 1.0, places=3)

    def test_kalman_filter_predicts_and_corrects_aircraft_motion(self):
        first = data.Contact("abc", lat=0, lon=0, spd=360, trk=90)
        filt = data.AircraftKalman(0, 0, first, 100.0)
        lat, lon = filt.position(110.0)
        self.assertAlmostEqual(data.haversine_nm(0, 0, lat, lon), 1.0, places=2)

        measured = data.Contact("abc", lat=0, lon=1.0 / 60.0,
                                spd=360, trk=90)
        filt.update(measured, 110.0)
        lat2, lon2 = filt.position(120.0)
        self.assertGreater(lon2, lon)
        self.assertAlmostEqual(lat2, 0, places=4)


class RenderSafetyTests(unittest.TestCase):
    def test_model_cached_layout_matches_original_and_is_not_mutated(self):
        from PIL import ImageDraw
        expected = Image.new("1",(400,240),0)
        draw = ImageDraw.Draw(expected)
        kind,label=radar_3d.model_for("A320")
        ui.header(draw,"TEST",right="A320 1X",dots_view="model")
        ui.text(draw,"AIRBUS A320",200,194,14,"center",bold=True)
        ui.text(draw,f"A320 / {label}",8,207,8)
        ui.text(draw,"TILT / KNOB-KEY ZOOM",392,207,8,"right")
        chrome=ui._model_chrome("TEST","A320",1.0,label)
        original=chrome.tobytes()
        self.assertEqual(original,expected.tobytes())
        state=ui.UI(view="model",contacts=[data.Contact("test",cs="TEST",actype="A320")])
        for angle in (0,.25,2):
            state.model_frame=angle
            ui.render(state)
        self.assertEqual(chrome.tobytes(),original)
        self.assertIs(chrome,ui._model_chrome("TEST","A320",1.0,label))

    def test_continuous_renderer_all_models_and_elevations(self):
        for kind in ('a320','b738',*MODELS,'jet','prop','turboprop','heli'):
            views = []
            for pitch in (-80,0,27,80):
                for yaw in (0,90,180,270):
                    im = interactive_aircraft.render(kind,yaw,pitch,1)
                    self.assertEqual(im.mode,'1')
                    self.assertEqual(im.size,(400,160))
                    box = im.getbbox()
                    self.assertIsNotNone(box)
                    self.assertTrue(0<box[0]<box[2]<400,(kind,yaw,pitch,box))
                    self.assertTrue(0<box[1]<box[3]<160,(kind,yaw,pitch,box))
                    views.append(im.tobytes())
            self.assertGreater(len(set(views)),8)
        first = interactive_aircraft.render('b738',35,27,1)
        subdegree = interactive_aircraft.render('b738',35.4,27,1)
        self.assertNotEqual(first.tobytes(),subdegree.tobytes())

    def test_continuous_renderer_rejects_invalid_camera(self):
        for yaw,pitch,zoom in ((float('nan'),27,1),(35,float('inf'),1),(35,27,float('nan'))):
            with self.assertRaises(ValueError):
                interactive_aircraft.render('b738',yaw,pitch,zoom)

    def test_model_zoom_is_centered_and_clipped(self):
        contact = data.Contact("p", cs="ZOOM TEST", actype="B738")
        for zoom in (.75, 1, 1.25, 1.5, 2):
            state = ui.UI(view="model", contacts=[contact], model_zoom=zoom)
            im = Image.frombytes("1", (400,240), ui.render(state))
            expected = interactive_aircraft.render("b738", 35, 27, zoom)
            self.assertEqual(im.crop((0,32,400,192)).tobytes(), expected.tobytes())
            self.assertIsNone(im.crop((0,215,400,240)).getbbox())

    def test_detail_photo_is_restored_and_model_has_its_own_page(self):
        contact = data.Contact("a", cs="TEST", actype="A320", lat=37.6, lon=-122.4)
        photo = Image.new("1", (168, 92), 1)
        state = ui.UI(view="detail", contacts=[contact], photo=photo)
        detail = Image.frombytes("1", (400, 240), ui.render(state))
        self.assertEqual(detail.crop((18, 82, 186, 174)).tobytes(), photo.tobytes())
        state.view = "model"
        model = Image.frombytes("1", (400, 240), ui.render(state))
        self.assertNotEqual(model.tobytes(), detail.tobytes())
        self.assertEqual(radar_3d.render("a320", 0, 360, 144).size, (360, 144))

    def test_3d_models_rotate_and_fit_the_inset(self):
        for kind in ("a320", "b738", *MODELS, "jet", "prop", "turboprop", "heli"):
            with self.subTest(kind=kind):
                images = [radar_3d.render(kind, frame) for frame in (0, 30, 60, 90)]
                self.assertGreater(len({im.tobytes() for im in images}), 1)
                for im in images:
                    self.assertEqual(im.size, (168, 78))
                    self.assertEqual(im.mode, "1")
                    box = im.getbbox()
                    self.assertIsNotNone(box)
                    self.assertGreater(box[0], 0)
                    self.assertGreater(box[1], 0)
                    self.assertLess(box[2], 168)
                    self.assertLess(box[3], 78)

    def test_non_matching_aircraft_are_labeled_as_approximations(self):
        self.assertEqual(radar_3d.model_for("A320"), ("a320", "A320  3D"))
        self.assertIn("REF", radar_3d.model_for("A321")[1])
        self.assertEqual(radar_3d.model_for(" b738 "), ("b738", "737-800  3D"))
        self.assertIn("REF", radar_3d.model_for("B737")[1])
        for code in ("B77W", "E195", "R22", None):
            self.assertIn("APPROX", radar_3d.model_for(code)[1])

    def test_common_aircraft_types_and_references(self):
        for code, kind in (("B38M", "b38m"), ("E75L", "e175"), ("E75S", "e175"),
                           ("E175", "e175"), ("B789", "b789")):
            with self.subTest(code=code):
                model, label = radar_3d.model_for(code.lower())
                self.assertEqual(model, kind)
                self.assertIn("3D", label)
        for code, kind in (("C172", "c172"), ("B39M", "b38m"),
                           ("B788", "b789"), ("B78X", "b789"), ("E170", "e175")):
            model, label = radar_3d.model_for(code)
            self.assertEqual(model, kind)
            self.assertIn("REF", label)

    def test_common_aircraft_rotations_and_model_pages(self):
        for kind, code in (("c172", "C172"), ("e175", "E75L"),
                           ("b38m", "B38M"), ("b789", "B789")):
            with self.subTest(kind=kind):
                self.assertIsNotNone(radar_3d.atlas(kind, 400, 160))
                for frame in range(120):
                    im = radar_3d.render(kind, frame, 400, 160)
                    self.assertEqual(im.size, (400,160))
                    self.assertEqual(im.mode, "1")
                    box = im.getbbox()
                    self.assertIsNotNone(box)
                    self.assertTrue(2 <= box[0] < box[2] <= 398)
                    self.assertTrue(2 <= box[1] < box[3] <= 158)
                contact = data.Contact("preview", cs="PREVIEW", actype=code)
                state = ui.UI(view="model", contacts=[contact])
                im = Image.frombytes("1", (400,240), ui.render(state))
                self.assertEqual(im.crop((0,32,400,192)).tobytes(),
                                 interactive_aircraft.render(kind,35,27,1).tobytes())
                self.assertIsNone(im.crop((0,215,400,240)).getbbox())

    def test_missing_new_model_atlas_falls_back_safely(self):
        radar_3d.render.cache_clear()
        original = radar_3d.atlas
        with patch.object(radar_3d, "atlas", side_effect=lambda kind, w=168,h=78:
                          None if kind == "b38m" else original(kind,w,h)), \
                patch.object(interactive_aircraft, "render", side_effect=OSError("unavailable")):
            state = ui.UI(view="model", contacts=[data.Contact("p", actype="B38M")])
            im = Image.frombytes("1", (400,240), ui.render(state))
            self.assertEqual(im.crop((0,32,400,192)).tobytes(),
                             radar_3d.render("jet", 0, 400,160).tobytes())
        radar_3d.render.cache_clear()

    def test_737_full_rotation_fits_model_page(self):
        for frame in range(120):
            im = radar_3d.render("b738", frame, 400, 160)
            self.assertEqual(im.mode, "1")
            box = im.getbbox()
            self.assertIsNotNone(box)
            self.assertTrue(2 <= box[0] < box[2] <= 398)
            self.assertTrue(2 <= box[1] < box[3] <= 158)
        contact = data.Contact("b", cs="TEST737", actype="B738")
        im = Image.frombytes("1", (400,240), ui.render(ui.UI(view="model", contacts=[contact])))
        self.assertEqual(im.crop((0,32,400,192)).tobytes(),
                         interactive_aircraft.render("b738",35,27,1).tobytes())

    def test_footer_text_is_uniform_uppercase_ascii(self):
        self.assertEqual(ui._footer_text("swipe ↑↓ · tap detail"),
                         "SWIPE UP/DOWN | TAP DETAIL")

    def test_close_follow_aircraft_silhouette_has_wings_and_tail(self):
        points = ui.aircraft_silhouette_polygon(0, 0, 0, 10)
        xs, ys = zip(*points)
        self.assertGreater(max(xs) - min(xs), 17)
        self.assertGreater(max(ys) - min(ys), 23)

    def test_predicted_aircraft_position_extends_track_without_gap(self):
        contact = data.Contact(
            "abc", lat=37.2, lon=-122.2,
            track=[(37.0, -122.0), (37.1, -122.1)])
        points = ui._track_points_to_contact(contact)
        self.assertEqual(points[-1], (contact.lat, contact.lon))
        self.assertEqual(len(points), 3)

        # Do not duplicate a fresh measured endpoint.
        contact.track.append((contact.lat, contact.lon))
        self.assertEqual(len(ui._track_points_to_contact(contact)), 3)

    def test_aircraft_icon_size_tracks_aircraft_class(self):
        self.assertLess(ui.aircraft_size_factor("C172"),
                        ui.aircraft_size_factor("A320"))
        self.assertLess(ui.aircraft_size_factor("A320"),
                        ui.aircraft_size_factor("A388"))
        self.assertEqual(ui.aircraft_size_factor(None), 1.0)

    def test_list_header_has_clear_space_before_first_aircraft(self):
        box = ui.font(9).getbbox("CALLSIGN")
        header_bottom = ui.LIST_HEAD_Y + box[3] - box[1]
        self.assertGreaterEqual(ui.LIST_TOP - header_bottom, 4)

    def test_reserved_strip_is_always_black(self):
        contact = data.Contact("a", cs="TEST", lat=37.4, lon=-122.1,
                               dst=10, gnd=True, spd=0)
        state = ui.UI(view="list", contacts=[contact], selected=0,
                      age=99, error="HTTP 429", place_label="TEST")
        frame = Image.frombytes("1", (ui.W, ui.H), ui.render(state)).convert("L")
        strip = frame.crop((0, ui.CONTENT_BOTTOM, ui.W, ui.H))
        self.assertEqual(strip.getbbox(), None)

    def test_all_screens_preserve_toolbar_with_routes_and_long_labels(self):
        contact = data.Contact("abc", cs="LONGCALLSIGN123", lat=37.6, lon=-122.4,
                               alt=38000, spd=450, dst=25, trk=140)
        route = data.Route("LONG", origin_code="SFO", dest_code="LAX",
                           origin_lat=37.62, origin_lon=-122.38,
                           dest_lat=33.94, dest_lon=-118.41)
        for view in ("path", "map", "list", "detail", "model"):
            for error in (None, "HTTP 429"):
                with self.subTest(view=view, error=error):
                    state = ui.UI(view=view, contacts=[contact], route=route,
                                  center=(37.63, -122.41),
                                  map_center=(37.6, -122.4), zoom=12,
                                  age=0, error=error, hint="A VERY LONG STATUS " * 8)
                    frame = Image.frombytes("1", (ui.W, ui.H), ui.render(state))
                    self.assertIsNone(frame.crop((0, ui.CONTENT_BOTTOM, ui.W, ui.H)).getbbox())


class AircraftImportTests(unittest.TestCase):
    def test_material_metadata_and_parent_exclusion(self):
        triangle = ('OBJECT poly\nname "skin"\nnumvert 3\n0 0 0\n1 0 0\n'
                    '0 1 0\nnumsurf 1\nSURF 0x30\nmat 0\nrefs 3\n'
                    '0 0 0\n1 1 0\n2 0 1\nkids 0\n')
        source = ('AC3Db\nMATERIAL "glass" rgb 0 0 0 amb 0 0 0 emis 0 0 0 '
                  'spec 0 0 0 shi 1 trans 0.5\nOBJECT world\nkids 2\n'
                  'OBJECT group\nname "interior"\nkids 1\n'+triangle+triangle)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'fixture.ac'
            path.write_text(source)
            records = read_ac(path, (2,3,4), metadata=True,
                              object_filter=lambda n: visible('c172', n))
            self.assertEqual(len(records), 1)
            name, points, material = records[0]
            self.assertEqual(name, 'skin')
            self.assertEqual(points, [(2,3,4),(3,3,4),(2,4,4)])
            self.assertEqual(material, ('glass',(0,0,0),.5))
            # A transparent material takes the glazing finish. This assertion
            # used to expect the dark finish (1), from before glazing was split
            # off it; see BLENDER_RENDERING.md and the glazing cases below.
            self.assertEqual(shade('e175', name, material), 4)

    def test_airborne_filters_keep_cessna_fixed_gear(self):
        self.assertTrue(visible('c172', 'LeftWheelStrut'))
        self.assertFalse(visible('c172', 'BeaconOffX'))
        self.assertFalse(visible('c172', 'landinglight'))
        self.assertFalse(visible('c172', 'BaggageDoorHotSpot'))
        self.assertFalse(visible('b38m', 'mlg.tireL'))
        self.assertTrue(visible('b38m', 'n1.interior'))
        self.assertTrue(visible('b38m', 'n1.pylon'))
        self.assertFalse(visible('e175', 'gear.l'))
        self.assertTrue(visible('e175', 'nacelle'))
        self.assertFalse(visible('b789', 'RightWheelBack'))
        self.assertTrue(visible('b789', 'no1pylon'))

    def test_studio_finishes_preserve_aircraft_details(self):
        self.assertEqual(shade('a320', 'windshield', ('glass', (.1,.1,.1), .4)), 4)
        self.assertEqual(shade('e175', 'cylinder.003', ('clear', (0,0,0), .592)), 4)
        self.assertEqual(shade('b738', 'intake-ring', ('aluminum', (.7,.7,.7), 0)), 2)
        self.assertEqual(shade('e175', 'flap.l', ('paint', (.8,.8,.8), 0)), 3)
        self.assertEqual(shade('b789', 'fuselage', ('paint', (.8,.8,.8), 0)), 0)
        # The dark finish is opaque, so it must not be caught by the glazing rule.
        self.assertEqual(shade('e175', 'skin', ('black', (0,0,0), 0)), 1)


if __name__ == "__main__":
    unittest.main()
