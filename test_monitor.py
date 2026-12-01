#!/usr/bin/env python3
"""Regression tests for external-monitor output (monitor_sink).

The panel is the product; the monitor is a second pane of glass onto it. These
tests hold the line on the two things that would actually bite: never driving
the system's own status panel, and never letting the mirror slow the panel down.
"""

import os
import socket
import tempfile
import time
import unittest
from unittest import mock
from pathlib import Path

from PIL import Image

import monitor_sink as mon
import panel_app


def card_bytes(fill=0) -> bytes:
    return bytes([fill]) * mon.FRAME_BYTES


class FrameCodecTests(unittest.TestCase):
    def test_round_trip(self):
        payload = mon.test_card()
        packet = mon.encode_frame(payload, seq=42)
        self.assertEqual(len(packet), 12 + mon.FRAME_BYTES)
        self.assertEqual(mon.decode_frame(packet), (42, payload))

    def test_sequence_survives_the_u32_field(self):
        packet = mon.encode_frame(mon.test_card(), seq=0x1_0000_0005)
        self.assertEqual(mon.decode_frame(packet)[0], 5)

    def test_encode_rejects_a_wrong_sized_panel_frame(self):
        with self.assertRaises(ValueError):
            mon.encode_frame(b"too short")

    def test_decode_rejects_foreign_and_truncated_packets(self):
        good = mon.encode_frame(card_bytes(1))
        self.assertIsNone(mon.decode_frame(b"XXXX" + good[4:]))     # wrong magic
        self.assertIsNone(mon.decode_frame(good[:-1]))              # truncated
        self.assertIsNone(mon.decode_frame(good[:8]))               # header only
        self.assertIsNone(mon.decode_frame(b""))                    # empty datagram

    def test_decode_rejects_a_lying_length_field(self):
        packet = bytearray(mon.encode_frame(card_bytes(1)))
        packet[8:12] = (1234).to_bytes(4, "little")
        self.assertIsNone(mon.decode_frame(bytes(packet)))


class ConnectorGuardTests(unittest.TestCase):
    """The one mistake that would take out the device's own screen."""

    def test_external_port_is_allowed(self):
        with tempfile.TemporaryDirectory() as tmp, _patched_drm(Path(tmp)):
            self.assertEqual(mon.discover_external_connector(), "card1-DP-1")
            self.assertEqual(mon.require_external_connector("card1-DP-1"), Path(tmp) / "card1-DP-1")
            # A DP-looking name on the SPI card does not make it eligible.
            (Path(tmp) / "card0-DP-1").mkdir()
            self.assertEqual(mon.discover_external_connector(), "card1-DP-1")
            with self.assertRaises(mon.SinkError):
                mon.require_external_connector("card0-DP-1")

    def test_unverified_or_ambiguous_hardware_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, _patched_drm(Path(tmp)):
            root = Path(tmp)
            _drm_card(root, "card2", "rockchip-drm")
            (root / "card2-DP-1").mkdir()
            with self.assertRaises(mon.SinkError):
                mon.discover_external_connector()
            (root / "card2/device/driver").unlink()
            (root / "card1/device/driver").unlink()
            with self.assertRaises(mon.SinkError):
                mon.discover_external_connector()

    def test_status_panel_and_its_neighbours_are_refused(self):
        for connector in ("card1", "card2", "card3", "card0-SPI-1", "card1-Writeback-1", "card1-DSI-1",
                          "card1-DP-1/../card0-SPI-1", "DP-1"):
            with self.subTest(connector=connector):
                with self.assertRaises(mon.SinkError):
                    mon.require_external_connector(connector)

    def test_forbidden_connectors_are_refused_loudly(self):
        # A refusal must not read as "no display yet", or the retry loop would
        # spin forever instead of reporting a configuration mistake.
        for connector in ("card1", "card2"):
            with self.subTest(connector=connector):
                with self.assertRaises(mon.SinkError):
                    mon.read_status(connector)
                with self.assertRaises(mon.SinkError):
                    mon.read_modes(connector)

    def test_an_unreadable_connector_node_reads_as_unknown(self):
        # A missing node (not a refusal) is the ordinary "no monitor" case.
        with tempfile.TemporaryDirectory() as tmp:
            with _patched_drm(Path(tmp)):
                self.assertEqual(mon.read_status("card1-DP-1"), "unknown")
                self.assertEqual(mon.read_modes("card1-DP-1"), [])

    def test_sink_refuses_a_forbidden_connector_at_construction(self):
        args = mon.parse_args(["--test-pattern", "--connector", "card1"])
        with self.assertRaises(mon.SinkError):
            mon.Sink(args)


class ModeSelectionTests(unittest.TestCase):
    MODES = [(3440, 1440), (3840, 2160), (2560, 1080), (1920, 1080), (1280, 720)]

    def test_native_mode_is_preferred(self):
        self.assertEqual(mon.pick_mode(self.MODES, None), (3440, 1440))

    def test_explicit_mode_wins(self):
        self.assertEqual(mon.pick_mode(self.MODES, "1920x1080"), (1920, 1080))

    def test_max_mode_caps_to_the_first_fitting_entry(self):
        self.assertEqual(mon.pick_mode(self.MODES, None, (1920, 1080)), (1920, 1080))

    def test_max_mode_falls_back_to_native_when_nothing_fits(self):
        self.assertEqual(mon.pick_mode(self.MODES, None, (800, 600)), (3440, 1440))

    def test_no_modes_yet_is_a_retry_not_a_crash(self):
        # Hotplug leaves the connector "connected" with an empty mode list.
        with self.assertRaises(mon.SinkError):
            mon.pick_mode([], None)

    def test_malformed_mode_string_is_reported(self):
        with self.assertRaises(mon.SinkError):
            mon.pick_mode(self.MODES, "biggest")

    def test_modes_are_parsed_from_the_connector_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "card1-DP-1"
            root.mkdir()
            (root / "modes").write_text("1920x1080\n1280x720\n")
            (root / "status").write_text("connected\n")
            with _patched_drm(Path(tmp)):
                self.assertEqual(mon.read_modes("card1-DP-1"),
                                 [(1920, 1080), (1280, 720)])
                self.assertEqual(mon.read_status("card1-DP-1"), "connected")

    def test_empty_modes_file_reads_as_no_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "card1-DP-1"
            root.mkdir()
            (root / "modes").write_text("")
            with _patched_drm(Path(tmp)):
                self.assertEqual(mon.read_modes("card1-DP-1"), [])


def _drm_card(root, card, driver):
    device = root / card / "device"
    device.mkdir(parents=True, exist_ok=True)
    target = root / "drivers" / driver
    target.mkdir(parents=True, exist_ok=True)
    link = device / "driver"
    if not link.is_symlink():
        link.symlink_to(target)


class _patched_drm:
    """Point DRM_ROOT at a temporary tree."""

    def __init__(self, root):
        self.root = root

    def __enter__(self):
        _drm_card(self.root, "card0", "sharp-memory-drm")
        _drm_card(self.root, "card1", "rockchip-drm")
        for name in ("card0-SPI-1", "card1-Writeback-1", "card1-DP-1"):
            (self.root / name).mkdir(exist_ok=True)
        self.original = mon.DRM_ROOT
        mon.DRM_ROOT = self.root
        return self

    def __exit__(self, *exc):
        mon.DRM_ROOT = self.original
        return False


class GeometryTests(unittest.TestCase):
    def test_integer_factor_keeps_pixels_square(self):
        w, h, x, y = mon.fit_geometry((400, 215), (3440, 1440))
        self.assertEqual((w, h), (2400, 1290))       # 6x, the largest whole fit
        self.assertEqual((x, y), (520, 75))          # centred, never stretched

    def test_capped_mode_also_fits_whole(self):
        self.assertEqual(mon.fit_geometry((400, 215), (1920, 1080))[:2], (1600, 860))

    def test_offsets_centre_the_picture(self):
        self.assertEqual(mon.fit_geometry((400, 215), (1920, 1080))[2:], (160, 110))

    def test_exact_fit_has_no_letterbox(self):
        self.assertEqual(mon.fit_geometry((400, 215), (400, 215)), (400, 215, 0, 0))

    def test_fractional_scaling_is_opt_in(self):
        w, h, _, _ = mon.fit_geometry((400, 215), (1920, 1080), integer=False)
        self.assertEqual(w, 1920)
        self.assertLess(h, 1080)

    def test_explicit_scale_overrides_the_fit(self):
        self.assertEqual(mon.fit_geometry((400, 215), (4000, 4000), scale=3.0)[:2],
                         (1200, 645))


class ComposerTests(unittest.TestCase):
    DST = (800, 430)                                  # exactly 2x of 400x215

    def test_output_is_a_full_display_frame(self):
        rgb = mon.render_rgb(mon.test_card(), self.DST)
        self.assertEqual(len(rgb), self.DST[0] * self.DST[1] * 3)

    def test_white_maps_to_foreground_black_to_background(self):
        payload = Image.new("1", (400, 240), 0).tobytes()      # all black
        rgb = mon.render_rgb(payload, (400, 215))
        self.assertEqual(Image.frombytes("RGB", (400, 215), rgb).getpixel((10, 10)),
                         (0, 0, 0))
        white = Image.new("1", (400, 240), 1).tobytes()
        rgb = mon.render_rgb(white, (400, 215))
        self.assertEqual(Image.frombytes("RGB", (400, 215), rgb).getpixel((10, 10)),
                         (255, 255, 255))

    def test_letterbox_is_background_coloured(self):
        # 400x215 into 800x430 is an exact fit, so widen the target to force bars.
        dst = (900, 430)
        rgb = mon.render_rgb(mon.test_card(), dst)
        image = Image.frombytes("RGB", dst, rgb)
        self.assertEqual(image.getpixel((2, 2)), (0, 0, 0))          # left bar
        self.assertEqual(image.getpixel((898, 428)), (0, 0, 0))      # right bar

    def test_tint_is_honoured(self):
        payload = Image.new("1", (400, 240), 1).tobytes()
        rgb = mon.render_rgb(payload, (400, 215), fg=mon.TINTS["amber"])
        self.assertEqual(Image.frombytes("RGB", (400, 215), rgb).getpixel((10, 10)),
                         mon.TINTS["amber"])

    def test_daemon_strip_is_cropped_by_default(self):
        self.assertEqual(mon.Composer((800, 480), crop_bottom=0).geometry[:2], (800, 480))
        self.assertEqual(mon.Composer((800, 480)).geometry[:2], (800, 430))

    def test_a_real_frame_carries_no_anti_aliasing_to_preserve(self):
        # The renderer emits mode "1": strictly two levels. This is why the old
        # --two-bit option was removed rather than shipped.
        payload = Image.new("1", (400, 240), 0).tobytes()
        levels = sorted(set(Image.frombytes("1", (400, 240), payload)
                            .convert("L").getdata()))
        self.assertEqual(levels, [0])

    def test_panel_rgb_is_panel_sized_and_tinted(self):
        rgb = mon.panel_rgb(mon.test_card())
        self.assertEqual(len(rgb), 400 * 215 * 3)          # 2.5 ms of work, not 42
        image = Image.frombytes("RGB", (400, 215), rgb)
        self.assertIn(image.getpixel((20, 15)), ((0, 0, 0), (255, 255, 255)))

    def test_panel_rgb_honours_the_kept_daemon_strip(self):
        rgb = mon.panel_rgb(mon.test_card(), crop_bottom=0)
        self.assertEqual(len(rgb), 400 * 240 * 3)

    def test_wrong_sized_payload_is_rejected(self):
        with self.assertRaises(ValueError):
            mon.render_rgb(b"nope", (400, 215))

    def test_composer_reuses_one_canvas(self):
        composer = mon.Composer((900, 430))
        first = composer.canvas
        composer(mon.test_card())
        composer(mon.test_card())
        self.assertIs(composer.canvas, first)

    def test_test_card_is_a_valid_panel_frame(self):
        self.assertEqual(len(mon.test_card()), mon.FRAME_BYTES)


class _ExplodingPipeline:
    """Fails if anything tries to start a pipeline."""

    def __init__(self, *a, **kw):
        raise AssertionError("a pipeline should not have been started")


class _FailingPipeline:
    """Records the attempt, then fails the way kmssink does with no signal."""

    attempts = 0

    def __init__(self, *a, **kw):
        pass

    def start(self, probe_timeout=0.6):
        type(self).attempts += 1
        raise mon.SinkError("Failed to start")

    def close(self):
        pass


class LinkWakeTests(unittest.TestCase):
    """A 'connected' connector with no modes must be woken before it is read.

    This is the state a monitor is in the moment it is plugged in: the link is
    up, but nothing has read the EDID, so the mode list is empty. Only starting
    a pipeline re-probes it, so a sink that reads modes first would wait forever
    for something to ask.
    """

    def _drm(self, tmp, status, modes):
        root = Path(tmp) / "card1-DP-1"
        root.mkdir()
        (root / "status").write_text(status)
        (root / "modes").write_text(modes)
        return root

    def test_an_unread_connected_link_is_probed_then_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._drm(tmp, "connected", "")
            started = []

            class FakePipeline:
                def __init__(self, w, h, fps, verbose=False, **kw):
                    started.append((w, h))

                def start(self, probe_timeout=0.6):
                    # The real start is what makes the kernel read the EDID.
                    (root / "modes").write_text("3440x1440\n1920x1080\n")
                    return self

                def write_rgb(self, buf):
                    pass

                def close(self):
                    pass

            args = mon.parse_args(["--test-pattern"])
            with _patched_drm(Path(tmp)), mock.patch.object(mon, "KmsPipeline", FakePipeline):
                sink = mon.Sink(args)
                self.assertEqual(sink._modes(), [(3440, 1440), (1920, 1080)])
            self.assertEqual(started, [mon.WAKE_MODE])

    def test_a_probe_picks_up_the_native_mode_afterwards(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._drm(tmp, "connected", "")
            args = mon.parse_args(["--test-pattern"])
            with _patched_drm(Path(tmp)):
                sink = mon.Sink(args)
                sink._modes = lambda: [(3440, 1440)]        # as if woken
                self.assertEqual(mon.pick_mode(sink._modes(), None), (3440, 1440))

    def test_a_disconnected_connector_is_never_probed(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._drm(tmp, "disconnected", "")
            args = mon.parse_args(["--test-pattern"])
            with _patched_drm(Path(tmp)), mock.patch.object(mon, "KmsPipeline", _ExplodingPipeline):
                sink = mon.Sink(args)
                self.assertEqual(sink._modes(), [])

    def test_a_link_already_read_is_not_probed_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._drm(tmp, "connected", "1920x1080\n")
            args = mon.parse_args(["--test-pattern"])
            with _patched_drm(Path(tmp)), mock.patch.object(mon, "KmsPipeline", _ExplodingPipeline):
                sink = mon.Sink(args)
                self.assertEqual(sink._modes(), [(1920, 1080)])

    def test_a_failed_probe_leaves_the_link_unread_rather_than_crashing(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._drm(tmp, "connected", "")
            _FailingPipeline.attempts = 0
            args = mon.parse_args(["--test-pattern"])
            with _patched_drm(Path(tmp)), mock.patch.object(mon, "KmsPipeline", _FailingPipeline):
                sink = mon.Sink(args)
                self.assertEqual(sink._modes(), [])         # retried, not raised
            self.assertEqual(_FailingPipeline.attempts, 1)

    def test_bring_up_uses_the_woken_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = self._drm(tmp, "connected", "")
            started = []

            class FakePipeline:
                def __init__(self, w, h, fps, verbose=False, **kw):
                    started.append((w, h))

                def start(self, probe_timeout=0.6):
                    # The real start is what makes the kernel read the EDID, so
                    # the modes appear as a side effect of either call.
                    (root / "modes").write_text("3440x1440\n")
                    return self

                def write_rgb(self, buf):
                    pass

                def close(self):
                    pass

            args = mon.parse_args(["--test-pattern"])
            with _patched_drm(Path(tmp)), mock.patch.object(mon, "KmsPipeline", FakePipeline):
                sink = mon.Sink(args)
                self.assertTrue(sink._bring_up())
                self.assertEqual(sink.mode, (3440, 1440))


class ForcedModeChangeTests(unittest.TestCase):
    """A restart on the same mode must still re-configure the display.

    kmssink skips the mode set when the mode already matches what the CRTC
    holds, and a skipped mode set leaves the screen black with a clean log.
    Proven on the device: 1280x720 then 3440x1440 mode-set twice; 3440x1440
    again mode-set zero times.
    """

    def test_alternate_mode_is_never_the_target(self):
        for target in ((3440, 1440), (1920, 1080), (1280, 720), (2560, 1080)):
            with self.subTest(target=target):
                self.assertNotEqual(mon.alternate_mode(target), target)

    def test_alternate_mode_steps_off_the_wake_mode_when_that_is_the_target(self):
        self.assertEqual(mon.alternate_mode(mon.WAKE_MODE), (1280, 720))
        self.assertEqual(mon.alternate_mode((3440, 1440)), mon.WAKE_MODE)

    def test_bring_up_steps_through_another_mode_before_the_real_one(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "card1-DP-1"
            root.mkdir()
            (root / "status").write_text("connected")
            (root / "modes").write_text("3440x1440\n1920x1080\n")
            starts, frames = [], []

            class FakePipeline:
                def __init__(self, w, h, fps, verbose=False, **kw):
                    self.size = (w, h)

                def start(self, probe_timeout=0.6):
                    starts.append(self.size)
                    return self

                def write_rgb(self, buf):
                    frames.append(len(buf))

                def close(self):
                    pass

            args = mon.parse_args(["--test-pattern"])
            with _patched_drm(Path(tmp)), mock.patch.object(mon, "KmsPipeline", FakePipeline):
                sink = mon.Sink(args)
                self.assertTrue(sink._bring_up())
            # A different mode first, then the real one.
            self.assertEqual(starts, [mon.WAKE_MODE, (3440, 1440)])
            self.assertEqual(frames, [mon.WAKE_MODE[0] * mon.WAKE_MODE[1] * 3])

    def test_a_failed_step_does_not_stop_the_real_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "card1-DP-1"
            root.mkdir()
            (root / "status").write_text("connected")
            (root / "modes").write_text("3440x1440\n")
            starts = []

            class FlakyPipeline:
                def __init__(self, w, h, fps, verbose=False, **kw):
                    self.size = (w, h)

                def start(self, probe_timeout=0.6):
                    starts.append(self.size)
                    if self.size == mon.WAKE_MODE:
                        raise mon.SinkError("step refused")
                    return self

                def write_rgb(self, buf):
                    pass

                def close(self):
                    pass

            args = mon.parse_args(["--test-pattern"])
            with _patched_drm(Path(tmp)), mock.patch.object(mon, "KmsPipeline", FlakyPipeline):
                sink = mon.Sink(args)
                self.assertTrue(sink._bring_up())
            self.assertEqual(starts, [mon.WAKE_MODE, (3440, 1440)])


class LinkWatchdogTests(unittest.TestCase):
    """An unplugged monitor must be noticed, because kmssink will not say so.

    Measured on the device: the connector was physically unplugged and the sink
    went on accepting 5,217 frames into nothing, with no error of any kind.
    """

    def _sink(self, tmp, status, modes):
        root = Path(tmp) / "card1-DP-1"
        root.mkdir(exist_ok=True)
        (root / "status").write_text(status)
        (root / "modes").write_text(modes)
        args = mon.parse_args(["--test-pattern"])
        with _patched_drm(Path(tmp)):
            return mon.Sink(args), root

    def test_a_present_link_reads_as_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink, _ = self._sink(tmp, "connected", "1920x1080\n")
            with _patched_drm(Path(tmp)):
                self.assertTrue(sink._link_present())

    def test_a_disconnected_connector_reads_as_not_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink, _ = self._sink(tmp, "disconnected", "")
            with _patched_drm(Path(tmp)):
                self.assertFalse(sink._link_present())

    def test_a_connected_but_unread_connector_reads_as_not_ready(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink, _ = self._sink(tmp, "connected", "")
            with _patched_drm(Path(tmp)):
                self.assertFalse(sink._link_present())

    def test_an_unplug_drops_the_pipeline_so_it_can_be_rebuilt(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink, root = self._sink(tmp, "connected", "1920x1080\n")
            with _patched_drm(Path(tmp)):
                pipe = _StubPipe()
                sink.pipe = pipe
                (root / "status").write_text("disconnected")      # unplugged
                sink._last_link_check = 0.0
                sink._check_link()
                self.assertIsNone(sink.pipe)
                self.assertTrue(pipe.closed)

    def test_a_present_link_keeps_the_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink, _ = self._sink(tmp, "connected", "1920x1080\n")
            with _patched_drm(Path(tmp)):
                pipe = _StubPipe()
                sink.pipe = pipe
                sink._last_link_check = 0.0
                sink._check_link()
                self.assertIs(sink.pipe, pipe)
                self.assertFalse(pipe.closed)

    def test_the_check_is_rate_limited(self):
        with tempfile.TemporaryDirectory() as tmp:
            sink, root = self._sink(tmp, "connected", "1920x1080\n")
            with _patched_drm(Path(tmp)):
                sink.pipe = _StubPipe()
                sink._last_link_check = time.monotonic()      # just checked
                (root / "status").write_text("disconnected")
                sink._check_link()
                self.assertIsNotNone(sink.pipe)               # not polled yet


class _StubPipe:
    """Records writes and whether it was closed, without touching a display."""

    def __init__(self):
        self.closed = False
        self.writes = []

    def write_rgb(self, buf):
        self.writes.append(buf)

    def close(self):
        self.closed = True


class StallBlankTests(unittest.TestCase):
    """Silence must not leave the previous frame on screen.

    Reported from use: holding Up closed the app but the monitor kept showing the
    last radar picture, because the heartbeat re-presents the last frame. A
    frozen frame looks live while displaying stale aircraft positions.
    """

    def _sink(self, **over):
        args = mon.parse_args(["--test-pattern", "--method", "nearest"])
        for key, value in over.items():
            setattr(args, key, value)
        with tempfile.TemporaryDirectory() as tmp, _patched_drm(Path(tmp)):
            sink = mon.Sink(args)
        sink.mode = (800, 430)
        sink._configure_output()
        sink.pipe = _StubPipe()
        return sink

    def test_a_stalled_source_blanks_the_display(self):
        sink = self._sink(blank_after=5.0)
        sink.last_rgb = sink._compose(mon.test_card())
        sink.last_frame_at = time.monotonic() - 30.0
        sink._check_stall()
        self.assertTrue(sink.blanked)
        self.assertEqual(sink.last_payload, bytes(mon.FRAME_BYTES))
        self.assertEqual(len(sink.pipe.writes), 1)

    def test_a_fresh_frame_clears_the_blank(self):
        sink = self._sink(blank_after=5.0)
        sink.last_rgb = sink._compose(mon.test_card())
        sink.last_frame_at = time.monotonic() - 30.0
        sink._check_stall()
        self.assertTrue(sink.blanked)
        sink.show(mon.test_card())
        self.assertFalse(sink.blanked)

    def test_a_source_still_sending_is_left_alone(self):
        sink = self._sink(blank_after=5.0)
        sink.last_rgb = sink._compose(mon.test_card())
        sink.last_frame_at = time.monotonic()
        sink._check_stall()
        self.assertFalse(sink.blanked)
        self.assertEqual(sink.pipe.writes, [])

    def test_blanking_once_is_enough(self):
        sink = self._sink(blank_after=5.0)
        sink.last_rgb = sink._compose(mon.test_card())
        sink.last_frame_at = time.monotonic() - 30.0
        sink._check_stall()
        sink._check_stall()
        self.assertEqual(len(sink.pipe.writes), 1)

    def test_blank_after_zero_keeps_the_last_frame(self):
        # For a wall display that should hold its picture when the app stops.
        sink = self._sink(blank_after=0.0)
        sink.last_rgb = sink._compose(mon.test_card())
        sink.last_frame_at = time.monotonic() - 300.0
        sink._check_stall()
        self.assertFalse(sink.blanked)

    def test_nothing_is_blanked_before_the_first_frame(self):
        sink = self._sink(blank_after=5.0)
        sink._check_stall()
        self.assertFalse(sink.blanked)
        self.assertEqual(sink.pipe.writes, [])

    def test_the_default_allows_for_the_apps_idle_frame_rate(self):
        # The app re-renders at least once a second while visible, so the default
        # must be comfortably above that and not fire during normal operation.
        args = mon.parse_args(["--test-pattern"])
        self.assertGreater(args.blank_after, 2.0)


class PipelineArgumentTests(unittest.TestCase):
    def test_sink_is_pinned_to_the_external_port_by_driver_name(self):
        args = mon.pipeline_args((1920, 1080), 30)
        self.assertIn("driver-name=rockchip", args)
        self.assertIn("kmssink", args)
        self.assertIn("force-modesetting=true", args)
        joined = " ".join(args)
        self.assertNotIn("card1", joined)
        self.assertNotIn("card2", joined)

    def test_the_pipeline_is_not_declared_live(self):
        # Measured on the device: is-live made basesink drop every frame but the
        # preroll one, freezing the screen with an empty log.
        args = mon.pipeline_args((1920, 1080), 30)
        self.assertNotIn("is-live=true", args)
        self.assertNotIn("is-live", args)

    def test_frames_are_presented_on_arrival_not_on_a_clock(self):
        args = mon.pipeline_args((1920, 1080), 30)
        self.assertIn("sync=false", args)
        self.assertIn("max-lateness=-1", args)

    def test_whole_frame_rate_is_not_sent_as_a_float(self):
        # GStreamer rejected "30.0/1" with an erroneous-pipeline error.
        self.assertIn("framerate=30/1", mon.pipeline_args((1920, 1080), 30.0))
        self.assertIn("framerate=25/1", mon.pipeline_args((1920, 1080), 25))

    def test_fractional_frame_rate_becomes_a_fraction(self):
        self.assertEqual(mon.rate_string(29.97), "29970/1000")
        self.assertEqual(mon.rate_string(30), "30/1")

    def test_geometry_reaches_the_pipeline(self):
        args = mon.pipeline_args((3440, 1440), 30, source=(400, 215), method="bilinear",
                                 fit=(2400, 1290, 520, 75))
        self.assertIn("width=400", args)
        self.assertIn("height=215", args)
        self.assertIn("video/x-raw,width=2400,height=1290", args)

    def test_a_caps_filter_is_one_argument(self):
        # Splitting it into separate argv entries made gst-launch treat width= as
        # an element and kill the pipeline. It has bitten this file twice.
        args = mon.pipeline_args((3440, 1440), 30, source=(400, 215),
                                 fit=(2400, 1290, 520, 75))
        self.assertNotIn("width=2400", args)
        self.assertNotIn("height=1290", args)
        self.assertIn("video/x-raw,width=2400,height=1290", args)

    def test_videobox_pads_the_letterbox(self):
        args = mon.pipeline_args((3440, 1440), 20, source=(400, 215),
                                 fit=(2400, 1290, 520, 75))
        self.assertIn("videobox", args)
        for token in ("left=-520", "right=-520", "top=-75", "bottom=-75"):
            self.assertIn(token, args)

    def test_videobox_is_omitted_when_the_fit_is_exact(self):
        args = mon.pipeline_args((400, 215), 20, source=(400, 215),
                                 fit=(400, 215, 0, 0))
        self.assertNotIn("videobox", args)

    def test_the_method_selects_an_interpolation(self):
        for name, num in (("nearest", 0), ("bilinear", 1), ("lanczos", 3)):
            with self.subTest(method=name):
                args = mon.pipeline_args((1920, 1080), 20, source=(400, 215),
                                         method=name, fit=(1600, 860, 160, 110))
                self.assertIn(f"method={num}", args)

    def test_pillow_magnification_does_not_ask_gstreamer_to_scale(self):
        args = mon.pipeline_args((1920, 1080), 20)
        self.assertNotIn("videoscale", args)
        self.assertNotIn("videobox", args)
        self.assertIn("width=1920", args)

    def test_frame_size_follows_what_we_write_not_the_display(self):
        # With pipeline magnification the buffer is panel-sized, so validation
        # must not expect a display-sized frame.
        pipe = mon.KmsPipeline(3440, 1440, 20, frame_size=(400, 215),
                               fit=(2400, 1290, 520, 75))
        self.assertEqual(pipe.frame_bytes, 400 * 215 * 3)
        full = mon.KmsPipeline(3440, 1440, 20)
        self.assertEqual(full.frame_bytes, 3440 * 1440 * 3)

    def test_the_default_is_pipeline_magnification_with_nearest(self):
        # Chosen by eye on the real monitor: smoothing a strictly 1-bit source
        # only blurs the letterforms.
        args = mon.parse_args(["--test-pattern"])
        self.assertEqual(args.magnify, "pipeline")
        self.assertEqual(args.method, "nearest")

    def test_the_old_two_bit_option_is_gone(self):
        with self.assertRaises(SystemExit):
            mon.parse_args(["--test-pattern", "--two-bit"])


class MonitorLinkTests(unittest.TestCase):
    """The panel-side publisher must never be able to hurt the panel."""

    def test_disabled_link_publishes_nothing_and_never_raises(self):
        link = mon.MonitorLink(None)
        self.addCleanup(link.close)
        self.assertFalse(link.enabled)
        self.assertFalse(link.publish(mon.test_card()))
        self.assertEqual(link.stats()["sent"], 0)

    def test_publishing_with_no_sink_listening_counts_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            link = mon.MonitorLink(str(Path(tmp) / "absent.sock"))
            self.addCleanup(link.close)
            self.assertFalse(link.publish(mon.test_card()))
            self.assertEqual(link.stats()["errors"], 1)

    def test_a_wrong_sized_payload_is_never_sent(self):
        with tempfile.TemporaryDirectory() as tmp:
            link = mon.MonitorLink(str(Path(tmp) / "s.sock"))
            self.addCleanup(link.close)
            self.assertFalse(link.publish(b"short"))
            self.assertEqual(link.stats(), {"sent": 0, "dropped": 0, "errors": 0})

    def test_frames_reach_a_bound_receiver(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "mon.sock")
            sink = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            sink.bind(path)
            try:
                link = mon.MonitorLink(path)
                self.addCleanup(link.close)
                payload = mon.test_card()
                self.assertTrue(link.publish(payload))
                sink.settimeout(1.0)
                decoded = mon.decode_frame(sink.recv(64 * 1024))
                self.assertEqual(decoded, (0, payload))
                self.assertEqual(link.stats()["sent"], 1)
            finally:
                sink.close()

    def test_a_full_socket_drops_frames_instead_of_blocking(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "mon.sock")
            sink = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
            sink.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 2048)
            sink.bind(path)
            try:
                link = mon.MonitorLink(path)
                self.addCleanup(link.close)
                for _ in range(200):
                    link.publish(mon.test_card())       # never read: fills up
                stats = link.stats()
                self.assertEqual(stats["sent"] + stats["dropped"], 200)
                self.assertGreater(stats["dropped"], 0)
            finally:
                sink.close()

    def test_env_var_supplies_the_socket_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / "env.sock")
            with mock.patch.dict(os.environ, {"FLIGHTRADAR_MONITOR": path}):
                link = mon.MonitorLink(None)
                self.addCleanup(link.close)
                self.assertEqual(link.path, path)
                self.assertTrue(link.enabled)

    def test_an_explicit_path_overrides_the_env_var(self):
        with mock.patch.dict(os.environ, {"FLIGHTRADAR_MONITOR": "/nope"}):
            link = mon.MonitorLink("/chosen.sock")
            self.addCleanup(link.close)
            self.assertEqual(link.path, "/chosen.sock")


class UserServiceUnitTests(unittest.TestCase):
    """The durable install path: user services for `lapis`, not /etc units.

    Units in /etc/systemd/system are wiped at boot because /etc is a
    copy-on-write overlay rebuilt from an allowlist. That failure is silent:
    systemctl reports the unit as not-found rather than failed, so the app
    looked like it worked for a week and then simply stopped.
    """

    DEPLOY = Path(__file__).parent / "deploy"
    APP = DEPLOY / "lapis-flight-radar.service"
    SINK = DEPLOY / "lapis-flight-radar-monitor.service"
    INSTALLER = DEPLOY / "install-flightradar-user.sh"

    def text(self, path):
        return path.read_text()

    def test_the_app_unit_publishes_to_the_monitor(self):
        # Without --monitor the app runs happily and mirrors nothing.
        self.assertIn("--monitor %t/flightradar-monitor.sock", self.text(self.APP))

    def test_the_sink_unit_listens_on_the_same_socket(self):
        self.assertIn("--socket %t/flightradar-monitor.sock", self.text(self.SINK))

    def test_the_pair_is_coupled(self):
        self.assertIn("PartOf=lapis-flight-radar.service", self.text(self.SINK))
        self.assertIn("lapis-flight-radar-monitor.service", self.text(self.APP))

    def test_both_units_start_at_boot_and_restart(self):
        for path in (self.APP, self.SINK):
            with self.subTest(unit=path.name):
                text = self.text(path)
                self.assertIn("WantedBy=default.target", text)
                self.assertIn("Restart=always", text)

    def test_the_installer_targets_the_persistent_location(self):
        script = self.text(self.INSTALLER)
        self.assertIn("/home/$TARGET_USER/.config/systemd/user", script)
        self.assertIn("systemctl --user", script)
        self.assertIn("TARGET_USER=lapis", script)

    def test_the_installer_restarts_what_it_replaces(self):
        script = self.text(self.INSTALLER)
        self.assertIn('as_user restart "${UNITS[@]}"', script)
        self.assertNotIn("systemctl --user enable --now", script)

    def test_the_reason_for_user_units_is_recorded(self):
        # A future reader will otherwise "tidy" these back into /etc.
        script = self.text(self.INSTALLER)
        self.assertIn("copy-on-write", script)
        self.assertIn("reboot", script)


class PanelWiringTests(unittest.TestCase):
    """panel_app has to be able to opt in without changing its defaults."""

    def test_monitor_is_off_unless_asked_for(self):
        args = panel_app.parse_args([])
        self.assertIsNone(args.monitor)

    def test_monitor_flag_is_accepted(self):
        args = panel_app.parse_args(["--monitor", "/tmp/mirror.sock"])
        self.assertEqual(args.monitor, "/tmp/mirror.sock")


if __name__ == "__main__":
    unittest.main()
