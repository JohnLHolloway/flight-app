#!/usr/bin/env python3
"""
Flight App — external monitor output (DisplayPort on TYPEC#1).

The panel app renders 400x240 1-bit frames through the mediated app-window API.
This is the *other* output: the same frames, magnified onto a monitor plugged
into the device's TYPEC#1 port (DP altmode), driven straight to the kernel
display layer with GStreamer.

    panel_app.py --monitor /tmp/flightradar-monitor.sock
        │  AF_UNIX datagram: "LPFM" + seq + len + 12000-byte panel frame
        │  best-effort — a missing or slow sink never blocks the panel
        ▼
    monitor_sink.py --socket /tmp/flightradar-monitor.sock
        │  1-bit frame → crop → integer upscale → tint → RGB
        ▼
    gst-launch-1.0  fdsrc fd=0 → rawvideoparse → videoconvert → kmssink
                    driver-name=rockchip   (TYPEC#1 external port)

Design notes
------------
* **kmssink is addressed by driver name, never by card index.** Discover the
  Rockchip DP-1 connector in sysfs (card1-DP-1 on this unit). Never select
  the SPI status panel or the writeback connector.
* **No GStreamer Python bindings.** The pipeline is a `gst-launch-1.0`
  subprocess and raw frames go to its stdin, so the sink needs nothing from the
  nix store beyond the plugins that already ship with the image.
* **Pacing is the sink's job.** `fdsrc is-live=true` plus `framerate` in
  `rawvideoparse` makes GStreamer present frames on the display clock, so the
  blocking write to the pipeline is the natural throttle. Overload becomes
  backpressure, which becomes dropped datagrams at the publisher — never a
  stalled panel app.
* **Hotplug is unreliable on this hardware.** A monitor that sees no signal can
  sleep and drop off the connector entirely. The fix that works is to start a
  pipeline: that re-probes the connector, re-reads EDID and wakes the panel.
  So failures are retried by rebuilding the pipeline, not by giving up.

Standalone use (no panel app needed)::

    python3 monitor_sink.py --test-pattern          # 1-bit test card
    python3 monitor_sink.py --image frame.png       # one rendered screen
    python3 monitor_sink.py --socket /tmp/x.sock    # live mirror

"""

from __future__ import annotations

import argparse
from collections import deque
import os
from pathlib import Path
import re
import socket
import signal
import struct
import subprocess
import sys
import threading
import time

from PIL import Image, ImageDraw, ImageOps

# ── the panel the app draws ─────────────────────────────────────────────────

PANEL_W, PANEL_H, PANEL_STRIDE = 400, 240, 50
FRAME_BYTES = PANEL_STRIDE * PANEL_H          # 400x240, 1 bit per pixel

# The bottom strip of the panel belongs to the display daemon and is never
# drawn by the app. On a monitor it would only ever be a dead band, so it is
# cropped by default — the app's own area is 400x215.
DAEMON_STRIP = 25
APP_W, APP_H = PANEL_W, PANEL_H - DAEMON_STRIP

FRAME_MAGIC = b"LPFM"

# ── the display this drives ─────────────────────────────────────────────────

DRM_ROOT = Path("/sys/class/drm")
SINK_DRIVER = "rockchip"  # kmssink/libdrm name
SYSFS_DRIVER = "rockchip-drm"  # kernel platform driver

DEFAULT_SOCKET = "/tmp/flightradar-monitor.sock"
DEFAULT_FPS = 30.0
# A freshly plugged monitor can report `connected` with an empty mode list and a
# zero-byte EDID: the link is there, nothing has read it yet. Starting a
# pipeline is what re-probes it, so this modest mode is used for that wake-up
# rather than the real one — the display is reconfigured with the native mode
# immediately afterwards.
WAKE_MODE = (1920, 1080)
DEFAULT_BG = (0, 0, 0)
DEFAULT_FG = (255, 255, 255)
TINTS = {
    "white": (255, 255, 255),
    "amber": (255, 190, 80),
    "green": (120, 240, 140),
    "ice": (170, 225, 255),
}

# Magnification interpolation, by name, used whichever backend enlarges the
# frame. The GStreamer names and numbers are from `gst-inspect-1.0 videoscale`.
SCALE_METHODS = {"nearest": 0, "bilinear": 1, "sinc": 2, "lanczos": 3,
                 "catrom": 8, "hermite": 6, "spline": 7, "mitchell": 9}
# Measured on the device, magnifying 400x215 to 3440x1440 at 20 fps:
#   pipeline: nearest 40 fps, bilinear 32 fps, lanczos 25 fps
#   Pillow:   nearest 24 fps, bilinear 20 fps, lanczos 10 fps
# Hence Pipeline by default: 2.5 ms of Python per frame against 42 ms.
DEFAULT_MAGNIFY = "pipeline"
# Nearest, chosen by eye on the real monitor after comparing all three side by
# side. Smoothing lost: the renderer emits strict 1-bit, so interpolation can
# only soften edges that were deliberately crisp, and the app's small text came
# out mushy. For line art on a 1-bit panel, magnifying the blocks is the honest
# rendering — "rough" is the source's texture, not an artefact to hide. It also
# happens to be the cheapest, with the widest margin on a loaded device.
DEFAULT_METHOD = "nearest"
PILLOW_RESAMPLE = {"nearest": Image.NEAREST, "bilinear": Image.BILINEAR,
                   "sinc": Image.LANCZOS, "lanczos": Image.LANCZOS,
                   "catrom": Image.BICUBIC, "hermite": Image.BICUBIC,
                   "spline": Image.BICUBIC, "mitchell": Image.BICUBIC}


class SinkError(RuntimeError):
    """A refusal or a hard failure, reported rather than worked around."""


# ── frame transport ─────────────────────────────────────────────────────────

def encode_frame(payload: bytes, seq: int = 0) -> bytes:
    """Wrap one panel frame for the datagram socket.

    A datagram socket keeps frame boundaries for us and gives the publisher a
    clean "would block" signal when the sink is behind — which is exactly the
    drop-a-frame behaviour we want.
    """
    if len(payload) != FRAME_BYTES:
        raise ValueError(f"panel frame must be {FRAME_BYTES} bytes, got {len(payload)}")
    return FRAME_MAGIC + struct.pack("<II", seq & 0xFFFFFFFF, len(payload)) + payload


def decode_frame(packet: bytes) -> tuple[int, bytes] | None:
    """Return (seq, payload), or None if this is not a valid frame."""
    if len(packet) != 12 + FRAME_BYTES or packet[:4] != FRAME_MAGIC:
        return None
    seq, size = struct.unpack_from("<II", packet, 4)
    if size != FRAME_BYTES:
        return None
    return seq, packet[12:]


class MonitorLink:
    """Publisher half, used by the panel app.

    Deliberately total: every failure is counted and swallowed. Mirroring to a
    monitor is a nice-to-have, and the panel is the product.
    """

    def __init__(self, path: str | None = None, enabled: bool = True):
        self.path = path or os.environ.get("FLIGHTRADAR_MONITOR") or None
        self.enabled = bool(enabled and self.path)
        self.seq = 0
        self.sent = 0
        self.dropped = 0
        self.errors = 0
        self._sock: socket.socket | None = None
        if self.enabled:
            try:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
                s.setblocking(False)
                self._sock = s
            except OSError:
                self.enabled = False

    def publish(self, payload: bytes) -> bool:
        """Send one frame if the sink can take it right now. Never blocks."""
        if not self.enabled or self._sock is None:
            return False
        if len(payload) != FRAME_BYTES:
            return False
        try:
            self._sock.sendto(encode_frame(payload, self.seq), self.path)
        except BlockingIOError:
            self.dropped += 1                      # sink is behind: skip this one
            return False
        except OSError:
            self.errors += 1                       # no sink listening yet
            return False
        self.seq += 1
        self.sent += 1
        return True

    def stats(self) -> dict:
        return {"sent": self.sent, "dropped": self.dropped, "errors": self.errors}

    def close(self):
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None


# ── connector and mode discovery ────────────────────────────────────────────

def require_external_connector(connector: str) -> Path:
    """The connector directory, refusing anything that is not the external port."""
    match = re.fullmatch(r"(card[0-9]+)-DP-1", connector)
    if not match:
        raise SinkError(f"refusing to drive {connector!r}: expected a Rockchip DP-1 connector")
    path = DRM_ROOT / connector
    driver = DRM_ROOT / match[1] / "device" / "driver"
    try:
        verified = (path.is_dir() and driver.is_symlink()
                    and driver.resolve(strict=True).name == SYSFS_DRIVER)
    except (OSError, RuntimeError):
        verified = False
    if not verified:
        raise SinkError(f"cannot verify {connector!r} as a {SYSFS_DRIVER} connector")
    return path


def discover_external_connector() -> str:
    """Select by hardware identity, independent of DRM card numbering or EDID."""
    matches = []
    for path in DRM_ROOT.glob("card*-DP-1"):
        try:
            require_external_connector(path.name)
        except SinkError:
            continue
        matches.append(path.name)
    if len(matches) != 1:
        raise SinkError(f"expected exactly one {SYSFS_DRIVER} DP-1 connector; found {matches}")
    return matches[0]


def read_status(connector: str) -> str:
    """Connector state, or "unknown" if the node cannot be read.

    A refusal (a connector we may not drive) is not swallowed: it is raised, so
    a misconfigured sink reports loudly instead of retrying forever.
    """
    try:
        return (require_external_connector(connector) / "status").read_text().strip()
    except OSError:
        return "unknown"


def read_modes(connector: str) -> list[tuple[int, int]]:
    """Advertised modes, best first. Empty until a pipeline re-probes the link."""
    try:
        raw = (require_external_connector(connector) / "modes").read_text()
    except OSError:
        return []
    modes = []
    for line in raw.split():
        w, _, h = line.partition("x")
        try:
            modes.append((int(w), int(h)))
        except ValueError:
            continue
    return modes


def pick_mode(modes: list[tuple[int, int]], requested: str | None,
              limit: tuple[int, int] | None = None) -> tuple[int, int]:
    """Native mode by default; `requested` as "WxH"; `limit` as a safety cap."""
    if requested:
        w, _, h = requested.lower().partition("x")
        try:
            mode = (int(w), int(h))
        except ValueError:
            raise SinkError(f"--mode must look like 1920x1080, got {requested!r}") from None
        if modes and mode not in modes:
            print(f"warning: {mode[0]}x{mode[1]} is not in the connector's mode "
                  f"list; asking for it anyway", file=sys.stderr, flush=True)
        return mode
    if not modes:
        raise SinkError("no modes advertised yet (hotplug has not been probed)")
    if limit:
        for mode in modes:
            if mode[0] <= limit[0] and mode[1] <= limit[1]:
                return mode
    return modes[0]


# ── frame transform ─────────────────────────────────────────────────────────

def fit_geometry(src: tuple[int, int], dst: tuple[int, int],
                 integer: bool = True, scale: float | None = None
                 ) -> tuple[int, int, int, int]:
    """(w, h, x, y) for the magnified panel, centred in the display.

    The panel is a bitmap, so nearest-neighbour at a whole-number factor gives
    every panel pixel the same size. A fractional factor is available, but it
    makes some pixels a row taller than others — visible on a big screen.
    """
    sw, sh = src
    dw, dh = dst
    factor = scale if scale is not None else min(dw / sw, dh / sh)
    if integer and scale is None:
        factor = max(1, int(factor))
    factor = max(0.01, factor)
    w, h = max(1, int(round(sw * factor))), max(1, int(round(sh * factor)))
    return w, h, (dw - w) // 2, (dh - h) // 2


class Composer:
    """Panel frame → display-sized RGB frame in Python, reusing its canvas.

    This is the `--magnify pillow` path. It is kept because it is the one that
    was verified on the hardware first, but the pipeline path is the default:
    magnifying in Python costs ~42 ms a frame against ~2.5 ms for handing over
    a panel-sized frame and letting GStreamer scale it (see `pipeline_args`).

    Two things matter for keeping up with the panel's ~20 fps, both measured on
    the device: tinting is done on the *panel-sized* image and then magnified
    (pointwise tint and nearest magnification commute, and colourising 86k
    pixels instead of 3.5M is ~20 ms cheaper), and the letterbox canvas is
    allocated once and pasted into, not rebuilt every frame.
    """

    def __init__(self, dst: tuple[int, int], *, fg=DEFAULT_FG, bg=DEFAULT_BG,
                 crop_bottom: int = DAEMON_STRIP, integer: bool = True,
                 scale: float | None = None, resample=Image.NEAREST):
        self.dst = dst
        self.fg = fg
        self.bg = bg
        self.crop_bottom = crop_bottom
        self.integer = integer
        self.scale = scale
        self.resample = resample
        self.geometry = fit_geometry(
            (PANEL_W, PANEL_H - crop_bottom), dst, integer=integer, scale=scale)
        w, h, x, y = self.geometry
        # Letterboxing is the only reason to allocate at display size, and it
        # is allocated once: a fresh 14.8 MB canvas per frame costs ~10 ms.
        self.canvas = None if (w, h) == dst else Image.new("RGB", dst, bg)

    def __call__(self, payload: bytes) -> bytes:
        if len(payload) != FRAME_BYTES:
            raise ValueError(
                f"panel frame must be {FRAME_BYTES} bytes, got {len(payload)}")
        im = Image.frombytes("1", (PANEL_W, PANEL_H), payload).convert("L")
        if self.crop_bottom:
            im = im.crop((0, 0, PANEL_W, PANEL_H - self.crop_bottom))
        colour = ImageOps.colorize(im, black=self.bg, white=self.fg)
        if self.canvas is None:
            return colour.resize(self.dst, self.resample).tobytes()
        w, h, x, y = self.geometry
        self.canvas.paste(colour.resize((w, h), self.resample), (x, y))
        return self.canvas.tobytes()


def panel_rgb(payload: bytes, *, fg=DEFAULT_FG, bg=DEFAULT_BG,
              crop_bottom: int = DAEMON_STRIP) -> bytes:
    """Panel frame → panel-sized RGB: all the work Python has to do.

    The renderer emits strict 1-bit (a real frame contains exactly 0 and 255),
    so there is no anti-aliasing to preserve here — only a colour. Enlarging is
    the pipeline's job, which is what makes a smooth interpolation affordable.
    """
    if len(payload) != FRAME_BYTES:
        raise ValueError(
            f"panel frame must be {FRAME_BYTES} bytes, got {len(payload)}")
    im = Image.frombytes("1", (PANEL_W, PANEL_H), payload).convert("L")
    if crop_bottom:
        im = im.crop((0, 0, PANEL_W, PANEL_H - crop_bottom))
    return ImageOps.colorize(im, black=bg, white=fg).tobytes()


def render_rgb(payload: bytes, dst: tuple[int, int], *, fg=DEFAULT_FG,
               bg=DEFAULT_BG, crop_bottom: int = DAEMON_STRIP,
               integer: bool = True, scale: float | None = None,
               resample=Image.NEAREST) -> bytes:
    """One panel frame → one display-sized RGB frame (single-shot form)."""
    return Composer(dst, fg=fg, bg=bg, crop_bottom=crop_bottom,
                    integer=integer, scale=scale, resample=resample)(payload)


def test_card() -> bytes:
    """A 1-bit test card, pushed through the same path as a real frame."""
    im = Image.new("1", (PANEL_W, PANEL_H), 0)
    d = ImageDraw.Draw(im)
    bar = PANEL_W // 8
    for i in range(8):
        if i % 2 == 0:
            d.rectangle((i * bar, 0, (i + 1) * bar - 1, 40), fill=1)
    for i in range(0, PANEL_W, 20):
        d.line((i, 45, i, APP_H - 1), fill=1 if (i // 20) % 2 == 0 else 0, width=1)
    d.rectangle((8, 55, 90, 75), outline=1)
    d.rectangle((100, 55, 182, 75), fill=1)
    d.ellipse((10, 85, 70, 145), outline=1, width=2)
    d.ellipse((80, 85, 140, 145), fill=1)
    for i, y in enumerate(range(APP_H - 40, APP_H, 6)):
        d.rectangle((PANEL_W - 40 + i % 3, y, PANEL_W - 8, y + 3), fill=1)
    d.rectangle((0, 0, PANEL_W - 1, PANEL_H - 1), outline=1)
    return im.tobytes()


# ── the GStreamer pipeline ──────────────────────────────────────────────────

def rate_string(fps: float) -> str:
    """GStreamer wants a fraction, never '30.0/1'."""
    if abs(fps - round(fps)) < 1e-6:
        return f"{int(round(fps))}/1"
    return f"{int(round(fps * 1000))}/1000"


def alternate_mode(target: tuple[int, int]) -> tuple[int, int]:
    """Some mode other than `target`, cheap to set, used to force a mode change.

    kmssink only re-configures the display when the mode it wants differs from
    what the CRTC already holds. A previous run leaves its mode behind, so a
    restart on the same mode skips the mode set entirely — and a skipped mode
    set means no plane is ever attached and nothing appears on screen, with no
    error anywhere to explain it. Stepping through a different mode first makes
    the following start a real mode set.
    """
    return (1280, 720) if target == WAKE_MODE else WAKE_MODE


def pipeline_args(display: tuple[int, int], fps: float, *, source=None,
                  method: str = DEFAULT_METHOD,
                  fit: tuple[int, int, int, int] | None = None) -> list[str]:
    """gst-launch reading raw RGB frames on stdin and presenting them on the external port.

    Two shapes. With `source=None` the pipeline expects frames already at
    `display` size (Python magnified them). With `source` set it expects
    panel-sized frames and magnifies them itself: `videoscale` interpolates to
    the fitted size and `videobox` pads the rest with black, which keeps the
    panel's aspect ratio without a separate composite step. Measured on the
    device at 3440x1440, the pipeline path costs 2.5 ms of Python per frame
    against 42 ms for magnifying in Python, and still manages 25-40 fps.

    `driver-name` is how kmssink is pinned to the external port: the element has
    no card index property, and an unpinned sink can pick the status panel.

    Do NOT make this pipeline `is-live`. Measured on the device: with
    `fdsrc is-live=true` and the default clock sync, frames arrive at the
    panel's pace (often 1/s, sometimes a 20 fps burst) rather than the
    configured 30 fps, so basesink treats nearly every buffer as late and drops
    it. The screen then freezes on the preroll frame, the pipeline logs nothing
    at all, and the only symptom is a still picture. `sync=false` with
    `max-lateness=-1` presents each frame when it arrives, which is what a
    mirror wants; pacing comes from how fast frames are written.
    """
    dw, dh = display
    args = ["gst-launch-1.0", "-q", "fdsrc", "fd=0", "!"]
    if source is None:
        args += ["rawvideoparse", "format=rgb", f"width={dw}", f"height={dh}",
                 f"framerate={rate_string(fps)}", "!", "videoconvert"]
    else:
        sw, sh = source
        fw, fh, px, py = fit
        # A caps filter has to be ONE argument; splitting width/height into
        # separate argv entries makes gst-launch treat them as elements.
        args += ["rawvideoparse", "format=rgb", f"width={sw}", f"height={sh}",
                 f"framerate={rate_string(fps)}",
                 "!", "videoscale", f"method={SCALE_METHODS[method]}",
                 "!", f"video/x-raw,width={fw},height={fh}", "!"]
        if px or py:
            args += ["videobox", f"left=-{px}", f"right=-{px}",
                     f"top=-{py}", f"bottom=-{py}", "fill=black", "!"]
        args += ["videoconvert"]
    args += ["!", "kmssink", f"driver-name={SINK_DRIVER}", "force-modesetting=true",
             "sync=false", "max-lateness=-1"]
    return args


class KmsPipeline:
    """A `gst-launch` subprocess we write whole frames into."""

    def __init__(self, width: int, height: int, fps: float, verbose: bool = False,
                 *, frame_size: tuple[int, int] | None = None, **pipe):
        self.width, self.height, self.fps = width, height, fps
        self.frame_size = frame_size or (width, height)
        self.frame_bytes = self.frame_size[0] * self.frame_size[1] * 3
        self.args = pipeline_args((width, height), fps, source=frame_size, **pipe)
        self.verbose = verbose
        self.proc: subprocess.Popen | None = None
        self.written = 0
        self._err: deque[str] = deque(maxlen=40)
        self._err_thread = None

    # -- lifecycle ---------------------------------------------------------

    def start(self, probe_timeout: float = 0.6):
        args = self.args
        if self.verbose:
            print("pipeline:", " ".join(args), file=sys.stderr, flush=True)
        self.proc = subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE, bufsize=0)
        self._err_thread = threading.Thread(target=self._drain_err, daemon=True)
        self._err_thread.start()
        # kmssink fails fast when the connector has no usable mode: give it a
        # moment so the caller can report the real reason rather than a broken pipe.
        deadline = time.monotonic() + probe_timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise SinkError(self.error_tail() or "pipeline exited immediately")
            time.sleep(0.02)
        return self

    def _drain_err(self):
        proc = self.proc
        if proc is None or proc.stderr is None:
            return
        for raw in proc.stderr:
            line = raw.decode("utf-8", "replace").rstrip()
            if line:
                self._err.append(line)

    def error_tail(self) -> str:
        return " | ".join(list(self._err)[-4:])

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def write_rgb(self, buf: bytes):
        """Block until the pipeline takes the frame (this is the throttle)."""
        if self.proc is None or self.proc.stdin is None:
            raise SinkError("pipeline is not running")
        if len(buf) != self.frame_bytes:
            raise ValueError(f"expected {self.frame_bytes} bytes, got {len(buf)}")
        try:
            self.proc.stdin.write(buf)
        except (BrokenPipeError, ValueError) as exc:
            raise SinkError(f"pipeline closed ({self.error_tail() or exc})") from exc
        self.written += 1

    def close(self):
        proc, self.proc = self.proc, None
        if proc is None:
            return
        try:
            if proc.stdin:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2.0)


# ── the sink service ────────────────────────────────────────────────────────

def make_socket(path: str) -> socket.socket:
    """Bind the datagram socket the panel app publishes to."""
    p = Path(path)
    if p.exists() or p.is_symlink():
        p.unlink()
    p.parent.mkdir(parents=True, exist_ok=True)
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
    sock.bind(path)
    try:
        os.chmod(path, 0o777)     # the panel app may run as another user
    except OSError:
        pass
    sock.settimeout(0.5)
    return sock


class Sink:
    """Owns the frame source and the display, and survives the link dropping."""

    def __init__(self, args):
        self.args = args
        self.connector = (discover_external_connector() if args.connector is None
                          else require_external_connector(args.connector).name)
        self.fg = TINTS[args.tint] if isinstance(args.tint, str) else args.tint
        self.mode: tuple[int, int] | None = None
        self.pipe: KmsPipeline | None = None
        self.sock: socket.socket | None = None
        self.last_payload: bytes | None = None
        self.last_rgb: bytes | None = None
        self.received = self.rendered = self.bad = 0
        self.retries = 0
        self.last_write = 0.0
        self.last_frame_at = 0.0
        self.blanked = False
        self.last_stats = time.monotonic()
        self._last_link_check = 0.0
        self._compose = None
        self._frame_size = None
        self._pipe_opts: dict = {}
        self.running = True

    # -- frame handling ----------------------------------------------------

    def _configure_output(self):
        """Decide who magnifies, and how, for the current display mode."""
        crop = 0 if self.args.keep_daemon_strip else DAEMON_STRIP
        if self.args.magnify == "pipeline":
            self._frame_size = (APP_W, APP_H)
            # No explicit `source`: KmsPipeline derives it from frame_size.
            self._pipe_opts = {
                "method": self.args.method,
                "fit": fit_geometry((APP_W, APP_H), self.mode,
                                    integer=not self.args.fractional,
                                    scale=self.args.scale),
            }
            self._compose = lambda payload: panel_rgb(
                payload, fg=self.fg, bg=self.args.background, crop_bottom=crop)
        else:
            self._frame_size = self.mode
            self._pipe_opts = {}
            self._compose = Composer(
                self.mode, fg=self.fg, bg=self.args.background, crop_bottom=crop,
                integer=not self.args.fractional, scale=self.args.scale,
                resample=PILLOW_RESAMPLE[self.args.method])

    def _to_rgb(self, payload: bytes) -> bytes:
        self.rendered += 1
        return self._compose(payload)

    def show(self, payload: bytes):
        """Render and present one frame, keeping it for the heartbeat."""
        self.last_payload = payload
        self.last_rgb = self._to_rgb(payload)
        assert self.pipe is not None
        self.pipe.write_rgb(self.last_rgb)
        self.last_write = time.monotonic()
        self.last_frame_at = self.last_write
        self.blanked = False

    def blank(self):
        """Present an empty panel and hold it.

        Silence must not leave the previous frame on screen. A frozen radar
        picture looks live while showing stale aircraft positions, which is
        worse than showing nothing. This runs when the app closes its window
        (it publishes a blank itself) and, as a safety net, when frames simply
        stop arriving — a crashed or stopped app looks the same from here.
        """
        self.blanked = True
        self.last_payload = bytes(FRAME_BYTES)
        self.last_rgb = self._to_rgb(self.last_payload)
        if self.pipe is not None:
            self.pipe.write_rgb(self.last_rgb)
        self.last_write = time.monotonic()
        print(f"[monitor] no frames for {self.args.blank_after:.0f}s; "
              f"blanking the display", file=sys.stderr, flush=True)

    def _check_stall(self):
        """Blank the display if the source has gone quiet."""
        if (not self.args.blank_after or self.pipe is None or self.blanked
                or self.last_rgb is None or not self.last_frame_at):
            return
        if time.monotonic() - self.last_frame_at < self.args.blank_after:
            return
        try:
            self.blank()
        except SinkError as exc:
            print(f"[monitor] display lost while blanking: {exc}",
                  file=sys.stderr, flush=True)
            self._tear_down()

    def heartbeat(self):
        """Re-present the last frame so a static screen keeps the link alive."""
        if self.last_rgb is None or self.pipe is None:
            return
        idle = time.monotonic() - self.last_write
        if idle >= self.args.heartbeat:
            self.pipe.write_rgb(self.last_rgb)
            self.last_write = time.monotonic()

    def report(self):
        now = time.monotonic()
        if now - self.last_stats < self.args.stats_interval:
            return
        self.last_stats = now
        shown = self.pipe.written if self.pipe else 0
        print(f"[monitor] {self.mode[0]}x{self.mode[1]} shown={shown} "
              f"received={self.received} bad={self.bad} retries={self.retries}",
              file=sys.stderr, flush=True)
    # -- sources -----------------------------------------------------------

    def run_socket(self):
        """Live mirror: block on the datagram socket, retry the display on failure."""
        self.sock = make_socket(self.args.socket)
        print(f"[monitor] listening on {self.args.socket}", file=sys.stderr, flush=True)
        while self.running:
            if self.pipe is None:
                if not self._bring_up():
                    continue
            try:
                packet = self.sock.recv(64 * 1024)
            except socket.timeout:
                self.heartbeat()
                self.report()
                self._check_link()
                self._check_stall()
                continue
            except OSError as exc:
                print(f"[monitor] socket error: {exc}", file=sys.stderr, flush=True)
                time.sleep(1.0)
                continue
            frame = decode_frame(packet)
            if frame is None:
                self.bad += 1
                continue
            self.received += 1
            self._check_link()
            if self.pipe is None:
                continue
            try:
                self.show(frame[1])
            except SinkError as exc:
                print(f"[monitor] display lost: {exc}", file=sys.stderr, flush=True)
                self._tear_down()
            self.report()

    def run_loop(self, payloads):
        """Test card or still image: write until the display goes away.

        Paced explicitly, because the pipeline no longer syncs to a clock —
        without this it would present as fast as the CPU allows.
        """
        deadline = None if self.args.hold is None else time.monotonic() + self.args.hold
        interval = 1.0 / max(1.0, self.args.fps)
        while self.running:
            if self.pipe is None:
                if not self._bring_up():
                    continue
            next_at = time.monotonic()
            try:
                for payload in payloads:
                    if not self.running:
                        return
                    if deadline is not None and time.monotonic() >= deadline:
                        return
                    self._check_link()
                    if self.pipe is None:
                        break
                    self.show(payload)
                    next_at += interval
                    slack = next_at - time.monotonic()
                    if slack > 0:
                        time.sleep(slack)
                    else:
                        next_at = time.monotonic()
            except SinkError as exc:
                print(f"[monitor] display lost: {exc}", file=sys.stderr, flush=True)
                self._tear_down()

    # -- display lifecycle -------------------------------------------------

    def _link_present(self) -> bool:
        """Is a monitor actually attached and read, right now?"""
        try:
            if read_status(self.connector) != "connected":
                return False
            return bool(read_modes(self.connector))
        except SinkError:
            return False

    def _check_link(self):
        """Notice a monitor that was unplugged while we were running.

        kmssink does not fail when its connector goes away: it keeps accepting
        buffers, nothing errors, the frame counter keeps climbing, and no
        picture is ever shown again. Measured on the device: 5,217 frames
        'drawn' into a monitor that had been physically unplugged, with zero
        errors and no teardown. The connector state is the only honest signal,
        so it is polled, and a missing link tears the pipeline down so the
        normal bring-up path (which re-probes and re-trains) can rebuild it.
        """
        if self.pipe is None:
            return
        now = time.monotonic()
        if now - self._last_link_check < self.args.link_check:
            return
        self._last_link_check = now
        if not self._link_present():
            print(f"[monitor] {self.connector} is no longer ready; dropping the "
                  f"display and waiting for it to come back",
                  file=sys.stderr, flush=True)
            self._tear_down()
            # Start the wait from the shortest delay, so a replug is picked up
            # in a couple of seconds instead of after a long backoff built up
            # while the monitor was unplugged.
            self.retries = 0

    def _modes(self) -> list[tuple[int, int]]:
        """Advertised modes, waking an unread link first.

        Hotplug leaves the connector `connected` with an empty mode list and a
        zero-byte EDID; only a pipeline touching the port re-reads it. Without
        this step the retry loop would wait forever for modes that nothing was
        ever going to ask for.
        """
        modes = read_modes(self.connector)
        if modes or read_status(self.connector) != "connected":
            return modes
        print("[monitor] link is connected but unread; probing it",
              file=sys.stderr, flush=True)
        wake = KmsPipeline(WAKE_MODE[0], WAKE_MODE[1], 10.0,
                           verbose=self.args.verbose)
        try:
            wake.start(probe_timeout=1.5)
        except SinkError as exc:
            print(f"[monitor] probe pipeline could not start: {exc}",
                  file=sys.stderr, flush=True)
        finally:
            wake.close()
        return read_modes(self.connector)

    def _force_mode_change(self):
        """Put the CRTC on a different mode so the real start must set ours.

        Without this, restarting on the mode a previous run left behind is a
        no-op at the DRM layer: the connector still reads `enabled`, the
        pipeline reports PLAYING, the log is clean, and the screen stays black.
        """
        other = alternate_mode(self.mode)
        if self.args.verbose:
            print(f"[monitor] stepping through {other[0]}x{other[1]} to force a "
                  f"mode change to {self.mode[0]}x{self.mode[1]}",
                  file=sys.stderr, flush=True)
        pipe = KmsPipeline(other[0], other[1], 10.0, verbose=self.args.verbose)
        try:
            pipe.start(probe_timeout=1.5)
            pipe.write_rgb(bytes(other[0] * other[1] * 3))   # one frame to preroll
        except SinkError as exc:
            print(f"[monitor] mode-change step failed: {exc}",
                  file=sys.stderr, flush=True)
        finally:
            pipe.close()

    def _bring_up(self) -> bool:
        """Pick a mode and start the pipeline, retrying with backoff.

        Starting a pipeline is also what re-probes the connector, so this is
        the recovery path for a monitor that went to sleep and dropped off.
        """
        if self.retries and self.retries % 10 == 1:
            status = read_status(self.connector)
            print(f"[monitor] waiting for a monitor on {self.connector} "
                  f"(status={status}); retry {self.retries}",
                  file=sys.stderr, flush=True)
        try:
            self.mode = pick_mode(self._modes(), self.args.mode, self.args.max_mode)
        except SinkError as exc:
            print(f"[monitor] no display yet: {exc}", file=sys.stderr, flush=True)
            self.retries += 1
            time.sleep(min(2 * max(1, self.retries), self.args.max_backoff))
            return False
        self._force_mode_change()
        self._configure_output()
        try:
            self.pipe = KmsPipeline(self.mode[0], self.mode[1],
                                    self.args.fps, verbose=self.args.verbose,
                                    frame_size=self._frame_size,
                                    **self._pipe_opts).start()
        except SinkError as exc:
            print(f"[monitor] cannot start display: {exc}", file=sys.stderr, flush=True)
            self.pipe = None
            self.retries += 1
            time.sleep(min(2 * max(1, self.retries), self.args.max_backoff))
            return False
        self.retries = 0
        print(f"[monitor] display up: {self.mode[0]}x{self.mode[1]} @{self.args.fps:g}Hz "
              f"(connector {read_status(self.connector)})", file=sys.stderr, flush=True)
        return True

    def _tear_down(self):
        if self.pipe is not None:
            self.pipe.close()
            self.pipe = None
        time.sleep(0.5)

    def close(self):
        self.running = False
        self._tear_down()
        if self.sock is not None:
            try:
                self.sock.close()
                if self.args.source == "socket" and Path(self.args.socket).exists():
                    Path(self.args.socket).unlink()
            except OSError:
                pass
            self.sock = None


# ── CLI ─────────────────────────────────────────────────────────────────────

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Flight App output on the external monitor (TYPEC#1)")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--socket", metavar="PATH", default=DEFAULT_SOCKET,
                     help=f"mirror frames from the panel app (default {DEFAULT_SOCKET})")
    src.add_argument("--image", metavar="PNG",
                     help="show one rendered screen (400x240 PNG) and hold it")
    src.add_argument("--test-pattern", action="store_true",
                     help="push a 1-bit test card through the same path")
    p.add_argument("--connector", help="verified Rockchip DP-1 connector (default: auto-detect)")
    p.add_argument("--mode", metavar="WxH", default=None,
                   help="display mode; default is the monitor's native mode")
    p.add_argument("--max-mode", metavar="WxH", default=None,
                   help="cap the mode, e.g. 1920x1080 for the known-safe case")
    p.add_argument("--fps", type=float, default=DEFAULT_FPS)
    p.add_argument("--scale", type=float, default=None,
                   help="magnification factor (default: largest that fits)")
    p.add_argument("--magnify", choices=("pipeline", "pillow"),
                   default=DEFAULT_MAGNIFY,
                   help="who enlarges the panel frame: GStreamer (default, ~2.5ms "
                        "of Python per frame) or Pillow (~42ms)")
    p.add_argument("--method", choices=sorted(SCALE_METHODS),
                   default=DEFAULT_METHOD,
                   help="magnification interpolation (default nearest: on a 1-bit "
                        "source, smoothing only blurs the letterforms)")
    p.add_argument("--fractional", action="store_true",
                   help="allow a fractional scale (uneven pixel sizes)")
    p.add_argument("--tint", choices=sorted(TINTS), default="white")
    p.add_argument("--keep-daemon-strip", action="store_true",
                   help="include the panel's bottom 25 px (daemon-owned, blank)")
    p.add_argument("--heartbeat", type=float, default=2.0,
                   help="re-present the last frame after this many idle seconds")
    p.add_argument("--blank-after", type=float, default=8.0,
                   help="blank the display after this many seconds with no frames "
                        "(a frozen frame looks live but shows stale positions; "
                        "0 keeps the last frame instead)")
    p.add_argument("--link-check", type=float, default=2.0,
                   help="how often to poll the connector for an unplug (seconds)")
    p.add_argument("--max-backoff", type=float, default=5.0)
    p.add_argument("--stats-interval", type=float, default=30.0)
    p.add_argument("--hold", type=float, default=None,
                   help="with --image/--test-pattern: exit after this many seconds")
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args(argv)
    args.background = DEFAULT_BG
    if args.max_mode:
        w, _, h = args.max_mode.lower().partition("x")
        args.max_mode = (int(w), int(h))
    # Resolve the source once, so nothing downstream has to guess which of the
    # three mutually exclusive switches was used.
    if args.image:
        args.source = "image"
        args.socket = None
    elif args.test_pattern:
        args.source = "pattern"
        args.socket = None
    else:
        args.source = "socket"
        args.socket = args.socket or DEFAULT_SOCKET
    return args


def _on_term(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    args = parse_args(argv)
    # systemd stops us with SIGTERM; treat it like Ctrl-C so the socket is
    # unlinked and the pipeline is torn down rather than abandoned.
    signal.signal(signal.SIGTERM, _on_term)
    sink = Sink(args)
    try:
        if args.image:
            image = Image.open(args.image)
            if image.size != (PANEL_W, PANEL_H):
                image = image.convert("L").resize(
                    (PANEL_W, PANEL_H), Image.LANCZOS)
            sink.run_loop([image.convert("1").tobytes()])
        elif args.test_pattern:
            sink.run_loop([test_card()])
        else:
            sink.run_socket()
    except KeyboardInterrupt:
        pass
    finally:
        sink.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
