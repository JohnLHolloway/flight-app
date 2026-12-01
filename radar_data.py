"""
Data layer for the Lapis Flight Radar panel app.

Live contacts come from adsb.lol (ODbL). Details are enriched from adsbdb:
callsign -> route (origin/destination/airline) and ICAO hex -> airframe
(registration, model, operator) plus a photo.

Everything expensive is cached on disk, so the UI can open a flight's detail
instantly and a restart is fast and offline-tolerant. Network calls never block
the frame loop: the app runs them in a thread executor.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field, asdict
from pathlib import Path

from PIL import Image, ImageOps

ADSB_LOL = "https://api.adsb.lol"
ADSBDB = "https://api.adsbdb.com"
USER_AGENT = "lapis-flightradar-panel/2.0 (self-hosted open-data display)"

STATE_DIR = Path(os.environ.get("FLIGHTRADAR_STATE",
                                str(Path.home() / ".local/state/lapis-flightradar")))
PHOTO_DIR = STATE_DIR / "photos"
STATE_FILE = STATE_DIR / "state.json"
ROUTE_FILE = STATE_DIR / "routes.json"
FRAME_FILE = STATE_DIR / "airframes.json"
LAST_SCAN_FILE = STATE_DIR / "last_scan.json"

# adsb.lol is volunteer-funded: never poll faster than this, and back off hard
# when it asks us to.
MIN_FETCH_INTERVAL = 10.0
RATE_LIMIT_COOLDOWN = 60.0
ERROR_BACKOFF = 10.0
ROUTE_TTL = 6 * 3600.0          # callsigns are reused; routes are not forever
NEGATIVE_ROUTE_TTL = 30 * 60.0

EMERGENCY_SQUAWKS = {
    "7500": "UNLAWFUL INTERFERENCE",
    "7600": "RADIO FAILURE",
    "7700": "GENERAL EMERGENCY",
}


# ── geometry ────────────────────────────────────────────────────────────────

def haversine_nm(lat1, lon1, lat2, lon2) -> float:
    R = 3440.065
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = p2 - p1
    dl = math.radians(lon2 - lon1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * R * math.asin(min(1.0, math.sqrt(h)))


def bearing_deg(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    y = math.sin(dl) * math.cos(p2)
    x = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def extrapolate_position(lat, lon, speed_knots, track_deg, seconds):
    """Dead-reckon a short distance along a great-circle heading."""
    if speed_knots is None or track_deg is None or seconds <= 0:
        return lat, lon
    distance_nm = max(0.0, float(speed_knots)) * float(seconds) / 3600.0
    if distance_nm <= 0:
        return lat, lon
    angular = distance_nm / 3440.065
    p1, l1, brg = map(math.radians, (lat, lon, track_deg))
    p2 = math.asin(math.sin(p1) * math.cos(angular)
                   + math.cos(p1) * math.sin(angular) * math.cos(brg))
    l2 = l1 + math.atan2(math.sin(brg) * math.sin(angular) * math.cos(p1),
                         math.cos(angular) - math.sin(p1) * math.sin(p2))
    return math.degrees(p2), ((math.degrees(l2) + 180.0) % 360.0) - 180.0


class _KalmanAxis:
    """Two-state (position, velocity) Kalman filter for one local axis."""

    def __init__(self, position, velocity):
        self.p, self.v = float(position), float(velocity)
        self.p00, self.p01 = 0.01, 0.0
        self.p10, self.p11 = 0.0, 0.0001

    def predict(self, dt, mutate=True):
        dt = max(0.0, float(dt))
        p = self.p + self.v * dt
        if not mutate:
            return p
        # White acceleration noise; units are nautical miles and seconds.
        q = 1e-8
        p00 = (self.p00 + dt * (self.p01 + self.p10)
               + dt * dt * self.p11 + q * dt ** 4 / 4)
        p01 = self.p01 + dt * self.p11 + q * dt ** 3 / 2
        p10 = self.p10 + dt * self.p11 + q * dt ** 3 / 2
        p11 = self.p11 + q * dt * dt
        self.p, self.p00, self.p01, self.p10, self.p11 = p, p00, p01, p10, p11
        return p

    def update(self, measurement):
        # About 55 m of horizontal measurement uncertainty.
        residual = float(measurement) - self.p
        innovation = self.p00 + 0.0009
        k0, k1 = self.p00 / innovation, self.p10 / innovation
        old00, old01 = self.p00, self.p01
        self.p += k0 * residual
        self.v += k1 * residual
        self.p00 = (1.0 - k0) * old00
        self.p01 = (1.0 - k0) * old01
        self.p10 = self.p01
        self.p11 = max(1e-12, self.p11 - k1 * old01)


class AircraftKalman:
    """Constant-velocity filter in a local east/north nautical-mile frame."""

    def __init__(self, home_lat, home_lon, contact, measurement_time):
        self.home_lat, self.home_lon = home_lat, home_lon
        x, y = self._xy(contact.lat, contact.lon)
        speed = max(0.0, contact.spd or 0.0) / 3600.0
        track = math.radians(contact.trk or 0.0)
        self.x = _KalmanAxis(x, speed * math.sin(track))
        self.y = _KalmanAxis(y, speed * math.cos(track))
        self.at = float(measurement_time)

    def _xy(self, lat, lon):
        return ((lon - self.home_lon) * 60.0 * math.cos(math.radians(self.home_lat)),
                (lat - self.home_lat) * 60.0)

    def _latlon(self, x, y):
        lat = self.home_lat + y / 60.0
        lon = self.home_lon + x / (60.0 * math.cos(math.radians(self.home_lat)))
        return lat, ((lon + 180.0) % 360.0) - 180.0

    def update(self, contact, measurement_time):
        measurement_time = float(measurement_time)
        dt = measurement_time - self.at
        if dt <= 0.05:  # repeated or out-of-order upstream position
            return
        self.x.predict(dt)
        self.y.predict(dt)
        mx, my = self._xy(contact.lat, contact.lon)
        if math.hypot(mx - self.x.p, my - self.y.p) > 8.0:
            # Callsign/hex reuse or a discontinuity: reset instead of drawing a
            # long filter recovery across the chart.
            self.__init__(self.home_lat, self.home_lon, contact, measurement_time)
            return
        self.x.update(mx)
        self.y.update(my)
        self.at = measurement_time

    def position(self, now, max_horizon=25.0):
        dt = min(max_horizon, max(0.0, float(now) - self.at))
        return self._latlon(self.x.predict(dt, mutate=False),
                            self.y.predict(dt, mutate=False))


def great_circle(a, b, steps: int = 64):
    """Interpolated points along the great circle between two lat/lon pairs.

    A flight path on a Mercator map is a curve, not a straight line, so a route
    has to be sampled rather than drawn as a single segment.
    """
    (lat1, lon1), (lat2, lon2) = a, b
    p1, p2 = math.radians(lat1), math.radians(lat2)
    l1, l2 = math.radians(lon1), math.radians(lon2)
    d = 2 * math.asin(math.sqrt(math.sin((p2 - p1) / 2) ** 2
                                + math.cos(p1) * math.cos(p2)
                                * math.sin((l2 - l1) / 2) ** 2))
    if d < 1e-9:
        return [(lat1, lon1), (lat2, lon2)]
    out = []
    for i in range(steps + 1):
        f = i / steps
        A = math.sin((1 - f) * d) / math.sin(d)
        B = math.sin(f * d) / math.sin(d)
        x = A * math.cos(p1) * math.cos(l1) + B * math.cos(p2) * math.cos(l2)
        y = A * math.cos(p1) * math.sin(l1) + B * math.cos(p2) * math.sin(l2)
        z = A * math.sin(p1) + B * math.sin(p2)
        out.append((math.degrees(math.atan2(z, math.hypot(x, y))),
                    math.degrees(math.atan2(y, x))))
    return out


def _f(v, default=None):
    try:
        out = float(v)
        return out if math.isfinite(out) else default
    except (TypeError, ValueError):
        return default


def _i(v, default=None):
    f = _f(v)
    return int(f) if f is not None else default


def _s(v):
    return (str(v).strip() or None) if v is not None else None


# ── models ──────────────────────────────────────────────────────────────────

@dataclass
class Contact:
    hex: str
    cs: str | None = None
    reg: str | None = None
    actype: str | None = None
    lat: float = 0.0
    lon: float = 0.0
    alt: int | None = None
    gnd: bool = False
    spd: float | None = None
    trk: float | None = None
    vs: int | None = None
    dst: float = 0.0            # nm from the scope centre
    dir: float = 0.0            # bearing from the scope centre
    squawk: str | None = None
    emerg: str | None = None
    src: str = "adsb"           # adsb | mlat | tisb | mode_s
    seen_pos: float | None = None
    track: list = field(default_factory=list)   # recent [lat, lon] fixes

    # -- display helpers ---------------------------------------------------

    @property
    def label(self) -> str:
        return self.cs or self.reg or self.hex.upper()

    @property
    def is_stale(self) -> bool:
        return self.seen_pos is not None and self.seen_pos > 60

    @property
    def alt_ft(self) -> str:
        if self.gnd:
            return "GND"
        return f"{self.alt:,}" if self.alt is not None else "---"

    def trend(self) -> str:
        """Climb / descend / level, for a compact arrow in the list."""
        if self.vs is None or self.gnd:
            return ""
        if self.vs > 250:
            return "▲"
        if self.vs < -250:
            return "▼"
        return "="


@dataclass
class Route:
    callsign: str
    origin_code: str | None = None
    origin_name: str | None = None
    origin_city: str | None = None
    origin_lat: float | None = None
    origin_lon: float | None = None
    dest_code: str | None = None
    dest_name: str | None = None
    dest_city: str | None = None
    dest_lat: float | None = None
    dest_lon: float | None = None
    airline: str | None = None
    country: str | None = None
    iata: str | None = None

    def _leg_geometry(self, lat, lon):
        """(total, along, cross) in nautical miles for the finite route leg."""
        if None in (self.origin_lat, self.origin_lon, self.dest_lat, self.dest_lon):
            return None
        R = 3440.065
        total = haversine_nm(self.origin_lat, self.origin_lon,
                             self.dest_lat, self.dest_lon)
        if total < 1:
            return None
        d13 = haversine_nm(self.origin_lat, self.origin_lon, lat, lon) / R
        a13 = math.radians(bearing_deg(self.origin_lat, self.origin_lon, lat, lon))
        a12 = math.radians(bearing_deg(self.origin_lat, self.origin_lon,
                                       self.dest_lat, self.dest_lon))
        cross_r = math.asin(max(-1.0, min(1.0,
                            math.sin(d13) * math.sin(a13 - a12))))
        along_r = math.atan2(math.sin(d13) * math.cos(a13 - a12), math.cos(d13))
        return total, along_r * R, abs(cross_r * R)

    def progress(self, lat, lon) -> float | None:
        """Along-track fraction of the finite great-circle leg, 0..1."""
        geom = self._leg_geometry(lat, lon)
        if geom is None:
            return None
        total, along, _cross = geom
        return max(0.0, min(1.0, along / total))

    def path_points(self, steps: int = 64):
        """Great-circle samples from origin to destination."""
        if None in (self.origin_lat, self.origin_lon, self.dest_lat, self.dest_lon):
            return []
        return great_circle((self.origin_lat, self.origin_lon),
                            (self.dest_lat, self.dest_lon), steps)

    def off_track_nm(self, lat, lon) -> float | None:
        """Distance from the finite route segment, not its infinite extension."""
        geom = self._leg_geometry(lat, lon)
        if geom is None:
            return None
        total, along, cross = geom
        if along < 0:
            return haversine_nm(self.origin_lat, self.origin_lon, lat, lon)
        if along > total:
            return haversine_nm(self.dest_lat, self.dest_lon, lat, lon)
        return cross


@dataclass
class Airframe:
    hex: str
    registration: str | None = None
    icao_type: str | None = None
    model: str | None = None
    manufacturer: str | None = None
    owner: str | None = None
    country: str | None = None
    photo: str | None = None        # path to the cached 1-bit image
    photo_src: str | None = None    # source URL, so the render can be rebuilt


# ── disk caches ─────────────────────────────────────────────────────────────

class JsonCache:
    """Tiny pretty-tolerant JSON dict cache with debounced writes."""

    def __init__(self, path: Path, limit: int = 4000):
        self.path = path
        self.limit = limit
        self.data: dict = {}
        self._dirty = False
        self._written = 0.0
        self._generation = 0
        self._lock = threading.RLock()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists():
                with open(path, "r", encoding="utf-8") as fh:
                    self.data = json.load(fh)
        except Exception:                                          # noqa: BLE001
            self.data = {}

    def get(self, key):
        with self._lock:
            value = self.data.get(key)
            if key in self.data:
                self.data.pop(key)
                self.data[key] = value
            return value

    def values_snapshot(self):
        with self._lock:
            return list(self.data.values())

    def set(self, key, value):
        with self._lock:
            self.data.pop(key, None)
            self.data[key] = value
            if len(self.data) > self.limit:
                for k in list(self.data)[: len(self.data) - self.limit]:
                    self.data.pop(k, None)
            self._dirty = True
            self._generation += 1

    def flush(self, force=False):
        # Keep the lock through the short write/rename sequence. It serialises
        # get/set/flush within the process, while the unique temp name also
        # prevents a simultaneous manual/service process corrupting the file.
        with self._lock:
            if not self._dirty:
                return
            if not force and time.monotonic() - self._written < 5.0:
                return
            tmp = self.path.with_name(
                self.path.name + f".{os.getpid()}.{threading.get_ident()}.tmp")
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with open(tmp, "w", encoding="utf-8") as fh:
                    json.dump(self.data, fh, separators=(",", ":"))
                os.replace(tmp, self.path)
                self._dirty = False
                self._written = time.monotonic()
            except Exception:                                      # noqa: BLE001
                pass
            finally:
                try:
                    tmp.unlink(missing_ok=True)
                except OSError:
                    pass


ROUTES = JsonCache(ROUTE_FILE)
AIRFRAMES = JsonCache(FRAME_FILE)


# ── HTTP ────────────────────────────────────────────────────────────────────

def _get_json(url: str, timeout: float = 12.0) -> dict:
    req = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT,
        "Accept": "application/json",
        "Accept-Encoding": "gzip",
    })
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = resp.read()
        if resp.headers.get("Content-Encoding") == "gzip":
            import gzip
            body = gzip.decompress(body)
    return json.loads(body.decode("utf-8", "replace"))


def _get_bytes(url: str, timeout: float = 12.0) -> bytes:
    req = urllib.request.Request(url, headers={
        "User-Agent": USER_AGENT, "Referer": "https://www.adsbdb.com/",
    })
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


# ── live contacts ───────────────────────────────────────────────────────────

def fetch_contacts(lat: float, lon: float, range_nm: float) -> list[Contact]:
    """One adsb.lol query, normalized to airborne contacts by distance."""
    url = (f"{ADSB_LOL}/v2/lat/{lat:.4f}/lon/{lon:.4f}"
           f"/dist/{max(5.0, min(250.0, range_nm)):.0f}")
    raw = _get_json(url)
    out: list[Contact] = []

    # A valid empty sweep clears the scope. An HTTP 200 error object should
    # instead trigger fetch backoff and leave the last good snapshot intact.
    records = raw.get("ac") if isinstance(raw, dict) else None
    if not isinstance(records, list):
        raise ValueError("invalid adsb.lol response: expected an 'ac' list")

    for rec in records:
        try:
            rlat, rlon = _f(rec.get("lat")), _f(rec.get("lon"))
            if (rlat is None or rlon is None or not -90 <= rlat <= 90
                    or not -180 <= rlon <= 180):
                continue
            hexid = str(rec.get("hex") or "").lower()
            if not hexid:
                continue

            raw_alt = rec.get("alt_baro")
            gnd = isinstance(raw_alt, str) and raw_alt.lower() == "ground"
            if gnd:
                continue

            squawk = _s(rec.get("squawk"))
            emerg = _s(rec.get("emergency"))
            if emerg and emerg.lower() in ("none", "no", "0", "false", "null"):
                emerg = None
            if not emerg and squawk in EMERGENCY_SQUAWKS:
                emerg = EMERGENCY_SQUAWKS[squawk]

            src = str(rec.get("type") or "other")
            if src.startswith("mlat"):
                src = "mlat"
            elif src.startswith("tisb"):
                src = "tisb"
            elif src.startswith("mode_s"):
                src = "mode_s"
            else:
                src = "adsb"

            seen_pos = _f(rec.get("seen_pos"))
            if seen_pos is not None and seen_pos > 120:
                continue

            direction = _f(rec.get("dir"))
            if direction is None:
                direction = bearing_deg(lat, lon, rlat, rlon)

            out.append(Contact(
                hex=hexid,
                cs=_s(rec.get("flight")),
                reg=_s(rec.get("r")),
                actype=_s(rec.get("t")),
                lat=rlat, lon=rlon,
                alt=None if gnd else _i(raw_alt) if raw_alt is not None else _i(rec.get("alt_geom")),
                gnd=gnd,
                spd=_f(rec.get("gs")),
                trk=_f(rec.get("track")),
                vs=_i(rec.get("baro_rate")) if rec.get("baro_rate") is not None else _i(rec.get("geom_rate")),
                dst=_f(rec.get("dst")) or haversine_nm(lat, lon, rlat, rlon),
                dir=direction,
                squawk=squawk,
                emerg=emerg,
                src=src,
                seen_pos=seen_pos,
            ))
        except Exception:                                          # noqa: BLE001
            continue

    out.sort(key=lambda c: c.dst)
    save_scan(out)
    return out


def save_scan(contacts: list[Contact]) -> None:
    """Keep the last good sweep so --offline previews are instant and repeatable."""
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = LAST_SCAN_FILE.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump({"at": time.time(),
                       "contacts": [asdict(c) for c in contacts]}, fh)
        os.replace(tmp, LAST_SCAN_FILE)
    except Exception:                                              # noqa: BLE001
        pass


def load_last_scan() -> tuple[list[Contact], float]:
    """Replay the last saved sweep: (contacts, age in seconds)."""
    try:
        with open(LAST_SCAN_FILE, "r", encoding="utf-8") as fh:
            blob = json.load(fh)
        contacts = [Contact(**{k: v for k, v in c.items()
                               if k in Contact.__dataclass_fields__})
                    for c in blob.get("contacts", [])]
        return contacts, max(0.0, time.time() - float(blob.get("at", 0)))
    except Exception:                                              # noqa: BLE001
        return [], 9999.0


# ── enrichment ──────────────────────────────────────────────────────────────

def _route_from_payload(payload: dict) -> Route | None:
    fr = ((payload or {}).get("response") or {}).get("flightroute")
    if not fr:
        return None
    o = fr.get("origin") or {}
    d = fr.get("destination") or {}
    al = fr.get("airline") or {}
    return Route(
        callsign=fr.get("callsign") or "",
        origin_code=o.get("iata_code") or o.get("icao_code"),
        origin_name=o.get("name"), origin_city=o.get("municipality"),
        origin_lat=_f(o.get("latitude")), origin_lon=_f(o.get("longitude")),
        dest_code=d.get("iata_code") or d.get("icao_code"),
        dest_name=d.get("name"), dest_city=d.get("municipality"),
        dest_lat=_f(d.get("latitude")), dest_lon=_f(d.get("longitude")),
        airline=al.get("name"), country=al.get("country"),
        iata=fr.get("callsign_iata"),
    )


def known_airports() -> list:
    """Every airport seen in a resolved route, as (code, lat, lon).

    The chart draws these as reference points. The set starts empty on a fresh
    install and fills in as routes resolve, which is exactly the right behaviour:
    you get the airports for the airspace you actually look at, with no bundled
    dataset to license or ship.
    """
    out = {}
    for rec in ROUTES.values_snapshot():
        if not isinstance(rec, dict):
            continue
        for side in ("origin", "dest"):
            code = rec.get(f"{side}_code")
            la, lo = rec.get(f"{side}_lat"), rec.get(f"{side}_lon")
            if code and la is not None and lo is not None:
                out[code] = (code, float(la), float(lo))
    return list(out.values())


def get_route(callsign: str | None, allow_network: bool = True) -> Route | None:
    """Route for a callsign, with bounded caching because callsigns get reused."""
    if not callsign:
        return None
    key = callsign.strip().upper()
    hit = ROUTES.get(key)
    now = time.time()
    if hit is not None:
        if hit.get("_negative_at") is not None:
            if not allow_network or now - float(hit["_negative_at"]) < NEGATIVE_ROUTE_TTL:
                return None
        else:
            cached_at = _f(hit.get("_cached_at"))
            if not allow_network or (cached_at is not None and now - cached_at < ROUTE_TTL):
                try:
                    fields = Route.__dataclass_fields__
                    return Route(**{k: v for k, v in hit.items() if k in fields})
                except TypeError:
                    pass
    if not allow_network:
        return None
    try:
        payload = _get_json(f"{ADSBDB}/v0/callsign/{urllib.parse.quote(key)}", timeout=10)
    except Exception:                                              # noqa: BLE001
        # Live operation honours the TTL. An expired callsign route is more
        # dangerous than no route at all; offline mode already returned above.
        return None
    route = _route_from_payload(payload)
    if route:
        rec = asdict(route)
        rec["_cached_at"] = now
        ROUTES.set(key, rec)
    else:
        ROUTES.set(key, {"_negative_at": now})
    return route


def _photo_path(hexid: str) -> Path:
    return PHOTO_DIR / f"{hexid}.png"


def _store_photo(hexid: str, url: str, width: int = 168, height: int = 92) -> str | None:
    """Fetch a photo and store it as a dithered 1-bit image."""
    try:
        blob = _get_bytes(url, timeout=15)
        import io
        src = Image.open(io.BytesIO(blob)).convert("L")
    except Exception:                                              # noqa: BLE001
        return None
    try:
        # Cover-fit into the target box, then Floyd-Steinberg to 1-bit: a photo
        # dithered to pure black and white is the one thing that really shows off
        # a reflective mono panel.
        #
        # The tone handling is what makes or breaks it. A plain autocontrast
        # leaves the sky as mid-grey, and a dithered mid-grey sky is mud that
        # drowns the aircraft. Cutting ~20% off each end of the histogram clamps
        # flat regions (sky, tarmac) to pure black or white and lets the subject
        # read as a photograph. Equalising, which an earlier version did on
        # low-contrast shots, spreads the histogram instead and makes it worse.
        ratio = max(width / src.width, height / src.height)
        new = (max(1, int(src.width * ratio)), max(1, int(src.height * ratio)))
        src = src.resize(new, Image.LANCZOS)
        left = (src.width - width) // 2
        top = (src.height - height) // 2
        src = src.crop((left, top, left + width, top + height))
        src = ImageOps.autocontrast(src, cutoff=(20, 30))
        out = src.convert("1")                         # Floyd–Steinberg by default
        PHOTO_DIR.mkdir(parents=True, exist_ok=True)
        out.save(_photo_path(hexid))
        return str(_photo_path(hexid))
    except Exception:                                              # noqa: BLE001
        return None


def get_airframe(hexid: str, allow_network: bool = True, load_images: bool = True) -> Airframe | None:
    """Airframe details + dithered photo for an ICAO hex, cached on disk."""
    key = (hexid or "").strip().lower()
    if not key:
        return None
    hit = AIRFRAMES.get(key)
    # Carry over whatever is still usable from the cached record. The dithered
    # file may be gone (cache cleared, or the tone curve was retuned) while the
    # source URL is still known, in which case re-render instead of losing the
    # photo until the next metadata refetch.
    keep = dict(hit) if hit else {}
    if load_images and keep.get("photo") and not os.path.exists(keep["photo"]):
        keep["photo"] = _store_photo(key, keep["photo_src"]) if keep.get("photo_src") else None
    if hit is not None and (keep.get("photo") or not allow_network or not load_images):
        try:
            frame = Airframe(**hit)
            frame.photo, frame.photo_src = keep.get("photo"), keep.get("photo_src")
            if frame.photo != hit.get("photo"):
                AIRFRAMES.set(key, asdict(frame))
            return frame
        except TypeError:
            hit, keep = None, {}
    if hit is None and not allow_network:
        return None

    try:
        payload = _get_json(f"{ADSBDB}/v0/aircraft/{key}", timeout=10)
    except Exception:                                              # noqa: BLE001
        if hit:
            try:
                return Airframe(**hit)
            except TypeError:
                pass
        return None

    ac = ((payload or {}).get("response") or {}).get("aircraft") or {}
    photo, photo_src = keep.get("photo"), keep.get("photo_src")
    src_url = ac.get("url_photo_thumbnail") or ac.get("url_photo")
    if load_images and src_url and not photo:
        photo = _store_photo(key, src_url)
        if photo:
            photo_src = src_url
    frame = Airframe(
        hex=key,
        registration=_s(ac.get("registration")),
        icao_type=_s(ac.get("icao_type")),
        model=_s(ac.get("type")),
        manufacturer=_s(ac.get("manufacturer")),
        owner=_s(ac.get("registered_owner")),
        country=_s(ac.get("registered_owner_country_name")),
        photo=photo,
        photo_src=photo_src,
    )
    AIRFRAMES.set(key, asdict(frame))
    return frame


def load_photo(path: str | None) -> Image.Image | None:
    if not path or not os.path.exists(path):
        return None
    try:
        img = Image.open(path)
        img.load()
        return img if img.mode == "1" else img.convert("1")
    except Exception:                                              # noqa: BLE001
        return None


# ── location ────────────────────────────────────────────────────────────────

_US_STATES = (
    "Alabama:AL;Alaska:AK;Arizona:AZ;Arkansas:AR;California:CA;Colorado:CO;"
    "Connecticut:CT;Delaware:DE;Florida:FL;Georgia:GA;Hawaii:HI;Idaho:ID;"
    "Illinois:IL;Indiana:IN;Iowa:IA;Kansas:KS;Kentucky:KY;Louisiana:LA;Maine:ME;"
    "Maryland:MD;Massachusetts:MA;Michigan:MI;Minnesota:MN;Mississippi:MS;"
    "Missouri:MO;Montana:MT;Nebraska:NE;Nevada:NV;New Hampshire:NH;New Jersey:NJ;"
    "New Mexico:NM;New York:NY;North Carolina:NC;North Dakota:ND;Ohio:OH;"
    "Oklahoma:OK;Oregon:OR;Pennsylvania:PA;Rhode Island:RI;South Carolina:SC;"
    "South Dakota:SD;Tennessee:TN;Texas:TX;Utah:UT;Vermont:VT;Virginia:VA;"
    "Washington:WA;West Virginia:WV;Wisconsin:WI;Wyoming:WY;District of Columbia:DC"
)
US_STATE_CODES = dict(item.split(":", 1) for item in _US_STATES.split(";"))


def short_us_place(city, region=None, region_code=None):
    """Format US locations compactly as City, ST; preserve non-US regions."""
    city, region = (city or "").strip(), (region or "").strip()
    code = (region_code or "").strip().upper()
    if len(code) != 2:
        code = US_STATE_CODES.get(region, region)
    return ", ".join(x for x in (city, code) if x)


def compact_cached_place(place):
    parts = [part.strip() for part in (place or "").rsplit(",", 1)]
    if len(parts) == 2 and parts[1] in US_STATE_CODES:
        return short_us_place(parts[0], parts[1])
    return place

# A city-sized fallback when there is no network at all: enough to point a
# 60-mile scope at the right airspace on a first boot with no connectivity.
TZ_COORDS = {
    "America/Los_Angeles": (34.05, -118.24, "Los Angeles"),
    "America/Vancouver": (49.28, -123.12, "Vancouver"),
    "America/Denver": (39.74, -104.99, "Denver"),
    "America/Phoenix": (33.45, -112.07, "Phoenix"),
    "America/Chicago": (41.88, -87.63, "Chicago"),
    "America/New_York": (40.71, -74.01, "New York"),
    "America/Toronto": (43.65, -79.38, "Toronto"),
    "America/Sao_Paulo": (-23.55, -46.63, "Sao Paulo"),
    "Europe/London": (51.51, -0.13, "London"),
    "Europe/Dublin": (53.35, -6.26, "Dublin"),
    "Europe/Paris": (48.86, 2.35, "Paris"),
    "Europe/Berlin": (52.52, 13.40, "Berlin"),
    "Europe/Madrid": (40.42, -3.70, "Madrid"),
    "Europe/Amsterdam": (52.37, 4.90, "Amsterdam"),
    "Europe/Zurich": (47.38, 8.54, "Zurich"),
    "Europe/Stockholm": (59.33, 18.07, "Stockholm"),
    "Europe/Warsaw": (52.23, 21.01, "Warsaw"),
    "Europe/Istanbul": (41.01, 28.98, "Istanbul"),
    "Asia/Dubai": (25.20, 55.27, "Dubai"),
    "Asia/Kolkata": (19.08, 72.88, "Mumbai"),
    "Asia/Singapore": (1.35, 103.82, "Singapore"),
    "Asia/Tokyo": (35.68, 139.69, "Tokyo"),
    "Asia/Shanghai": (31.23, 121.47, "Shanghai"),
    "Asia/Seoul": (37.57, 126.98, "Seoul"),
    "Asia/Hong_Kong": (22.32, 114.17, "Hong Kong"),
    "Australia/Sydney": (-33.87, 151.21, "Sydney"),
    "Australia/Perth": (-31.95, 115.86, "Perth"),
    "Pacific/Auckland": (-36.85, 174.76, "Auckland"),
    "Africa/Johannesburg": (-26.20, 28.05, "Johannesburg"),
    "Africa/Lagos": (6.52, 3.38, "Lagos"),
    "Africa/Cairo": (30.04, 31.24, "Cairo"),
}


def _tz_fallback():
    tz = os.environ.get("TZ")
    if not tz:
        try:
            with open("/etc/timezone", "r", encoding="utf-8") as fh:
                tz = fh.read().strip()
        except Exception:                                          # noqa: BLE001
            tz = None
    if tz and tz in TZ_COORDS:
        return TZ_COORDS[tz]
    return None


def load_state() -> dict:
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:                                              # noqa: BLE001
        return {}


def save_state(**kwargs) -> None:
    state = load_state()
    state.update(kwargs)
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = STATE_FILE.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(state, fh, indent=1)
        os.replace(tmp, STATE_FILE)
    except Exception:                                              # noqa: BLE001
        pass


def locate(force: bool = False, allow_network: bool = True) -> tuple[float, float, str | None]:
    """Scope centre. Cached so restarts are instant and work offline.

    Browsers only expose precise geolocation on secure origins and there is no
    GPS here, so this is IP-based: accurate to a city, which is fine for a
    60-mile radar scope. Use --lat/--lon to override.
    """
    state = load_state()
    if not force and state.get("lat") is not None and state.get("lon") is not None:
        lat, lon = _f(state.get("lat")), _f(state.get("lon"))
        if lat is not None and lon is not None and -90 <= lat <= 90 and -180 <= lon <= 180:
            return lat, lon, compact_cached_place(state.get("place"))

    for url, pick in (() if not allow_network else (
        ("https://ipapi.co/json/",
         lambda d: (_f(d.get("latitude")), _f(d.get("longitude")),
                    short_us_place(d.get("city"), d.get("region"),
                                   d.get("region_code")))),
        ("http://ip-api.com/json/",
         lambda d: (_f(d.get("lat")), _f(d.get("lon")),
                    short_us_place(d.get("city"), d.get("regionName"),
                                   d.get("region")))),
    )):
        if url.startswith("http://") and not _allow_plaintext():
            continue
        try:
            lat, lon, place = pick(_get_json(url, timeout=8))
        except Exception:                                          # noqa: BLE001
            continue
        if lat is not None and lon is not None:
            save_state(lat=lat, lon=lon, place=place)
            return lat, lon, place

    # A forced refresh must not replace a previously valid fix with the broad
    # timezone fallback just because both location services had a transient
    # failure. Keep the last known position until a real network fix arrives.
    lat, lon = _f(state.get("lat")), _f(state.get("lon"))
    if lat is not None and lon is not None and -90 <= lat <= 90 and -180 <= lon <= 180:
        return lat, lon, compact_cached_place(state.get("place"))
    fallback = _tz_fallback()
    if fallback:
        lat, lon, place = fallback
        save_state(lat=lat, lon=lon, place=f"{place} (timezone)")
        return lat, lon, f"{place} (timezone)"
    return 37.323, -122.0322, "fallback"


def _allow_plaintext() -> bool:
    return os.environ.get("FLIGHTRADAR_NO_PLAINTEXT", "0") != "1"
