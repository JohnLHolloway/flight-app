# Install Flight App on a Lapis device

This repository contains **only the on-device Flight App**, not a mobile app.
It runs as the persistent `lapis` user's systemd services: one window on the
400×240 built-in panel and an optional mirror on an external TYPEC#1 monitor.
The app fetches flight data only while its window is visible; it does not make
flight-data or map-tile API requests when hidden.

## Requirements

- A Lapis device with the `ai.pamir.Lapis1` app-window API, user `lapis`,
  systemd user services, and Python 3.13 at `/usr/bin/python3`.
- Nix-store Python 3.13 packages `pillow` and `dbus-fast`. The user units
  resolve them dynamically from `/nix/store` and fail clearly if missing.
- A C compiler (`gcc` or `cc`) to build the small local ARM64 renderer from
  `aircraft_raster.c` once. This is **offline**; no compiler is needed at runtime.
- Optional external monitor on TYPEC#1: the monitor service needs the device's
  DRM/GStreamer support. With no monitor, the built-in app still works.

Install the optional compiler with the Lapis workspace Nix profile if needed,
or ask a Lapis coding assistant to install it. Do not compile the included
source on another architecture and transfer its `.so` to the device.

## Clone and install

Run these commands in a terminal as the normal `lapis` user. Do not clone on
a non-persistent temporary filesystem; the service points to your checkout.

```bash
git clone https://github.com/JohnLHolloway/flight-app.git
cd flight-app
# Build the local shared renderer for this device's CPU.

gcc -O3 -shared -fPIC aircraft_raster.c -o assets/aircraft/raster.so -lm
# If your compiler is named cc instead: replace gcc with cc.

bash deploy/install-flightradar-user.sh
systemctl --user status lapis-flight-radar.service
```

The installer writes units to `/home/lapis/.config/systemd/user/`, enables them
and restarts the app and monitor. This can replace a currently running Flight
App instance. **Do not start a second instance manually**. The units have
historical `lapis-flight-radar*` filenames for compatibility; the product and
on-screen window are named **Flight App**. No `sudo` is needed when run as
`lapis`. On Lapis versions where the user manager does not remain active at
boot, check that lingering is enabled for `lapis` with `loginctl show-user lapis
-p Linger`; device configuration may be required by its owner.

Check logs if either service fails:

```bash
journalctl --user -u lapis-flight-radar.service -n 50 --no-pager
journalctl --user -u lapis-flight-radar-monitor.service -n 50 --no-pager
```

A disconnected monitor can retry while the built-in panel remains available.
If `Pillow not found` or `dbus-fast or Pillow not found` appears in the logs,
install the matching Python 3.13 Nix packages for your Lapis system before
retrying. The source and generated aircraft meshes are bundled, with their
individual license and provenance records under `assets/aircraft/`.

## Checking services from a Lapis coding workspace

If `systemctl --user` reports `No data available` inside a coding workspace, that does not mean the app is stopped. The workspace can query the same user manager through its socket:

```bash
busctl --address="unix:path=/run/user/$(id -u)/bus" get-property \
  org.freedesktop.systemd1 /org/freedesktop/systemd1/unit/lapis_2dflight_2dradar_2eservice \
  org.freedesktop.systemd1.Unit ActiveState
journalctl --user-unit=lapis-flight-radar.service -n 10 --no-pager
```

Use a normal device login shell for the installer commands above.

## Upgrade, stop, and uninstall

```bash
cd flight-app
git pull --ff-only
bash deploy/install-flightradar-user.sh  # restart the updated code
# To stop without uninstalling:
systemctl --user stop lapis-flight-radar.service lapis-flight-radar-monitor.service
# To remove both service units, from the checkout:
bash deploy/install-flightradar-user.sh --uninstall
```

Uninstall leaves the checkout and local cached state in
`~/.local/state/lapis-flightradar/` intact. Remove them separately only if
you intentionally want to erase them. To run tests offline without starting the
app, set `PYTHONPATH` to the two Nix Python package site-packages directories
and run `PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -m unittest discover -p
"test_*.py"` in the checkout.

## Privacy and licensing

The installed panel service disables the plaintext IP geolocation fallback. If HTTPS location lookup fails, the app uses cached or approximate location instead.

No personal device state, cached flight data, private runtime socket or model
render-review frames are in the repository. Live positions from adsb.lol are
ODbL data; map tiles and aircraft photos have third-party terms. The
FlightGear/IDG aircraft derivatives are GPL-licensed; retain the original
source, author attributions, `LICENSE`/`COPYING` files, provenance and build
scripts when redistributing. See [README.md](README.md) and
[ASSET-LICENSES.md](ASSET-LICENSES.md).
