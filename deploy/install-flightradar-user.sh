#!/usr/bin/env bash
# Install Flight App as *user* services for user `lapis`, and restart them.
#
#   bash install-flightradar-user.sh              # as user lapis
#   sudo bash install-flightradar-user.sh         # or with sudo (re-execs as lapis)
#   sudo bash install-flightradar-user.sh --uninstall
#
# Why user services rather than units in /etc/systemd/system:
#
#   /etc on this device is a copy-on-write overlay (upperdir /data/lapis-etc/
#   upper) that is rebuilt at boot, keeping only an allowlist of files. Units
#   written into /etc/systemd/system therefore disappear on the next reboot —
#   they work until then, which is a nasty way to fail. /home persists, and
#   lingering is enabled for user `lapis`, so user units both survive and start
#   at boot. This is also how the Pomodoro app is installed.
#
# User `lapis` is already in the groups these services need: `video` for
# the Rockchip DRM card, `input` for the USB knob, and `lapis-display-client` for the
# app-window API. No group changes are required.

set -euo pipefail

TARGET_USER=lapis
APPDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UNIT_DIR="/home/$TARGET_USER/.config/systemd/user"
UNITS=(lapis-flight-radar.service lapis-flight-radar-monitor.service)

as_user() {
	if [ "$(id -un)" = "$TARGET_USER" ]; then
		XDG_RUNTIME_DIR="/run/user/$(id -u)" systemctl --user "$@"
	else
		local uid
		uid="$(id -u "$TARGET_USER")"
		sudo -u "$TARGET_USER" XDG_RUNTIME_DIR="/run/user/$uid" systemctl --user "$@"
	fi
}

case "${1:-}" in
	--uninstall)
		echo "Stopping and removing the Flight App user services"
		as_user disable --now "${UNITS[@]}" 2>/dev/null || true
		for unit in "${UNITS[@]}"; do rm -f "$UNIT_DIR/$unit"; done
		as_user daemon-reload
		echo "Done. App files in $APPDIR were left in place."
		exit 0
		;;
	-h|--help)
		sed -n '2,20p' "$0"
		exit 0
		;;
	"") ;;
	*)
		echo "unknown option: $1" >&2
		exit 2
		;;
esac

[ -f "$APPDIR/panel_app.py" ] || { echo "panel_app.py not found in $APPDIR" >&2; exit 1; }
[ -f "$APPDIR/monitor_sink.py" ] || { echo "monitor_sink.py not found in $APPDIR" >&2; exit 1; }

echo "App directory: $APPDIR"
echo "User:          $TARGET_USER"
as_user show-environment >/dev/null || { echo "Cannot reach the systemd user manager; no units installed." >&2; exit 1; }
install -d -m 0755 "$UNIT_DIR"
# Keep the repository usable under any checkout path, including ampersands.
sed_escape() { printf "%s" "$1" | sed "s/[\\&|]/\\\\&/g"; }
escaped_appdir="$(sed_escape "$APPDIR")"
for unit in "${UNITS[@]}"; do
	sed "s|__APPDIR__|$escaped_appdir|g" "$APPDIR/deploy/$unit" >"$UNIT_DIR/$unit"
	chmod 0644 "$UNIT_DIR/$unit"
	echo "  installed $UNIT_DIR/$unit"
done

as_user daemon-reload
as_user enable "${UNITS[@]}"
# restart, not start: a code change has to actually take effect.
as_user restart "${UNITS[@]}"

sleep 3
for unit in "${UNITS[@]}"; do
	as_user is-active --quiet "$unit" || { echo "$unit failed to stay active; check journalctl --user -u $unit" >&2; exit 1; }
done
echo
echo "The app should be drawing on the built-in display, and the monitor on TYPEC#1"
echo "should show the same screens. Logs:"
echo "  systemctl --user status lapis-flight-radar"
echo "  systemctl --user status lapis-flight-radar-monitor"
echo "  journalctl --user -u lapis-flight-radar-monitor -f"
