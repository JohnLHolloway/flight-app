#!/usr/bin/env bash
# Shared launch environment for the panel and optional external display.
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:-}" in
  panel_app.py|monitor_sink.py) ;;
  *) echo 'expected panel_app.py or monitor_sink.py' >&2; exit 2 ;;
esac
paths=()
for package in pillow dbus-fast; do
  [[ $package == dbus-fast && $1 == monitor_sink.py ]] && continue
  found=false
  for dir in /nix/store/*-python3.13-"$package"-*/lib/python3.13/site-packages; do
    [[ -d $dir ]] || continue
    paths+=("$dir"); found=true; break
  done
  if ! "$found"; then echo "Python 3.13 $package not found in /nix/store" >&2; exit 1; fi
done
IFS=:
export PYTHONPATH="${paths[*]}"
exec /usr/bin/python3 "$@"
