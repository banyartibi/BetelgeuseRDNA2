#!/bin/sh
# Launch bel-server inside the betelgeuse.slice cgroup (aggregate 14GiB cap).
# Falls back to a plain launch if systemd-run/user slice is unavailable.
set -eu
BIN="${BETELGEUSE_BIN:-$HOME/Betelgeuse-g10/build-glimmer-g10/bin/bel-server}"
exec systemd-run --user --scope --slice=betelgeuse.slice \
  -p MemoryHigh=12.5G -p MemoryMax=14G -p MemorySwapMax=4G \
  "$BIN" "$@" 2>/dev/null || exec "$BIN" "$@"
