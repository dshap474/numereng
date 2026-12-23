#!/usr/bin/env sh
# Stop only Numereng's owned dev processes. USAGE: just kill

set -eu

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

# shellcheck source=dev-common.sh
. "$(dirname "$0")/dev-common.sh"

# --------------------------------------------------------------------------- #
# Shutdown
# --------------------------------------------------------------------------- #

stopped=0
if pid=$(owned_pid "$API_PID_FILE" "$ROOT_DIR" 'uvicorn apps.api.serve:app'); then
	stop_tree "$pid"
	stopped=1
fi
if pid=$(owned_pid "$VITE_PID_FILE" "$VIZ_WEB" 'pnpm run dev'); then
	stop_tree "$pid"
	stopped=1
fi
rm -f "$API_PID_FILE" "$VITE_PID_FILE" "$PORTS_FILE"
if [ "$stopped" = 1 ]; then
	echo "Numereng dev servers stopped."
else
	echo "Numereng dev servers not running."
fi
