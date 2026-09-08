#!/usr/bin/env sh
# Start/reuse Numereng at https://numereng.localhost. USAGE: just dev
# Run just dev-setup once on macOS. DEV_PROXY=0 uses the direct Vite URL.

set -eu

# --------------------------------------------------------------------------- #
# Configuration and helpers
# --------------------------------------------------------------------------- #

# shellcheck source=dev-common.sh
. "$(dirname "$0")/dev-common.sh"
PORT_SCAN_LIMIT="${PORT_SCAN_LIMIT:-50}"
DEV_PROXY="${DEV_PROXY:-1}"
DEV_OPEN="${DEV_OPEN:-1}"

find_free_port() {
	port=$1
	tried=0
	while lsof -ti:"$port" >/dev/null 2>&1; do
		tried=$((tried + 1))
		if [ "$tried" -ge "$PORT_SCAN_LIMIT" ]; then
			echo "No free port found in range $1-$port" >&2
			exit 1
		fi
		port=$((port + 1))
	done
	echo "$port"
}

show_dashboard() {
	if [ "$DEV_PROXY" = 1 ]; then
		dev_proxy up "$VITE_PORT"
		"$CURL" -fsS --max-time 5 --retry 3 --retry-delay 1 --retry-all-errors "$DEV_URL" >/dev/null
	else
		DEV_URL="http://127.0.0.1:$VITE_PORT"
	fi
	echo "Dashboard: $DEV_URL"
	echo "API: http://127.0.0.1:$API_PORT (logs: $VIZ_DIR)"
	if [ "$DEV_OPEN" = 1 ]; then
		if [ "$(uname -s)" = Darwin ]; then
			open "$DEV_URL"
		elif command -v xdg-open >/dev/null 2>&1; then
			xdg-open "$DEV_URL"
		fi
	fi
}

# --------------------------------------------------------------------------- #
# Reuse or start
# --------------------------------------------------------------------------- #

if [ "$DEV_PROXY" = 1 ]; then
	dev_proxy check
fi

if [ -f "$PORTS_FILE" ] &&
	owned_pid "$API_PID_FILE" "$ROOT_DIR" 'uvicorn viz.api:app' >/dev/null &&
	owned_pid "$VITE_PID_FILE" "$VIZ_WEB" 'npm run dev' >/dev/null; then
	# shellcheck disable=SC1090
	. "$PORTS_FILE"
	if "$CURL" -fsS --max-time 2 "http://127.0.0.1:$DEV_API_PORT/healthz" >/dev/null 2>&1 &&
		"$CURL" -fsS --max-time 2 "http://127.0.0.1:$DEV_VITE_PORT" >/dev/null 2>&1; then
		API_PORT=$DEV_API_PORT
		VITE_PORT=$DEV_VITE_PORT
		echo "Reusing the running Numereng dev stack."
		show_dashboard
		exit 0
	fi
fi

"$ROOT_DIR/scripts/dev-stop.sh"
mkdir -p "$VIZ_DIR"
API_PORT=$(find_free_port "$API_PORT")
VITE_PORT=$(find_free_port "$VITE_PORT")
if [ "$API_PORT" = "$VITE_PORT" ]; then
	VITE_PORT=$(find_free_port "$((VITE_PORT + 1))")
fi
printf 'DEV_API_PORT=%s\nDEV_VITE_PORT=%s\n' "$API_PORT" "$VITE_PORT" > "$PORTS_FILE"

if [ ! -d "$VIZ_WEB/node_modules" ]; then
	(cd "$VIZ_WEB" && npm install --include=dev)
fi

if [ "${DEV_BOOTSTRAP_REMOTES:-1}" = 1 ]; then
	(cd "$ROOT_DIR" && uv run numereng remote bootstrap-viz --workspace "$ROOT_DIR" > "$VIZ_DIR/bootstrap.log" 2>&1)
	cat "$VIZ_DIR/bootstrap.log"
fi

# On failure, stop only the owned services created by this attempt.
trap '"$ROOT_DIR/scripts/dev-stop.sh"' EXIT
trap 'exit 1' HUP INT TERM

start_process "$API_PID_FILE" "$VIZ_DIR/api.log" "$ROOT_DIR" \
	uv run python -m uvicorn viz.api:app --host 127.0.0.1 --port "$API_PORT"
(
	export VIZ_API_PORT="$API_PORT"
	export VIZ_API_BASE="http://127.0.0.1:$API_PORT/api"
	start_process "$VITE_PID_FILE" "$VIZ_DIR/vite.log" "$VIZ_WEB" \
		npm run dev -- --host 127.0.0.1 --port "$VITE_PORT" --strictPort
)

# --------------------------------------------------------------------------- #
# Readiness and browser
# --------------------------------------------------------------------------- #

attempt=0
until "$CURL" -fsS --max-time 2 "http://127.0.0.1:$API_PORT/healthz" >/dev/null 2>&1; do
	attempt=$((attempt + 1))
	if [ "$attempt" -gt 50 ]; then
		echo "API failed to start on port $API_PORT"
		tail -n 80 "$VIZ_DIR/api.log"
		exit 1
	fi
	sleep 0.2
done
attempt=0
until "$CURL" -fsS --max-time 2 "http://127.0.0.1:$VITE_PORT" >/dev/null 2>&1; do
	attempt=$((attempt + 1))
	if [ "$attempt" -gt 80 ]; then
		echo "Vite failed to start on port $VITE_PORT"
		tail -n 80 "$VIZ_DIR/vite.log"
		exit 1
	fi
	sleep 0.2
done

show_dashboard
trap - EXIT HUP INT TERM
