#!/usr/bin/env sh
# Start/reuse Numereng at http://numereng.localhost:<port>. USAGE: just dev
# VIZ_API_URL=https://host:port just dev  serves the local frontend against an existing viz API.

set -eu

# --------------------------------------------------------------------------- #
# Configuration and helpers
# --------------------------------------------------------------------------- #

# shellcheck source=dev-common.sh
. "$(dirname "$0")/dev-common.sh"
PORT_SCAN_LIMIT="${PORT_SCAN_LIMIT:-50}"
DEV_OPEN="${DEV_OPEN:-0}"
REMOTE_API="${VIZ_API_URL:-}"
REMOTE_API="${REMOTE_API%/}"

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

api_url() {
	if [ -n "$REMOTE_API" ]; then echo "$REMOTE_API"; else echo "http://127.0.0.1:$1"; fi
}

show_dashboard() {
	DEV_URL="http://numereng.localhost:$VITE_PORT"
	"$CURL" --noproxy '*' -fsS --max-time 5 "$DEV_URL" >/dev/null
	echo "Dashboard: $DEV_URL"
	if [ -n "$REMOTE_API" ]; then
		echo "API: $REMOTE_API (remote; logs: $VIZ_DIR)"
	else
		echo "API: http://127.0.0.1:$API_PORT (logs: $VIZ_DIR)"
	fi
	if [ "$DEV_OPEN" = 1 ]; then
		if [ "$(uname -s)" = Darwin ]; then
			open "$DEV_URL"
		elif command -v xdg-open >/dev/null 2>&1; then
			xdg-open "$DEV_URL"
		fi
	fi
}

if [ -n "$REMOTE_API" ] && ! "$CURL" -fsS --max-time 10 "$REMOTE_API/healthz" >/dev/null 2>&1; then
	echo "VIZ_API_URL $REMOTE_API is not answering /healthz" >&2
	exit 1
fi

# --------------------------------------------------------------------------- #
# Reuse or start
# --------------------------------------------------------------------------- #

if [ -f "$PORTS_FILE" ] &&
	owned_pid "$VITE_PID_FILE" "$VIZ_WEB" 'pnpm run dev' >/dev/null; then
	# shellcheck disable=SC1090
	. "$PORTS_FILE"
	if [ "${DEV_API_URL:-}" = "$(api_url "${DEV_API_PORT:-}")" ] &&
		{ [ -n "$REMOTE_API" ] || owned_pid "$API_PID_FILE" "$ROOT_DIR" 'uvicorn apps.api.serve:app' >/dev/null; } &&
		"$CURL" -fsS --max-time 5 "$DEV_API_URL/healthz" >/dev/null 2>&1 &&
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
if [ -z "$REMOTE_API" ]; then
	API_PORT=$(find_free_port "$API_PORT")
fi
VITE_PORT=$(find_free_port "$VITE_PORT")
if [ "$API_PORT" = "$VITE_PORT" ]; then
	VITE_PORT=$(find_free_port "$((VITE_PORT + 1))")
fi
API_URL=$(api_url "$API_PORT")
printf 'DEV_API_PORT=%s\nDEV_VITE_PORT=%s\nDEV_API_URL=%s\n' "$API_PORT" "$VITE_PORT" "$API_URL" > "$PORTS_FILE"

if [ ! -d "$VIZ_WEB/node_modules" ]; then
	(cd "$VIZ_WEB" && pnpm install --frozen-lockfile)
fi

# On failure, stop only the owned services created by this attempt.
trap '"$ROOT_DIR/scripts/dev-stop.sh"' EXIT
trap 'exit 1' HUP INT TERM

if [ -z "$REMOTE_API" ]; then
	start_process "$API_PID_FILE" "$VIZ_DIR/api.log" "$ROOT_DIR" \
		uv run python -m uvicorn apps.api.serve:app --host 127.0.0.1 --port "$API_PORT"
fi
(
	if [ -n "$REMOTE_API" ]; then
		export VIZ_API_URL="$REMOTE_API"
	else
		export VIZ_API_PORT="$API_PORT"
	fi
	export VIZ_API_BASE="$API_URL/api"
	start_process "$VITE_PID_FILE" "$VIZ_DIR/vite.log" "$VIZ_WEB" \
		pnpm run dev --host 127.0.0.1 --port "$VITE_PORT" --strictPort
)

# --------------------------------------------------------------------------- #
# Readiness and browser
# --------------------------------------------------------------------------- #

attempt=0
until "$CURL" -fsS --max-time 2 "$API_URL/healthz" >/dev/null 2>&1; do
	attempt=$((attempt + 1))
	if [ "$attempt" -gt 50 ]; then
		echo "API failed to start at $API_URL"
		[ -n "$REMOTE_API" ] || tail -n 80 "$VIZ_DIR/api.log"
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
