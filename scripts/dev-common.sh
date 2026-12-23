#!/usr/bin/env sh
# Shared dev paths and process ownership checks. USAGE: source from dev-start/stop.sh.

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

ROOT_DIR=$(CDPATH= cd -- "$(dirname "$0")/.." && pwd)
STORE_ROOT=$(cd "$ROOT_DIR" && .venv/bin/python -c 'from numereng.config.workspace import resolve_runtime_root; print(resolve_runtime_root())')
VIZ_DIR="${VIZ_DIR:-$STORE_ROOT/tmp/dev}"
VIZ_WEB="${VIZ_WEB:-$ROOT_DIR/apps/web}"
API_PORT="${API_PORT:-8502}"
VITE_PORT="${VITE_PORT:-5173}"
API_PID_FILE="${API_PID_FILE:-$VIZ_DIR/api.pid}"
VITE_PID_FILE="${VITE_PID_FILE:-$VIZ_DIR/vite.pid}"
PORTS_FILE="${PORTS_FILE:-$VIZ_DIR/ports.env}"
CURL=curl
if [ "$(uname -s)" = Darwin ]; then
	CURL=/usr/bin/curl
fi

# --------------------------------------------------------------------------- #
# Ownership and shutdown
# --------------------------------------------------------------------------- #

start_process() {
	# Detach from terminal/task-runner process groups, with all output in the log.
	"$ROOT_DIR/.venv/bin/python" - "$@" <<'PY'
import subprocess
import sys
from pathlib import Path

pid_file, log_file, cwd, *command = sys.argv[1:]
with open(log_file, "w") as log:
    process = subprocess.Popen(
        command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log,
        stderr=subprocess.STDOUT, start_new_session=True,
    )
Path(pid_file).write_text(str(process.pid) + "\n")
PY
}

owned_pid() {
	[ -f "$1" ] || return 1
	managed_pid=$(cat "$1")
	case "$managed_pid" in ''|*[!0-9]*) return 1 ;; esac
	managed_cwd=$(lsof -a -p "$managed_pid" -d cwd -Fn 2>/dev/null | sed -n 's/^n//p')
	# Filesystem identity also handles symlinks and macOS path-case aliases.
	[ "$managed_cwd" -ef "$2" ] || return 1
	managed_command=$(ps -p "$managed_pid" -o command=) || return 1
	case "$managed_command" in *"$3"*) printf '%s\n' "$managed_pid" ;; *) return 1 ;; esac
}

stop_tree() (
	# Snapshot children before terminating their parent. Never kill by port.
	process_id=$1
	process_identity=$(ps -p "$process_id" -o lstart= -o command= || true)
	[ -n "$process_identity" ] || exit 0
	for child in $(pgrep -P "$process_id" || true); do
		stop_tree "$child"
	done
	[ "$(ps -p "$process_id" -o lstart= -o command= || true)" = "$process_identity" ] || exit 0
	kill "$process_id" 2>/dev/null || true
	attempt=0
	while [ "$(ps -p "$process_id" -o lstart= -o command= || true)" = "$process_identity" ]; do
		attempt=$((attempt + 1))
		if [ "$attempt" -ge 20 ]; then
			kill -9 "$process_id" 2>/dev/null || true
			break
		fi
		sleep 0.1
	done
)
