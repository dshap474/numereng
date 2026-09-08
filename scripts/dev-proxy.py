"""Manage Numereng's route in a shared local Caddy proxy.

USAGE: python scripts/dev-proxy.py setup|check|up <vite-port>|down
`setup` installs the macOS service, local hostname and certificate trust once.
Other commands only change this checkout's route; Caddy persists routes itself.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import plistlib
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
from contextlib import chdir
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

# --------------------------------------------------------------------------- #
# Local proxy contract
# --------------------------------------------------------------------------- #

ROOT = Path(__file__).resolve().parent.parent
with chdir(ROOT):
    ROOT = Path.cwd()  # Canonical filesystem spelling, including on macOS.
HOST = "numereng.localhost"
ADMIN = os.environ.get("DEV_PROXY_ADMIN", "http://127.0.0.1:2019")
SERVER_ID = "local-dev-server"
ROUTE_ID = "numereng-" + hashlib.sha256(str(ROOT).encode()).hexdigest()[:12]
SERVICE = "local.dev.caddy"
SUPPORT = Path("/Library/Application Support/CaddyLocal")
DAEMON = Path("/Library/LaunchDaemons") / f"{SERVICE}.plist"
CLIENT = build_opener(ProxyHandler({}))


def request(path: str, method: str = "GET", payload=None, etag: str | None = None):
    headers = {"Content-Type": "application/json"}
    if etag:
        headers["If-Match"] = etag
    data = None if payload is None else json.dumps(payload).encode()
    with CLIENT.open(Request(ADMIN + path, data=data, headers=headers, method=method), timeout=10) as response:
        body = response.read()
        return json.loads(body) if body else None, response.headers.get("Etag")


def check():
    try:
        server, etag = request(f"/id/{SERVER_ID}")
    except (URLError, TimeoutError) as exc:
        message = "Local Caddy proxy unavailable. Run `just dev-setup` (or use DEV_PROXY=0 just dev)."
        raise RuntimeError(message) from exc
    if server.get("@id") != SERVER_ID:
        raise RuntimeError("The Caddy endpoint does not belong to the shared local dev proxy.")
    return server, etag


def check_https() -> None:
    result = subprocess.run(
        ["/usr/bin/curl", "--noproxy", "*", "-fsS", "--max-time", "5", "https://localhost"],
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise RuntimeError(
            "Local proxy HTTPS is not ready or its certificate is not trusted. "
            "Run `just dev-setup` and approve the macOS certificate prompt.\n" + result.stderr.strip()
        )


def route(port: int | None) -> None:
    try:
        server, etag = check()
    except RuntimeError:
        if port is None:
            return  # Stopping an app does not require a running proxy.
        raise
    routes = server.get("routes", [])
    own = next((item for item in routes if item.get("@id") == ROUTE_ID), None)
    if port is None:
        if own:
            request(f"/id/{ROUTE_ID}", "DELETE", etag=etag)
        return
    for item in routes:
        if any(HOST in match.get("host", []) for match in item.get("match", [])) and item is not own:
            raise RuntimeError(f"{HOST} is already assigned to another checkout; stop that checkout first.")
    target = {
        "@id": ROUTE_ID,
        "match": [{"host": [HOST]}],
        "handle": [{"handler": "reverse_proxy", "upstreams": [{"dial": f"127.0.0.1:{port}"}]}],
        "terminal": True,
    }
    if own != target:
        path = f"/id/{ROUTE_ID}" if own else f"/id/{SERVER_ID}/routes"
        request(path, "PATCH" if own else "POST", target, etag)


# --------------------------------------------------------------------------- #
# One-time macOS setup
# --------------------------------------------------------------------------- #


def initial_config(caddy: str) -> dict:
    caddyfile = """{
    admin 127.0.0.1:2019
    default_bind 127.0.0.1 [::1]
    local_certs
    skip_install_trust
    auto_https disable_redirects
}
https://localhost {
    respond "Local development proxy" 200
}
http://:80 {
    redir https://{host}{uri} 308
}
"""
    result = subprocess.run(
        [caddy, "adapt", "--config", "-", "--adapter", "caddyfile"],
        input=caddyfile,
        text=True,
        capture_output=True,
        check=True,
    )
    config = json.loads(result.stdout)
    for server in config["apps"]["http"]["servers"].values():
        if "127.0.0.1:443" in server["listen"]:
            server["@id"] = SERVER_ID
    return config


def install_service(caddy: str) -> None:
    config = initial_config(caddy)
    certificate = SUPPORT / "data/caddy/pki/authorities/local/root.crt"
    with tempfile.TemporaryDirectory(prefix="numereng-dev-setup-") as directory:
        stage = Path(directory)
        (stage / "caddy.json").write_text(json.dumps(config, indent=2) + "\n")
        daemon = {
            "Label": SERVICE,
            "ProgramArguments": [caddy, "run", "--resume", "--config", str(SUPPORT / "caddy.json")],
            "EnvironmentVariables": {
                "XDG_DATA_HOME": str(SUPPORT / "data"),
                "XDG_CONFIG_HOME": str(SUPPORT / "config"),
            },
            "RunAtLoad": True,
            "KeepAlive": True,
            "StandardOutPath": str(SUPPORT / "caddy.log"),
            "StandardErrorPath": str(SUPPORT / "caddy.log"),
        }
        (stage / "daemon.plist").write_bytes(plistlib.dumps(daemon))

        def q(path):
            return shlex.quote(str(path))

        script = f"""#!/bin/sh
# Install the shared loopback-only Caddy service and Numereng's local name.
# USAGE: invoked by just dev-setup through the macOS administrator dialog.
set -eu

# --------------------------------------------------------------------------- #
# Service installation (preserve an existing service and its saved routes)
# --------------------------------------------------------------------------- #
install -d -m 755 {q(SUPPORT)}
if [ ! -f {q(DAEMON)} ]; then
    install -m 644 {q(stage / "caddy.json")} {q(SUPPORT / "caddy.json")}
    install -m 644 {q(stage / "daemon.plist")} {q(DAEMON)}
fi
if ! launchctl print system/{SERVICE} >/dev/null 2>&1; then
    launchctl bootstrap system {q(DAEMON)}
fi

# --------------------------------------------------------------------------- #
# System hostname and certificate generation
# --------------------------------------------------------------------------- #
if ! awk '$1 == "127.0.0.1" {{ for (i=2; i<=NF; i++) if ($i == "{HOST}") found=1 }}
    END {{ exit !found }}' /etc/hosts; then
    printf '\\n127.0.0.1 {HOST} # Numereng local development\\n' >> /etc/hosts
fi
dscacheutil -flushcache
attempt=0
until [ -f {q(certificate)} ]; do
    attempt=$((attempt + 1))
    if [ "$attempt" -gt 50 ]; then
        tail -n 30 {q(SUPPORT / "caddy.log")}
        exit 1
    fi
    sleep 0.2
done
"""
        installer = stage / "install.sh"
        installer.write_text(script)
        print("Installing the local Caddy service and hostname; macOS will request administrator access.", flush=True)
        command = f"/bin/sh {q(installer)}"
        subprocess.run(
            ["osascript", "-e", f"do shell script {json.dumps(command)} with administrator privileges"],
            check=True,
        )


def setup() -> None:
    if sys.platform != "darwin":
        raise RuntimeError("Automatic proxy setup supports macOS. Use DEV_PROXY=0 for direct local ports elsewhere.")
    caddy = shutil.which("caddy")
    if not caddy:
        raise RuntimeError("Install Caddy first: brew install caddy")
    # Never replace another Caddy service on the admin endpoint.
    installed = False
    try:
        request("/config/")
    except URLError:
        pass
    else:
        check()
        try:
            installed = DAEMON.exists() and socket.gethostbyname(HOST) == "127.0.0.1"
        except socket.gaierror:
            pass
    if not installed:
        install_service(caddy)
    check()
    try:
        check_https()
    except RuntimeError:
        # Only the public certificate crosses out of the root-owned service.
        authority, _ = request("/pki/ca/local")
        with tempfile.TemporaryDirectory(prefix="numereng-dev-trust-") as directory:
            certificate = Path(directory) / "root.crt"
            certificate.write_text(authority["root_certificate"])
            print("Trusting local HTTPS for your macOS account; approve the certificate prompt.", flush=True)
            # Run in the user's interactive session, never inside privileged osascript.
            subprocess.run(
                [
                    "/usr/bin/security",
                    "add-trusted-cert",
                    "-r",
                    "trustRoot",
                    "-p",
                    "ssl",
                    "-k",
                    str(Path.home() / "Library/Keychains/login.keychain-db"),
                    str(certificate),
                ],
                check=True,
            )
        check_https()
    print("Local HTTPS ready. Run `just dev` to open https://numereng.localhost.")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("setup", "check", "up", "down"))
    parser.add_argument("port", nargs="?", type=int)
    args = parser.parse_args()
    if args.command == "setup":
        setup()
    elif args.command == "check":
        check()
        check_https()
    elif args.command == "down":
        route(None)
    elif args.port is None or not 1 <= args.port <= 65535:
        parser.error("up requires a valid Vite port")
    else:
        route(args.port)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, HTTPError, OSError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        sys.exit(1)
