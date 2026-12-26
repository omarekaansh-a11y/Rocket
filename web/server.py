#!/usr/bin/env python3
"""Minimal zero-dependency static server for the Live 3D Rocket Landing Viewer.

Serves:
  /             -> web/
  /artifacts/*  -> artifacts/
"""

from __future__ import annotations

import functools
import http.server
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT_DIR / "web"
ARTIFACTS_DIR = ROOT_DIR / "artifacts"


class RocketRequestHandler(http.server.SimpleHTTPRequestHandler):
    def translate_path(self, path: str) -> str:
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean.startswith("/artifacts/"):
            rel = clean[len("/artifacts/") :].lstrip("/")
            candidate = (ARTIFACTS_DIR / rel).resolve()
            if str(candidate).startswith(str(ARTIFACTS_DIR.resolve())):
                return str(candidate)
        rel = clean.lstrip("/")
        if not rel:
            rel = "index.html"
        candidate = (WEB_DIR / rel).resolve()
        if str(candidate).startswith(str(WEB_DIR.resolve())):
            return str(candidate)
        return str(WEB_DIR / "index.html")

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        super().end_headers()

    def log_message(self, format: str, *args) -> None:
        sys.stdout.write(f"[rocket-viewer] {self.address_string()} - {format % args}\n")
        sys.stdout.flush()


def main() -> None:
    port = int(os.environ.get("PORT", "8080"))
    handler = functools.partial(RocketRequestHandler, directory=str(WEB_DIR))
    with http.server.ThreadingHTTPServer(("0.0.0.0", port), handler) as httpd:
        print(f"Serving Rocket 3D Viewer on http://localhost:{port} (web={WEB_DIR})")
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nShutting down.")


if __name__ == "__main__":
    main()
