"""Serve the built dashboard locally and open it in its own window.

  propscout dashboard          start (or reuse) the server, open the window
The built site (dashboard/dist) is served at /, and /data/* is served live from
dashboard/public/data, so the window always shows the latest export without a
rebuild. If the server is already running, this just opens another window.
"""
from __future__ import annotations

import functools
import http.server
import shutil
import socket
import subprocess
import webbrowser
from pathlib import Path

from . import config

DIST = config.DIST_DIR
DATA = config.EXPORT_DIR
PORT = 5180


class Handler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        # Liveness/readiness probe: the site is built. It doesn't check the data export.
        if self.path.split("?", 1)[0] == "/healthz":
            ok = (DIST / "index.html").exists()
            body = b"ok" if ok else b"dashboard not built"
            self.send_response(200 if ok else 503)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def translate_path(self, path: str) -> str:
        clean = path.split("?", 1)[0].split("#", 1)[0]
        if clean.startswith("/data/"):
            target = (DATA / clean[len("/data/"):]).resolve()
            if DATA.resolve() in target.parents or target == DATA.resolve():
                return str(target)
            return str(DATA / "__forbidden__")
        return super().translate_path(path)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")  # always the latest export
        super().end_headers()

    def log_message(self, *args):  # quiet
        pass


def _running(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def open_window(url: str) -> None:
    """Edge or Chrome in app mode (own window, no tabs); else the default browser."""
    for exe in ("msedge", "chrome"):
        path = shutil.which(exe) or next((str(p) for p in (
            Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
            Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
            Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        ) if exe in p.name and p.exists()), None)
        if path:
            subprocess.Popen([path, f"--app={url}", "--window-size=1320,900"])
            return
    webbrowser.open(url)


def main(port: int = PORT, open_it: bool = True, host: str = "127.0.0.1") -> None:
    """host 127.0.0.1 keeps the desktop app private; a container passes 0.0.0.0 so
    the Kubernetes Service can reach it."""
    if not (DIST / "index.html").exists():
        raise SystemExit("dashboard not built yet: run `npm run build` in propscout/dashboard")
    DATA.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{port}/#/overview"
    if _running(port):
        if open_it:
            open_window(url)
        return
    server = http.server.ThreadingHTTPServer((host, port),
                                             functools.partial(Handler, directory=str(DIST)))
    if open_it:
        open_window(url)
    server.serve_forever()
