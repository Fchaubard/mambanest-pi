#!/usr/bin/env python3
"""A tiny static file server with HTTP Range support, for testing the downloader and for serving a copy of the release.

    python3 scripts/range_server.py --root release_staging --port 8765 \\
        --prefix /Fchaubard/mambanest-pi/releases/download/weights-v1

    MAMBANEST_SOURCE=http://127.0.0.1:8765/Fchaubard/mambanest-pi/releases/download/weights-v1 ./mambanest

Python's own ``http.server`` does not answer Range requests, so a broken download could not be continued against it.
This one serves the flat files of ``--root`` under ``--prefix``: GET and HEAD, ``Range: bytes=N-`` and ``bytes=N-M``
(206 with Content-Range, 416 past the end), 404 for anything else. No folder listing, no file outside the root.

``--redirect``: a GET under the prefix answers 302 to another path of this server, as GitHub does for release assets
(the asset's address sends the client on to a file server). ``--throttle-mbps N`` slows the transfer down.
The test hooks (``drop_after``, ``ignore_range``, ``corrupt``) are set from the unit tests.
"""
from __future__ import annotations

import argparse
import re
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
CDN = "/_files/"
CHUNK = 1 << 16


class RangeHandler(BaseHTTPRequestHandler):
    root: Path = Path(".")
    prefix: str = ""
    redirect: bool = False
    throttle: float = 0.0            # bytes per second, 0 = no limit
    drop_after: int = 0              # test hook: close the connection after this many body bytes, once per file
    ignore_range: bool = False       # test hook: answer 200 with the whole file whatever the Range
    corrupt: bool = False            # test hook: flip the first byte of every body
    seen: list = []                  # (method, path, Range header or "")
    dropped: set = set()
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args) -> None:
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)

    def _file(self):
        path = urllib.parse.unquote(self.path.split("?")[0])
        for base in (self.prefix.rstrip("/") + "/", CDN):
            if path.startswith(base):
                name = path[len(base):]
                if SAFE_NAME.match(name) and (self.root / name).is_file():
                    return base, name
        return None, None

    def _plain(self, code: int, text: str, extra: dict = {}) -> None:
        body = text.encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/plain")
        self.send_header("Content-Length", str(len(body)))
        for k, v in extra.items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        rng = self.headers.get("Range", "")
        type(self).seen.append((self.command, self.path, rng))
        base, name = self._file()
        if name is None:
            return self._plain(404, "Not Found\n")
        if self.redirect and base != CDN:
            return self._plain(302, "", {"Location": f"{CDN}{name}?token=test"})
        f = self.root / name
        size = f.stat().st_size
        start, end = 0, size - 1
        m = re.fullmatch(r"bytes=(\d+)-(\d*)", rng.strip()) if rng and not self.ignore_range else None
        if m:
            start = int(m.group(1))
            end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            if start >= size or start > end:
                return self._plain(416, "", {"Content-Range": f"bytes */{size}"})
        n = end - start + 1
        self.send_response(206 if m else 200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(n))
        if m:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        sent, t0 = 0, time.time()
        drop = self.drop_after if self.drop_after and name not in type(self).dropped else 0
        with open(f, "rb") as fh:
            fh.seek(start)
            while sent < n:
                b = fh.read(min(CHUNK, n - sent))
                if not b:
                    break
                if self.corrupt and sent == 0:
                    b = bytes([b[0] ^ 0xFF]) + b[1:]
                if drop and sent + len(b) >= drop:
                    self.wfile.write(b[:drop - sent])
                    self.wfile.flush()
                    type(self).dropped.add(name)
                    self.close_connection = True
                    self.connection.close()                          # a broken connection, in the middle of the file
                    return
                try:
                    self.wfile.write(b)
                except (BrokenPipeError, ConnectionResetError):
                    return
                sent += len(b)
                if self.throttle:
                    wait = sent / self.throttle - (time.time() - t0)
                    if wait > 0:
                        time.sleep(wait)


def make_server(root, prefix: str = "", port: int = 0, host: str = "127.0.0.1", **hooks) -> ThreadingHTTPServer:
    """A server for ``root`` under ``prefix``. ``hooks``: redirect, throttle, drop_after, ignore_range, corrupt."""
    handler = type("BoundRangeHandler", (RangeHandler,), {"root": Path(root), "prefix": prefix, "seen": [], "dropped": set(), **hooks})
    srv = ThreadingHTTPServer((host, port), handler)
    srv.daemon_threads = True
    return srv


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="the folder to serve (flat files)")
    ap.add_argument("--prefix", default="", help="the URL path the files are served under")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--redirect", action="store_true", help="answer 302 first, as GitHub does for release assets")
    ap.add_argument("--throttle-mbps", dest="mbps", type=float, default=0.0, help="megabytes per second per download (0 = no limit)")
    ap.add_argument("--verbose", action="store_true", help="print one line per request")
    a = ap.parse_args(argv)
    srv = make_server(a.root, a.prefix, a.port, a.host, redirect=a.redirect, throttle=a.mbps * 1e6)
    srv.verbose = a.verbose
    print(f"serving {a.root} at http://{a.host}:{srv.server_address[1]}{a.prefix.rstrip('/')}/ (Range supported). Ctrl-C stops it.", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
