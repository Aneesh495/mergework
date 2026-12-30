"""Loopback inspector. No filesystem access from HTTP requests."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib.resources import files
import json

from .diff import compare
from .files import Error, bounded, canonical, fields, require, unhex
from .text import inspect


def view(old, new, body):
    fields(body, "kind value")
    value = body["value"]
    require(type(value) is str, "expected a string")
    bounded(len(value), 0, 4096)
    if body["kind"] == "hex":
        raw = unhex(value)
        details = None
    else:
        require(body["kind"] == "text", "unknown input mode")
        require(old.policy == new.policy, "text policies differ, use hex")
        details = [inspect(v, value) for v in (old, new)]
        raw = details[0]["normalized"].encode()
    diff = compare(old, new, raw)
    return dict(diff=diff, details=details, raw=raw.hex(), names=[old.fingerprint, new.fingerprint],
                pieces=[[v.pieces[i].hex() for i in ids] for v, ids in
                        ((old, diff["old"]), (new, diff["new"]))])


def server(old, new, port):
    html = files("mergework").joinpath("inspector.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, content, mime="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
                             "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
            self.end_headers()
            self.wfile.write(content)

        def valid(self):
            return self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"

        def do_GET(self):
            if self.valid() and self.path == "/":
                self.send(200, html, "text/html; charset=utf-8")
            else:
                self.send_error(404)

        def do_POST(self):
            origin = f"http://127.0.0.1:{self.server.server_port}"
            if not (self.valid() and self.path == "/inspect" and
                    self.headers.get("Origin") == origin and
                    self.headers.get_content_type() == "application/json"):
                self.send_error(403)
                return
            self.connection.settimeout(5)
            try:
                length = bounded(int(self.headers.get("Content-Length", "0")), 1, 32768)
                result = view(old, new, json.loads(self.rfile.read(length)))
                self.send(200, canonical(result))
            except (ValueError, RecursionError, OSError) as exc:
                self.send(400, canonical(dict(error=getattr(exc, "code", "input"), message=str(exc))))

    return HTTPServer(("127.0.0.1", bounded(port, 0, 65535)), Handler)


def serve(old, new, port):
    with server(old, new, port) as http:
        print(f"http://127.0.0.1:{http.server_port}/", flush=True)
        http.serve_forever()
