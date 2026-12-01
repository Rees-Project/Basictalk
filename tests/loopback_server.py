"""A loopback HTTP server for offline tests of the OpenAI-style adapters.

It listens on 127.0.0.1 only. It replays queued replies in order. The last
reply repeats. It records each request: method, path, lower-case headers and
the JSON body. No test uses a real vendor or a real local server with this.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

WAIT_LIMIT_S = 20.0


@dataclass
class Reply:
    """One scripted reply.

    ``events`` None sends ``body`` as a JSON reply with ``status``. A list of
    (name, data) sends a server-sent stream. A name of None sends a data line
    only. ``hold`` makes the server wait after the events, with the end chunk
    not yet sent. ``delay_s`` waits before the headers.
    """

    status: int = 200
    body: bytes = b""
    events: list[tuple[str | None, dict[str, Any]]] | None = None
    delay_s: float = 0.0
    hold: threading.Event | None = None
    headers: dict[str, str] = field(default_factory=dict)  # extra response headers
    trickle_s: float = 0.0  # send a JSON body one byte at a time, waiting this long between bytes


@dataclass
class Request:
    method: str
    path: str
    headers: dict[str, str]
    body: Any = field(default=None)


class _QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):  # cancelled sockets are expected
        pass


class LoopbackServer:
    """Serve the replies on a random loopback port. Use as a context manager."""

    def __init__(self) -> None:
        self.replies: list[Reply] = [Reply()]
        self.requests: list[Request] = []
        self._lock = threading.Lock()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def do_GET(self):
                outer._serve(self, b"")

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                outer._serve(self, self.rfile.read(length))

        self._httpd = _QuietServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def __enter__(self) -> LoopbackServer:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    @property
    def count(self) -> int:
        return len(self.requests)

    @property
    def last(self) -> Request:
        return self.requests[-1]

    def _serve(self, handler: BaseHTTPRequestHandler, raw: bytes) -> None:
        body = json.loads(raw) if raw else None
        headers = {k.lower(): v for k, v in handler.headers.items()}
        with self._lock:
            self.requests.append(Request(handler.command, handler.path, headers, body))
            reply = self.replies[min(len(self.requests) - 1, len(self.replies) - 1)]
        if reply.delay_s:
            threading.Event().wait(reply.delay_s)
        try:
            _send(handler, reply)
        except OSError:  # the client closed the connection
            pass


def _send(handler: BaseHTTPRequestHandler, reply: Reply) -> None:
    if reply.events is None:
        handler.send_response(reply.status)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(reply.body)))
        for name, value in reply.headers.items():
            handler.send_header(name, value)
        handler.end_headers()
        if reply.trickle_s:
            for index in range(len(reply.body)):
                handler.wfile.write(reply.body[index:index + 1])
                handler.wfile.flush()
                threading.Event().wait(reply.trickle_s)
            return
        handler.wfile.write(reply.body)
        return
    handler.send_response(200)
    handler.send_header("Content-Type", "text/event-stream")
    handler.send_header("Transfer-Encoding", "chunked")
    handler.end_headers()
    for name, data in reply.events:
        text = json.dumps(data)
        frame = f"data: {text}\n\n" if name is None else f"event: {name}\ndata: {text}\n\n"
        _chunk(handler, frame)
    if any(name is None for name, _ in reply.events):
        _chunk(handler, "data: [DONE]\n\n")
    if reply.hold is not None:
        reply.hold.wait(WAIT_LIMIT_S)
    handler.wfile.write(b"0\r\n\r\n")
    handler.wfile.flush()


def _chunk(handler: BaseHTTPRequestHandler, text: str) -> None:
    data = text.encode("utf-8")
    handler.wfile.write(b"%x\r\n" % len(data) + data + b"\r\n")
    handler.wfile.flush()
