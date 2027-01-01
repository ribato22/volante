from __future__ import annotations

import contextlib
import http.server
import inspect
import json
import threading
from collections.abc import Callable, Iterator
from types import SimpleNamespace
from typing import Any

import pytest


@pytest.fixture
def wire_server() -> Iterator[Callable[..., SimpleNamespace]]:
    """Serve ``reply(body) -> (status, payload)`` on localhost and record every body.

    The other provider tests swap the SDK client for a fake that accepts any keyword,
    so they cannot notice an SDK or API that stops accepting one. These go through the
    real SDK. A ``str`` payload is sent as server-sent events, a generator of them as it
    yields, anything else as JSON.
    """
    servers: list[http.server.ThreadingHTTPServer] = []

    def start(reply: Callable[[dict[str, Any]], tuple[int, Any]]) -> SimpleNamespace:
        bodies: list[dict[str, Any]] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                bodies.append(body)
                status, payload = reply(body)
                if inspect.isgenerator(payload):
                    self.send_response(status)
                    self.send_header("content-type", "text/event-stream")
                    self.end_headers()  # no length: HTTP/1.0 ends the body by closing
                    with contextlib.suppress(ConnectionError):  # the client gave up first
                        for event in payload:
                            self.wfile.write(event.encode())
                    return
                sse = isinstance(payload, str)
                data = (payload if sse else json.dumps(payload)).encode()
                self.send_response(status)
                self.send_header("content-type", "text/event-stream" if sse else "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return SimpleNamespace(url=f"http://127.0.0.1:{server.server_port}", bodies=bodies)

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()
