"""A local web page for labelling gym photos.

It listens on this computer only and answers only requests addressed to 127.0.0.1 or
localhost, so other sites open in the browser cannot reach it through a rebound domain name.
"""

from __future__ import annotations

import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from flashbeta.errors import FlashbetaError
from flashbeta.gym import labels

MAX_BODY = 4 * 1024 * 1024
CONTENT_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}


class LabelServer(ThreadingHTTPServer):
    """Serves the labelling page, the photos in one folder, and their label files."""

    daemon_threads = True

    def __init__(self, folder: Path, port: int = 0) -> None:
        self.photos = {photo.name: photo for photo in labels.photos_in(folder)}
        self.page = resources.files("flashbeta.gym").joinpath("labeller.html").read_bytes()
        super().__init__(("127.0.0.1", port), _Handler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/"


class _Handler(BaseHTTPRequestHandler):
    server: LabelServer

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        """Keep the terminal quiet."""

    def _host_allowed(self) -> bool:
        port = self.server.server_address[1]
        return self.headers.get("Host", "") in (f"127.0.0.1:{port}", f"localhost:{port}")

    def _send(self, status: HTTPStatus, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: HTTPStatus, payload: Any) -> None:
        self._send(status, json.dumps(payload).encode(), "application/json")

    def _route(self) -> tuple[str, Path | None]:
        """The route name and, for photo and label routes, the photo it names."""
        path = urlsplit(self.path).path
        kind, _, name = path.lstrip("/").partition("/")
        return kind, self.server.photos.get(unquote(name))

    def _listing(self) -> list[dict]:
        rows = []
        for name, photo in self.server.photos.items():
            path = labels.label_path(photo)
            state = labels.progress(labels.load(path)) if path.exists() else None
            rows.append({"name": name, "progress": state})
        return rows

    def do_GET(self) -> None:
        if not self._host_allowed():
            self._json(HTTPStatus.FORBIDDEN, {"error": "Open the page at 127.0.0.1."})
            return
        kind, photo = self._route()
        if urlsplit(self.path).path == "/":
            self._send(HTTPStatus.OK, self.server.page, "text/html; charset=utf-8")
        elif kind == "api" and urlsplit(self.path).path == "/api/photos":
            self._json(HTTPStatus.OK, self._listing())
        elif kind == "photo" and photo is not None:
            content_type = CONTENT_TYPES[photo.suffix.lower()]
            self._send(HTTPStatus.OK, photo.read_bytes(), content_type)
        elif kind == "labels" and photo is not None and labels.label_path(photo).exists():
            self._json(HTTPStatus.OK, labels.load(labels.label_path(photo)))
        else:
            self._json(HTTPStatus.NOT_FOUND, {"error": "Not found."})

    def do_PUT(self) -> None:
        kind, photo = self._route()
        length = int(self.headers.get("Content-Length") or 0)
        if not self._host_allowed():
            self._json(HTTPStatus.FORBIDDEN, {"error": "Open the page at 127.0.0.1."})
        elif kind != "labels" or photo is None:
            self._json(HTTPStatus.NOT_FOUND, {"error": "Not found."})
        elif not 0 < length <= MAX_BODY:
            self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "The label is too large."})
        else:
            self._save(photo, self.rfile.read(length))

    def _save(self, photo: Path, body: bytes) -> None:
        try:
            label = labels.validate(json.loads(body), photo.name)
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._json(HTTPStatus.BAD_REQUEST, {"error": "Label not saved: not valid JSON."})
            return
        except FlashbetaError as error:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
            return
        labels.save(labels.label_path(photo), label)
        self._json(HTTPStatus.OK, labels.progress(label))
