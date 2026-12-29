"""A small read-only HTTP service over one file. Needs the [serve] extra."""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from pathlib import Path

from .estimate import Settings
from .report import as_dict, page, prometheus
from .segments import by_segment
from .table import Events, InputError

log = logging.getLogger("latelabels")


class Latest:
    """Recomputes when the file changes. A bad new file keeps the last good answer."""

    def __init__(self, path: Path, load: Callable[[Path], tuple[Events, int]], settings: Settings):
        self.path, self.load, self.settings = path, load, settings
        self.lock = threading.Lock()
        self.stamp: tuple[int, int] | None = None
        self.results: dict = {}
        self.error: str | None = None

    def get(self) -> dict:
        with self.lock:
            try:
                info = self.path.stat()
                stamp = (info.st_mtime_ns, info.st_size)
                if stamp != self.stamp:
                    self.stamp = stamp
                    events, as_of = self.load(self.path)
                    self.results = by_segment(events, as_of, self.settings)
                    self.error = None
            except (InputError, OSError, ValueError) as error:
                self.error = str(error)
                log.warning("could not use %s: %s", self.path, error)
            return self.results


def create_app(latest: Latest):
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import HTMLResponse, PlainTextResponse
    except ImportError as e:
        raise InputError("this needs: pip install 'late-labels[serve]'") from e

    app = FastAPI(title="late-labels", docs_url="/docs", redoc_url=None)

    def results() -> dict:
        found = latest.get()
        if not found:
            raise HTTPException(503, latest.error or "no data yet")
        return found

    @app.get("/health")
    def health() -> dict:
        latest.get()
        if latest.error:
            raise HTTPException(503, latest.error)
        return {"status": "ok"}

    @app.get("/estimate")
    def get_estimate(segment: str | None = None) -> dict:
        found = results()
        if segment is None:
            return {name: as_dict(r) for name, r in found.items()}
        if segment not in found:
            raise HTTPException(404, "no such segment")
        return as_dict(found[segment])

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        stale = int(latest.get() is not None and latest.error is not None)
        head = "# HELP late_labels_stale 1 if the newest file could not be used\n"
        head += f"# TYPE late_labels_stale gauge\nlate_labels_stale {stale}\n"
        return head + (prometheus(latest.results) if latest.results else "")

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        return page(results())

    return app
