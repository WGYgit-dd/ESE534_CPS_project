"""Web backend for the digital-twin console.

Telemetry is pushed to the browser with Server-Sent Events and commands come
back as plain POSTs.  SSE rather than WebSockets on purpose: the data flow is
one-way and high-frequency, SSE reconnects by itself, and it needs no
dependency beyond Starlette.

The simulation step is CPU-bound (it solves a MILP), so it runs in a worker
thread and the event loop stays free to serve the stream.

    python -m microgrid_cps.server        # then open http://127.0.0.1:8000
"""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from .config import Config
from .control import NAMES as CONTROLLERS
from .events import CATALOG
from .forecast import NAMES as FORECASTERS
from .simulator import Simulation, StackSpec, default_specs

WEB_DIR = Path(__file__).resolve().parents[1] / "web"


class Runner:
    """Owns the simulation and fans telemetry out to connected browsers."""

    def __init__(self, cfg: Config | None = None):
        self.cfg = cfg or Config()
        self.simulation = Simulation(self.cfg)
        self.subscribers: set[asyncio.Queue] = set()
        self.playing = False
        self.seconds_per_step = 1.0
        self.latest: dict | None = None

    async def loop(self) -> None:
        while True:
            if not self.playing or self.simulation.finished:
                await asyncio.sleep(0.05)
                continue
            started = asyncio.get_running_loop().time()
            await self.advance()
            elapsed = asyncio.get_running_loop().time() - started
            await asyncio.sleep(max(self.seconds_per_step - elapsed, 0.0))

    async def advance(self) -> dict:
        payload = await asyncio.to_thread(self.simulation.step)
        self.latest = payload
        self.broadcast({"type": "telemetry", "payload": payload})
        return payload

    def broadcast(self, message: dict) -> None:
        for queue in list(self.subscribers):
            if queue.qsize() < 32:  # drop for a browser that fell behind
                queue.put_nowait(message)

    def snapshot(self) -> dict:
        return {
            "type": "state",
            "payload": {
                "playing": self.playing,
                "seconds_per_step": self.seconds_per_step,
                "t": self.simulation.t,
                "finished": self.simulation.finished,
                "stacks": [asdict(s) for s in self.simulation.specs],
                "events": [
                    {"name": n, "label": label, "family": family, "defaults": defaults}
                    for n, (family, label, defaults) in CATALOG.items()
                ],
                "forecasters": list(FORECASTERS),
                "controllers": list(CONTROLLERS),
                "config": self.cfg.to_dict(),
            },
        }

    def reconfigure(self, forecaster: str | None, controller: str | None, safety: bool | None) -> None:
        """Rebuild the studied stack; the baseline is left alone for comparison."""
        if forecaster:
            self.cfg.control.forecaster = forecaster
        if controller:
            self.cfg.control.controller = controller
        if safety is not None:
            self.cfg.control.safety_filter = safety
        self.simulation.specs = default_specs(self.cfg)
        self.simulation.reset(keep_events=True)


runner = Runner()


async def index(request: Request) -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


async def stream(request: Request) -> StreamingResponse:
    queue: asyncio.Queue = asyncio.Queue()
    runner.subscribers.add(queue)
    queue.put_nowait(runner.snapshot())
    if runner.latest:
        queue.put_nowait({"type": "telemetry", "payload": runner.latest})

    async def events():
        try:
            while True:
                try:
                    message = await asyncio.wait_for(queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"  # stop proxies from closing the stream
                    continue
                yield f"data: {json.dumps(message)}\n\n"
        finally:
            runner.subscribers.discard(queue)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def command(request: Request) -> JSONResponse:
    body = await request.json()
    action = body.get("action")

    if action == "play":
        runner.playing = True
    elif action == "pause":
        runner.playing = False
    elif action == "step":
        runner.playing = False
        await runner.advance()
    elif action == "speed":
        runner.seconds_per_step = max(float(body["seconds_per_step"]), 0.05)
    elif action == "reset":
        runner.playing = False
        runner.simulation.reset(keep_events=bool(body.get("keep_events")))
        runner.latest = None
    elif action == "configure":
        runner.reconfigure(body.get("forecaster"), body.get("controller"), body.get("safety_filter"))
    else:
        return JSONResponse({"error": f"unknown action {action!r}"}, status_code=400)

    runner.broadcast(runner.snapshot())
    return JSONResponse({"ok": True})


async def inject(request: Request) -> JSONResponse:
    body = await request.json()
    name = body.pop("name", None)
    if name not in CATALOG:
        return JSONResponse({"error": f"unknown event {name!r}"}, status_code=400)
    at = body.pop("at", None)
    event = runner.simulation.inject(name, at=at, **body)
    runner.broadcast(
        {
            "type": "event",
            "payload": {"name": event.name, "label": CATALOG[name][1], "start": event.start,
                        "duration": event.duration, "family": event.family},
        }
    )
    return JSONResponse({"ok": True, "start": event.start, "duration": event.duration})


async def clear_events(request: Request) -> JSONResponse:
    runner.simulation.events.clear()
    runner.broadcast(runner.snapshot())
    return JSONResponse({"ok": True})


@asynccontextmanager
async def lifespan(app: Starlette):
    """Drive the simulation for as long as the server is up."""
    task = asyncio.create_task(runner.loop())
    try:
        yield
    finally:
        task.cancel()


def create_app(cfg: Config | None = None) -> Starlette:
    if cfg is not None:
        globals()["runner"] = Runner(cfg)
    return Starlette(
        routes=[
            Route("/", index),
            Route("/api/stream", stream),
            Route("/api/command", command, methods=["POST"]),
            Route("/api/event", inject, methods=["POST"]),
            Route("/api/events/clear", clear_events, methods=["POST"]),
            Mount("/static", StaticFiles(directory=WEB_DIR), name="static"),
        ],
        lifespan=lifespan,
    )


app = create_app()


def main() -> None:
    import argparse

    import uvicorn

    parser = argparse.ArgumentParser(description="Islanded microgrid CPS console")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--config", type=Path, default=None, help="JSON config overrides")
    args = parser.parse_args()

    globals()["runner"] = Runner(Config.load(args.config))
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
