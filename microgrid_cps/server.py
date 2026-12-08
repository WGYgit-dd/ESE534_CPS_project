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
import csv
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
REPLAY_DIR = Path(__file__).resolve().parents[1] / "results" / "rye_closed_loop"
REPLAY_METHODS = {
    "rule": ("Rule-based", "rule_hourly.csv"),
    "mpc_copula": ("MPC + Copula", "mpc_copula_hourly.csv"),
    "mpc_copula_safety": ("MPC + Copula + Safety", "mpc_copula_safety_hourly.csv"),
    "mpc_diffusion": ("MPC + Diffusion", "mpc_diffusion_hourly.csv"),
    "mpc_diffusion_safety": ("MPC + Diffusion + Safety", "mpc_diffusion_safety_hourly.csv"),
}

# The console's forecaster budget, deliberately smaller than the evaluation's
# (Config defaults: 60 samples, full 100-step chain).  The convergence sweep in
# scripts/diagnose_diffusion_rye.py shows CRPS within ~2% at 20 samples / 50
# steps, and each step is ~6x cheaper, which keeps the animation fluid.
DEMO_ENSEMBLE = 20
DEMO_DENOISE_STEPS = 50
DEMO_FORECASTER = "diffusion"


class Runner:
    """Owns the simulation and fans telemetry out to connected browsers."""

    def __init__(self, cfg: Config | None = None, ensemble: int = DEMO_ENSEMBLE,
                 denoise_steps: int | None = DEMO_DENOISE_STEPS):
        self.cfg = cfg or Config()
        if cfg is None:
            # The interactive demo must visibly exercise the learned forecaster;
            # the general-purpose Config default remains the copula baseline.
            self.cfg.control.forecaster = DEMO_FORECASTER
        self.cfg.control.ensemble_size = ensemble
        self.cfg.control.denoise_steps = denoise_steps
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


async def rye_replay_page(request: Request) -> FileResponse:
    return FileResponse(WEB_DIR / "rye_replay.html")


async def rye_replay_data(request: Request) -> JSONResponse:
    method = request.query_params.get("method", "mpc_diffusion_safety")
    if method not in REPLAY_METHODS:
        return JSONResponse({"error": "unknown replay method"}, status_code=404)
    label, filename = REPLAY_METHODS[method]
    path = REPLAY_DIR / filename
    if not path.is_file():
        return JSONResponse({"error": f"replay log not found: {filename}"}, status_code=404)
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    event_path = REPLAY_DIR / "selected_event.json"
    event = json.loads(event_path.read_text()) if event_path.is_file() else {}
    return JSONResponse({"method": method, "label": label, "event": event, "rows": rows})


async def save_rye_replay_video(request: Request) -> JSONResponse:
    method = request.path_params["method"]
    if method not in REPLAY_METHODS:
        return JSONResponse({"error": "unknown replay method"}, status_code=404)
    content_type = request.headers.get("content-type", "")
    if not content_type.startswith("video/webm"):
        return JSONResponse({"error": "expected a WebM video"}, status_code=415)
    video = await request.body()
    if not video or len(video) > 100_000_000:
        return JSONResponse({"error": "video must be between 1 byte and 100 MB"}, status_code=413)
    REPLAY_DIR.mkdir(parents=True, exist_ok=True)
    destination = REPLAY_DIR / f"replay_{method}.webm"
    destination.write_bytes(video)
    return JSONResponse({"saved": str(destination), "bytes": len(video)})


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
            Route("/rye-replay", rye_replay_page),
            Route("/api/rye-replay", rye_replay_data),
            Route("/api/rye-replay/video/{method:str}", save_rye_replay_video, methods=["POST"]),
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
    parser.add_argument("--ensemble", type=int, default=DEMO_ENSEMBLE,
                        help=f"forecast samples per step (evaluation uses 60; default {DEMO_ENSEMBLE})")
    parser.add_argument("--denoise-steps", type=int, default=DEMO_DENOISE_STEPS,
                        help=f"diffusion sampling steps (evaluation uses all 100; default {DEMO_DENOISE_STEPS})")
    args = parser.parse_args()

    cfg = Config.load(args.config)
    if args.config is None:
        cfg.control.forecaster = DEMO_FORECASTER
    globals()["runner"] = Runner(cfg, args.ensemble, args.denoise_steps)
    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
