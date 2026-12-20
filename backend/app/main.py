from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app import arm
from app.config import settings
from app.perception import SAMPLE_SCENES, PerceptionPipeline
from app.schemas import (
    ArmPlanRequest,
    ArmPlanResponse,
    HealthResponse,
    InjectObstaclesRequest,
    MissionConfigUpdate,
    ObstacleBatchRequest,
    PerceptionDetectResponse,
    PerceptionMode,
    PerceptionSampleInfo,
    PerceptionSamplesResponse,
    SimulationSnapshot,
    WaypointsUpdateRequest,
)
from app.simulator import MissionSimulator


class ConnectionManager:
    """Broadcasts simulation telemetry snapshots to connected WebSocket clients."""

    def __init__(self) -> None:
        self._connections: set[WebSocket] = set()

    async def connect(self, websocket: WebSocket) -> None:
        await websocket.accept()
        self._connections.add(websocket)

    def disconnect(self, websocket: WebSocket) -> None:
        self._connections.discard(websocket)

    async def broadcast_json(self, payload: dict[str, Any]) -> None:
        stale: list[WebSocket] = []
        for ws in list(self._connections):
            try:
                await asyncio.wait_for(ws.send_json(payload), timeout=1.0)
            except Exception:
                stale.append(ws)
        for ws in stale:
            self.disconnect(ws)


simulator = MissionSimulator()
perception = PerceptionPipeline(
    yolo_model_path=settings.yolo_model_path,
    assets_dir=settings.assets_dir,
    max_dim=settings.perception_max_dim,
    yolo_input_size=settings.yolo_input_size,
    opencv_num_threads=settings.opencv_num_threads,
)
ws_manager = ConnectionManager()


def _current_rss_mb() -> float | None:
    """Return current process RSS in MB on Linux (/proc) without requiring psutil."""
    proc_status = Path("/proc/self/status")
    if proc_status.is_file():
        try:
            for line in proc_status.read_text(encoding="ascii", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    kb = float(line.split()[1])
                    return round(kb / 1024.0, 2)
        except Exception:
            pass
    try:
        import psutil

        rss_bytes = psutil.Process().memory_info().rss
        return round(float(rss_bytes) / (1024.0 * 1024.0), 2)
    except Exception:
        return None


async def _simulation_loop() -> None:
    while True:
        await asyncio.sleep(settings.sim_dt_sec)
        if simulator.flight_state == "RUNNING":
            snap = simulator.step(force_step=False)
            await ws_manager.broadcast_json(snap.model_dump(mode="json"))


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    task = asyncio.create_task(_simulation_loop())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task


app = FastAPI(
    title="AeroNav Ground Control API",
    version="1.0.0",
    description=(
        "GPS-Denied Autonomous Aerial Navigation, 2D A* Dynamic Obstacle Avoidance, "
        "EKF Localisation, OpenCV/YOLO Perception, and MAVLink v2 Backend"
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        yolo_model_available=perception.is_yolo_available(),
        sim_tick=simulator.tick,
        flight_state=simulator.flight_state,
        rss_mb=_current_rss_mb(),
        planner_backend=simulator.planner.backend,
        arm_planner_available=arm.ARM_AVAILABLE,
    )


@app.get("/api/mission/state", response_model=SimulationSnapshot)
async def get_mission_state() -> SimulationSnapshot:
    return simulator.snapshot()


@app.post("/api/mission/start", response_model=SimulationSnapshot)
async def start_mission() -> SimulationSnapshot:
    snap = simulator.start()
    await ws_manager.broadcast_json(snap.model_dump(mode="json"))
    return snap


@app.post("/api/mission/pause", response_model=SimulationSnapshot)
async def pause_mission() -> SimulationSnapshot:
    snap = simulator.pause()
    await ws_manager.broadcast_json(snap.model_dump(mode="json"))
    return snap


@app.post("/api/mission/step", response_model=SimulationSnapshot)
async def step_mission() -> SimulationSnapshot:
    snap = simulator.step(force_step=True)
    await ws_manager.broadcast_json(snap.model_dump(mode="json"))
    return snap


@app.post("/api/mission/reset", response_model=SimulationSnapshot)
async def reset_mission(keep_obstacles: bool = True) -> SimulationSnapshot:
    snap = simulator.reset(keep_obstacles=keep_obstacles)
    await ws_manager.broadcast_json(snap.model_dump(mode="json"))
    return snap


@app.patch("/api/mission/config", response_model=SimulationSnapshot)
async def patch_mission_config(payload: MissionConfigUpdate) -> SimulationSnapshot:
    snap = simulator.update_config(payload)
    await ws_manager.broadcast_json(snap.model_dump(mode="json"))
    return snap


@app.post("/api/mission/obstacles", response_model=SimulationSnapshot)
async def update_obstacles(payload: ObstacleBatchRequest) -> SimulationSnapshot:
    cells = [(c.x, c.y) for c in payload.cells]
    snap = simulator.update_obstacles(cells, occupied=payload.occupied, source_label="operator")
    await ws_manager.broadcast_json(snap.model_dump(mode="json"))
    return snap


@app.delete("/api/mission/obstacles", response_model=SimulationSnapshot)
async def clear_obstacles() -> SimulationSnapshot:
    snap = simulator.clear_all_obstacles()
    await ws_manager.broadcast_json(snap.model_dump(mode="json"))
    return snap


@app.post("/api/mission/waypoints", response_model=SimulationSnapshot)
async def update_waypoints(payload: WaypointsUpdateRequest) -> SimulationSnapshot:
    start = (payload.start.x, payload.start.y) if payload.start else None
    goal = (payload.goal.x, payload.goal.y) if payload.goal else None
    snap = simulator.update_waypoints(start=start, goal=goal)
    await ws_manager.broadcast_json(snap.model_dump(mode="json"))
    return snap


_arm_lock = asyncio.Semaphore(1)  # one CPU-bound arm plan at a time on the 1-core container


def _require_arm() -> None:
    if not arm.ARM_AVAILABLE:
        raise HTTPException(status_code=503, detail=arm.UNAVAILABLE_MESSAGE)


@app.get("/api/arm/demo-scene", response_model=ArmPlanRequest)
async def arm_demo_scene(seed: int = Query(default=0, ge=0, le=2**32 - 1)) -> ArmPlanRequest:
    _require_arm()
    async with _arm_lock:
        return await asyncio.to_thread(arm.generate_demo_scene, seed)


@app.post("/api/arm/plan", response_model=ArmPlanResponse)
async def arm_plan(payload: ArmPlanRequest) -> ArmPlanResponse:
    _require_arm()
    try:
        scene = arm.build_scene(payload)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    async with _arm_lock:
        return await asyncio.to_thread(arm.plan_arm, payload, scene)


@app.get("/api/mission/qgc-plan")
async def export_qgc_plan() -> Response:
    plan_dict = simulator.export_qgc_plan()
    body = json.dumps(plan_dict, indent=2)
    return Response(
        content=body,
        media_type="application/json",
        headers={"Content-Disposition": 'attachment; filename="aeronav_mission.plan"'},
    )


@app.get("/api/perception/samples", response_model=PerceptionSamplesResponse)
async def get_perception_samples() -> PerceptionSamplesResponse:
    raw_samples = perception.list_samples()
    return PerceptionSamplesResponse(
        samples=[PerceptionSampleInfo(**s) for s in raw_samples],
        yolo_model_available=perception.is_yolo_available(),
        yolo_model_path=str(perception.yolo_model_path),
        max_upload_bytes=settings.max_upload_bytes,
    )


@app.get("/api/perception/sample-image/{sample_id}")
async def get_sample_image(sample_id: str) -> Response:
    for sample in SAMPLE_SCENES:
        if sample.id == sample_id:
            path = settings.assets_dir / sample.filename
            if not path.is_file():
                raise HTTPException(status_code=404, detail="Sample image not found on disk")
            return FileResponse(path, media_type="image/png")
    raise HTTPException(status_code=404, detail=f"Unknown sample id '{sample_id}'")


@app.post("/api/perception/detect", response_model=PerceptionDetectResponse)
async def detect_perception(
    mode: PerceptionMode = Form("opencv_contour"),
    sample_id: str | None = Form(None),
    file: UploadFile | None = File(None),
) -> PerceptionDetectResponse:
    if file is None and not sample_id:
        raise HTTPException(
            status_code=400, detail="Provide either an image file upload or a sample_id"
        )

    if file is not None:
        raw_bytes = await file.read(settings.max_upload_bytes + 1)
        if len(raw_bytes) > settings.max_upload_bytes:
            max_mb = settings.max_upload_bytes // (1024 * 1024)
            raise HTTPException(
                status_code=413,
                detail=f"Image exceeds maximum allowed size of {max_mb} MB",
            )
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        try:
            image_bgr = perception.decode_uploaded_bytes(raw_bytes)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        source_name = file.filename or "uploaded_frame"
    else:
        assert sample_id is not None
        try:
            image_bgr, source_name = perception.load_sample_image(sample_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    return await perception.detect(
        image_bgr=image_bgr,
        mode=mode,
        source_name=source_name,
        grid_width=simulator.planner.width,
        grid_height=simulator.planner.height,
        protected_cells=simulator.protected_cells(),
    )


@app.post("/api/perception/inject", response_model=SimulationSnapshot)
async def inject_perception_obstacles(payload: InjectObstaclesRequest) -> SimulationSnapshot:
    cells = [(c.x, c.y) for c in payload.cells]
    snap = simulator.update_obstacles(
        cells, occupied=True, source_label=payload.source_label
    )
    await ws_manager.broadcast_json(snap.model_dump(mode="json"))
    return snap


@app.websocket("/ws/telemetry")
async def ws_telemetry(websocket: WebSocket) -> None:
    await ws_manager.connect(websocket)
    try:
        await websocket.send_json(simulator.snapshot().model_dump(mode="json"))
        while True:
            raw = await websocket.receive_text()
            if raw == "ping":
                await websocket.send_text("pong")
    except WebSocketDisconnect:
        ws_manager.disconnect(websocket)
    except Exception:
        ws_manager.disconnect(websocket)


# Serve production Vite build directly from FastAPI when dist/ exists.
if settings.frontend_dist_dir.is_dir():
    assets_path = settings.frontend_dist_dir / "assets"
    if assets_path.is_dir():
        app.mount("/assets", StaticFiles(directory=str(assets_path)), name="frontend-assets")

    @app.get("/", include_in_schema=False)
    async def serve_spa_root() -> Response:
        index_file = settings.frontend_dist_dir / "index.html"
        if index_file.is_file():
            return FileResponse(index_file)
        return JSONResponse({"status": "ok", "message": "Frontend dist/index.html not built yet"})

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa_fallback(full_path: str) -> Response:
        if full_path.startswith(("api/", "ws/", "health", "docs", "openapi.json")):
            raise HTTPException(status_code=404, detail="Endpoint not found")
        candidate = (settings.frontend_dist_dir / full_path).resolve()
        dist_root = settings.frontend_dist_dir.resolve()
        if candidate.is_file() and candidate.is_relative_to(dist_root):
            return FileResponse(candidate)
        index_file = dist_root / "index.html"
        if index_file.is_file():
            return FileResponse(index_file)
        raise HTTPException(status_code=404, detail="Not found")
