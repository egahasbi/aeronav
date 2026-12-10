from __future__ import annotations

import asyncio
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from app.config import settings
from app.perception import (
    PerceptionPipeline,
    decode_yolov8_outputs,
    letterbox_square,
    project_detections_to_grid,
    resize_capped,
)
from app.schemas import DetectionBox


def test_opencv_contour_detects_obstacles_on_all_three_sample_scenes() -> None:
    pipeline = PerceptionPipeline(
        yolo_model_path=settings.yolo_model_path,
        assets_dir=settings.assets_dir,
    )
    samples = pipeline.list_samples()
    assert len(samples) == 3

    for sample in samples:
        img, title = pipeline.load_sample_image(sample["id"])
        res = asyncio.run(
            pipeline.detect(
                image_bgr=img,
                mode="opencv_contour",
                source_name=title,
                grid_width=50,
                grid_height=50,
                protected_cells={(4, 4), (45, 45)},
            )
        )
        assert res.model_available is True
        assert len(res.detections) >= 3
        assert len(res.projected_cells) > 20
        assert res.inference_ms >= 0.0
        assert len(res.annotated_image_base64) > 100
        # Protected cells must never be overwritten.
        coords = {(c.x, c.y) for c in res.projected_cells}
        assert (4, 4) not in coords
        assert (45, 45) not in coords


def test_missing_yolo_model_returns_graceful_status(tmp_path: Path) -> None:
    missing_onnx = tmp_path / "missing_yolov8n.onnx"
    pipeline = PerceptionPipeline(yolo_model_path=missing_onnx, assets_dir=settings.assets_dir)
    assert pipeline.is_yolo_available() is False

    img, title = pipeline.load_sample_image("warehouse_corridor")
    res = asyncio.run(
        pipeline.detect(
            image_bgr=img,
            mode="yolo_onnx",
            source_name=title,
            grid_width=50,
            grid_height=50,
            protected_cells=set(),
        )
    )
    assert res.model_available is False
    assert res.detections == []
    assert "fetch_model.py" in res.note


def test_yolov8_tensor_decoder_and_letterbox() -> None:
    dummy_img = np.zeros((360, 480, 3), dtype=np.uint8)
    padded, scale, pad_x, pad_y = letterbox_square(dummy_img, 320)
    assert padded.shape == (320, 320, 3)
    assert scale == pytest.approx(320.0 / 480.0)
    assert pad_x == 0 and pad_y == 40

    # Build a synthetic YOLOv8 output tensor (1, 84, 3): two overlapping car boxes + one low score.
    raw = np.zeros((1, 84, 3), dtype=np.float32)
    # Anchor 0: car (class 2) at center (160, 160), size (80, 60), score 0.91.
    raw[0, 0:4, 0] = [160.0, 160.0, 80.0, 60.0]
    raw[0, 4 + 2, 0] = 0.91
    # Anchor 1: overlapping car (suppressed by NMS), score 0.72.
    raw[0, 0:4, 1] = [162.0, 162.0, 80.0, 60.0]
    raw[0, 4 + 2, 1] = 0.72
    # Anchor 2: below confidence threshold.
    raw[0, 0:4, 2] = [50.0, 50.0, 20.0, 20.0]
    raw[0, 4 + 0, 2] = 0.08

    boxes = decode_yolov8_outputs(
        raw, orig_w=480, orig_h=360, scale=scale, pad_x=pad_x, pad_y=pad_y
    )
    assert len(boxes) == 1
    assert boxes[0].label == "car"
    assert boxes[0].confidence == pytest.approx(0.91, abs=1e-3)
    assert 0 <= boxes[0].x1 < boxes[0].x2 <= 480
    assert 0 <= boxes[0].y1 < boxes[0].y2 <= 360


def test_resize_cap_and_invalid_image_rejection() -> None:
    huge = np.zeros((1200, 1600, 3), dtype=np.uint8)
    capped = resize_capped(huge, max_dim=640)
    assert max(capped.shape[:2]) == 640
    assert capped.shape[:2] == (480, 640)

    pipeline = PerceptionPipeline(settings.yolo_model_path, settings.assets_dir)
    with pytest.raises(ValueError):
        pipeline.decode_uploaded_bytes(b"not-a-valid-image-payload")

    cells = project_detections_to_grid(
        [DetectionBox(x1=100, y1=100, x2=200, y2=200, label="box", confidence=0.9, area_ratio=0.1)],
        image_width=400,
        image_height=400,
        grid_width=40,
        grid_height=40,
        protected_cells={(12, 20)},
    )
    assert len(cells) > 0
    assert all((c.x, c.y) != (12, 20) for c in cells)


def test_yolov8_border_box_clipping_and_corrupt_onnx_graceful_fallback(tmp_path: Path) -> None:
    # Box centered near left edge so x1_raw = -20, x2_raw = +30 -> clipped width must be 30, not 50.
    raw = np.zeros((1, 84, 1), dtype=np.float32)
    raw[0, 0:4, 0] = [5.0, 100.0, 50.0, 40.0]
    raw[0, 4 + 0, 0] = 0.88
    boxes = decode_yolov8_outputs(raw, orig_w=320, orig_h=320, scale=1.0, pad_x=0, pad_y=0)
    assert len(boxes) == 1
    assert boxes[0].x1 == 0
    assert boxes[0].x2 == 30

    # Corrupt ONNX file must degrade gracefully instead of raising cv2.error.
    corrupt_onnx = tmp_path / "corrupt.onnx"
    corrupt_onnx.write_bytes(b"not-a-valid-onnx-protobuf-graph")
    pipeline = PerceptionPipeline(yolo_model_path=corrupt_onnx, assets_dir=settings.assets_dir)
    img, title = pipeline.load_sample_image("warehouse_corridor")
    res = asyncio.run(
        pipeline.detect(
            image_bgr=img,
            mode="yolo_onnx",
            source_name=title,
            grid_width=50,
            grid_height=50,
            protected_cells=set(),
        )
    )
    assert res.model_available is False
    assert res.detections == []
    assert "Failed to execute" in res.note


def test_perception_semaphore_blocks_concurrent_execution_after_cancel() -> None:
    pipeline = PerceptionPipeline(settings.yolo_model_path, settings.assets_dir)
    img, title = pipeline.load_sample_image("warehouse_corridor")

    active = 0
    max_active = 0
    guard = threading.Lock()
    orig_locked = pipeline._run_detection_locked

    def slow_locked(*args: Any, **kwargs: Any) -> Any:
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.12)
            return orig_locked(*args, **kwargs)
        finally:
            with guard:
                active -= 1

    pipeline._run_detection_locked = slow_locked  # type: ignore[method-assign]

    async def _run() -> None:
        t1 = asyncio.create_task(
            pipeline.detect(img, "opencv_contour", title, 50, 50, set())
        )
        await asyncio.sleep(0.03)
        t2 = asyncio.create_task(
            pipeline.detect(img, "opencv_contour", title, 50, 50, set())
        )
        await asyncio.sleep(0.01)
        t1.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t1
        res2 = await t2
        assert res2.model_available is True
        assert len(res2.detections) >= 1

        # Verify subsequent calls still acquire the semaphore cleanly after cancellation.
        res3 = await pipeline.detect(img, "opencv_contour", title, 50, 50, set())
        assert res3.model_available is True

    asyncio.run(_run())
    assert max_active == 1
