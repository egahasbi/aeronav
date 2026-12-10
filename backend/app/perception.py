from __future__ import annotations

import asyncio
import base64
import math
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt

from app.schemas import DetectionBox, GridCell, PerceptionDetectResponse, PerceptionMode

# Standard COCO-80 labels for YOLOv8 ONNX output decoding.
COCO_CLASSES: tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator",
    "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)


@dataclass(frozen=True)
class SampleSceneDef:
    id: str
    title: str
    description: str
    filename: str


SAMPLE_SCENES: tuple[SampleSceneDef, ...] = (
    SampleSceneDef(
        id="warehouse_corridor",
        title="Warehouse Rack Corridor",
        description="Synthetic top-down indoor aisle with pallet racks and staging crates.",
        filename="scene_warehouse_corridor.png",
    ),
    SampleSceneDef(
        id="urban_rooftop",
        title="Urban Rooftop Inspection",
        description="Synthetic oblique rooftop scene with HVAC units, parapet walls, and mast.",
        filename="scene_urban_rooftop.png",
    ),
    SampleSceneDef(
        id="forest_canopy",
        title="Wooded Clearing Obstacles",
        description="Synthetic aerial frame with clustered tree trunks and rocky outcrop zones.",
        filename="scene_forest_canopy.png",
    ),
)


def resize_capped(
    image_bgr: npt.NDArray[np.uint8], max_dim: int = 640
) -> npt.NDArray[np.uint8]:
    """Downscale image preserving aspect ratio so memory and CPU time stay bounded."""
    h, w = image_bgr.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return image_bgr
    scale = max_dim / float(largest)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return np.asarray(resized, dtype=np.uint8)


def letterbox_square(
    image_bgr: npt.NDArray[np.uint8], target_size: int
) -> tuple[npt.NDArray[np.uint8], float, int, int]:
    """Resize and pad image to a square input tensor for YOLOv8 ONNX inference."""
    h, w = image_bgr.shape[:2]
    scale = min(target_size / float(w), target_size / float(h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((target_size, target_size, 3), 114, dtype=np.uint8)
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas[pad_y : pad_y + new_h, pad_x : pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


def decode_yolov8_outputs(
    raw_output: npt.NDArray[np.float32],
    orig_w: int,
    orig_h: int,
    scale: float,
    pad_x: int,
    pad_y: int,
    conf_threshold: float = 0.25,
    nms_threshold: float = 0.45,
) -> list[DetectionBox]:
    """Decode YOLOv8 ONNX (1, 4+C, N) tensor into NMS-filtered pixel bounding boxes."""
    preds = np.squeeze(raw_output, axis=0)
    if preds.ndim != 2:
        return []
    # YOLOv8 exports [4 + num_classes, num_anchors]; transpose to row-major anchors when needed.
    if preds.shape[0] == len(COCO_CLASSES) + 4 or (
        preds.shape[1] != len(COCO_CLASSES) + 4 and preds.shape[0] < preds.shape[1]
    ):
        preds = preds.T

    num_cols = preds.shape[1]
    if num_cols < 5:
        return []

    boxes_xywh: list[list[int]] = []
    confidences: list[float] = []
    class_ids: list[int] = []

    class_scores = preds[:, 4:]
    best_class_ids = np.argmax(class_scores, axis=1)
    best_scores = class_scores[np.arange(preds.shape[0]), best_class_ids]
    keep_mask = best_scores >= conf_threshold

    filtered_preds = preds[keep_mask]
    filtered_scores = best_scores[keep_mask]
    filtered_classes = best_class_ids[keep_mask]

    for row, score, cls_id in zip(
        filtered_preds, filtered_scores, filtered_classes, strict=True
    ):
        cx, cy, bw, bh = float(row[0]), float(row[1]), float(row[2]), float(row[3])
        x1_raw = ((cx - bw * 0.5) - pad_x) / scale
        y1_raw = ((cy - bh * 0.5) - pad_y) / scale
        x2_raw = ((cx + bw * 0.5) - pad_x) / scale
        y2_raw = ((cy + bh * 0.5) - pad_y) / scale

        x1 = max(0, min(orig_w, int(round(x1_raw))))
        y1 = max(0, min(orig_h, int(round(y1_raw))))
        x2 = max(0, min(orig_w, int(round(x2_raw))))
        y2 = max(0, min(orig_h, int(round(y2_raw))))
        w_px = x2 - x1
        h_px = y2 - y1
        if w_px <= 0 or h_px <= 0:
            continue

        boxes_xywh.append([x1, y1, w_px, h_px])
        confidences.append(float(score))
        class_ids.append(int(cls_id))

    if not boxes_xywh:
        return []

    indices = cv2.dnn.NMSBoxes(boxes_xywh, confidences, conf_threshold, nms_threshold)
    if len(indices) == 0:
        return []

    flat_indices = np.asarray(indices).reshape(-1).tolist()
    img_area = float(max(orig_w * orig_h, 1))
    detections: list[DetectionBox] = []
    for idx in flat_indices:
        x1, y1, bw, bh = boxes_xywh[idx]
        x2 = int(min(orig_w, x1 + bw))
        y2 = int(min(orig_h, y1 + bh))
        cls_id = class_ids[idx]
        label = COCO_CLASSES[cls_id] if cls_id < len(COCO_CLASSES) else f"class_{cls_id}"
        detections.append(
            DetectionBox(
                x1=int(x1),
                y1=int(y1),
                x2=x2,
                y2=y2,
                label=label,
                confidence=round(confidences[idx], 3),
                area_ratio=round((bw * bh) / img_area, 4),
            )
        )
    detections.sort(key=lambda d: d.confidence, reverse=True)
    return detections


def detect_obstacles_opencv_contour(
    image_bgr: npt.NDArray[np.uint8],
) -> tuple[list[DetectionBox], npt.NDArray[np.uint8]]:
    """Classical OpenCV Canny + Lab contrast obstacle mask and bounding-box detector."""
    h, w = image_bgr.shape[:2]
    img_area = float(max(h * w, 1))

    blurred = cv2.GaussianBlur(image_bgr, (5, 5), 0)
    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)

    # Combine Canny structural edges with local deviation from background median color.
    median_luma = float(np.median(np.asarray(gray, dtype=np.float32)))
    low_t = int(max(30.0, 0.5 * median_luma))
    high_t = int(min(220.0, max(90.0, 1.4 * median_luma)))
    edges = cv2.Canny(gray, low_t, high_t)

    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_color = np.median(lab.reshape(-1, 3), axis=0)
    color_dist = np.linalg.norm(lab - bg_color, axis=2)
    dist_u8 = np.clip(color_dist * 2.5, 0, 255).astype(np.uint8)
    otsu_val, _ = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    effective_thresh = max(32.0, min(115.0, float(otsu_val)))
    salient_mask = (dist_u8 >= effective_thresh).astype(np.uint8) * 255

    # Clean isolated noise and close small interior gaps while preserving solid obstacle bodies.
    clean_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    combined_mask = cv2.morphologyEx(salient_mask, cv2.MORPH_OPEN, clean_kernel, iterations=1)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, clean_kernel, iterations=2)

    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = img_area * 0.008
    max_area = img_area * 0.45

    boxes_xywh: list[list[int]] = []
    scores: list[float] = []
    labels: list[str] = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area or area > max_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        rect_area = float(max(bw * bh, 1))
        fill_ratio = area / rect_area
        if fill_ratio < 0.32:
            continue

        # Require structural Canny edges around the candidate so soft shadows are rejected.
        roi_edges = edges[y : y + bh, x : x + bw]
        edge_density = float(np.count_nonzero(roi_edges)) / rect_area
        if edge_density < 0.015:
            continue
        confidence = min(0.97, max(0.45, 0.45 + 0.35 * fill_ratio + 1.5 * edge_density))

        aspect = bw / float(max(bh, 1))
        if aspect > 1.8 or aspect < 0.55:
            label = "barrier_structure"
        elif fill_ratio > 0.72:
            label = "solid_obstacle"
        else:
            label = "clutter_obstacle"

        boxes_xywh.append([x, y, bw, bh])
        scores.append(confidence)
        labels.append(label)

    detections: list[DetectionBox] = []
    if boxes_xywh:
        keep = cv2.dnn.NMSBoxes(boxes_xywh, scores, 0.4, 0.35)
        flat_keep = np.asarray(keep).reshape(-1).tolist() if len(keep) > 0 else []
        for idx in flat_keep:
            x, y, bw, bh = boxes_xywh[idx]
            detections.append(
                DetectionBox(
                    x1=x,
                    y1=y,
                    x2=min(w, x + bw),
                    y2=min(h, y + bh),
                    label=labels[idx],
                    confidence=round(scores[idx], 3),
                    area_ratio=round((bw * bh) / img_area, 4),
                )
            )
    detections.sort(key=lambda d: d.confidence, reverse=True)
    return detections, np.asarray(combined_mask, dtype=np.uint8)


def annotate_frame(
    image_bgr: npt.NDArray[np.uint8],
    detections: list[DetectionBox],
    mask: npt.NDArray[np.uint8] | None = None,
) -> npt.NDArray[np.uint8]:
    """Render high-contrast obstacle mask tint and bounding boxes onto output image."""
    annotated = image_bgr.copy()
    if mask is not None:
        overlay = annotated.copy()
        # Subtle amber-orange mask highlight on detected obstacle pixels.
        overlay[mask > 0] = (18, 115, 210)
        annotated = np.asarray(cv2.addWeighted(annotated, 0.78, overlay, 0.22, 0.0), dtype=np.uint8)

    for det in detections:
        cv2.rectangle(annotated, (det.x1, det.y1), (det.x2, det.y2), (110, 118, 15), 2)
        short_label = det.label.replace("_obstacle", "")
        tag = f"{short_label} {det.confidence:.2f}"
        (tw, th), baseline = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        label_y = max(th + 6, det.y1)
        cv2.rectangle(
            annotated,
            (det.x1, label_y - th - 5),
            (min(annotated.shape[1], det.x1 + tw + 6), label_y + baseline - 2),
            (42, 23, 15),
            -1,
        )
        cv2.putText(
            annotated,
            tag,
            (det.x1 + 3, label_y - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return annotated


def project_detections_to_grid(
    detections: list[DetectionBox],
    image_width: int,
    image_height: int,
    grid_width: int,
    grid_height: int,
    protected_cells: set[tuple[int, int]] | None = None,
) -> list[GridCell]:
    """Project normalized 2D image bounding boxes into occupancy grid obstacle cells."""
    if image_width <= 0 or image_height <= 0:
        return []
    protected = protected_cells or set()
    projected: set[tuple[int, int]] = set()

    # Map camera footprint into the central operational corridor of the occupancy grid.
    margin_x = max(2, grid_width // 10)
    margin_y = max(2, grid_height // 10)
    span_x = max(1, grid_width - 2 * margin_x)
    span_y = max(1, grid_height - 2 * margin_y)

    for det in detections:
        gx1 = margin_x + int(math.floor((det.x1 / float(image_width)) * span_x))
        gx2 = margin_x + int(math.ceil((det.x2 / float(image_width)) * span_x)) - 1
        # Image y=0 is top; occupancy grid y=0 is bottom (North-up), so flip vertical axis.
        norm_top = (image_height - det.y1) / float(image_height)
        norm_bot = (image_height - det.y2) / float(image_height)
        gy_top = margin_y + int(math.floor(norm_top * span_y))
        gy_bot = margin_y + int(math.floor(norm_bot * span_y))

        x_lo = max(0, min(grid_width - 1, gx1))
        x_hi = max(x_lo, min(grid_width - 1, gx2))
        y_lo = max(0, min(grid_height - 1, min(gy_bot, gy_top)))
        y_hi = max(y_lo, min(grid_height - 1, max(gy_bot, gy_top)))

        for gy in range(y_lo, y_hi + 1):
            for gx in range(x_lo, x_hi + 1):
                if (gx, gy) not in protected:
                    projected.add((gx, gy))

    return [GridCell(x=gx, y=gy) for gx, gy in sorted(projected)]


class PerceptionPipeline:
    """Memory-safe OpenCV contour + optional cv2.dnn YOLOv8 ONNX perception service."""

    def __init__(
        self,
        yolo_model_path: Path,
        assets_dir: Path,
        max_dim: int = 640,
        yolo_input_size: int = 320,
        opencv_num_threads: int = 1,
    ) -> None:
        self.yolo_model_path = yolo_model_path
        self.assets_dir = assets_dir
        self.max_dim = max_dim
        self.yolo_input_size = yolo_input_size
        self._semaphore = asyncio.Semaphore(1)
        self._infer_lock = threading.Lock()
        self._net: Any | None = None
        self._loaded_model_mtime: float | None = None
        self._resolved_yolo_size: int = yolo_input_size
        self._samples_cache: list[dict[str, Any]] | None = None
        cv2.setNumThreads(max(1, opencv_num_threads))

    def is_yolo_available(self) -> bool:
        return self.yolo_model_path.is_file() and self.yolo_model_path.stat().st_size > 0

    def _get_yolo_net(self) -> tuple[Any, int]:
        if not self.is_yolo_available():
            raise FileNotFoundError(
                f"YOLOv8 ONNX model not found at {self.yolo_model_path}. "
                "Run `python scripts/fetch_model.py` or switch to OpenCV Contour mode."
            )
        mtime = self.yolo_model_path.stat().st_mtime
        if self._net is None or self._loaded_model_mtime != mtime:
            net = cv2.dnn.readNetFromONNX(str(self.yolo_model_path))
            net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
            net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
            resolved_size = self._probe_onnx_input_size(net)
            self._net = net
            self._resolved_yolo_size = resolved_size
            self._loaded_model_mtime = mtime
        return self._net, self._resolved_yolo_size

    def _probe_onnx_input_size(self, net: Any) -> int:
        """Probe configured size first, then standard YOLOv8 static export sizes (640, 320)."""
        candidates: list[int] = []
        for size in (self.yolo_input_size, 640, 320):
            if size not in candidates:
                candidates.append(size)
        last_err: Exception | None = None
        for size in candidates:
            try:
                dummy = np.zeros((1, 3, size, size), dtype=np.float32)
                net.setInput(dummy)
                out = net.forward()
                if out is not None and out.size > 0:
                    return size
            except cv2.error as exc:
                last_err = exc
        raise RuntimeError(
            f"ONNX graph incompatible with cv2.dnn at sizes {candidates}: {last_err}"
        )

    def list_samples(self) -> list[dict[str, Any]]:
        if self._samples_cache is not None:
            return [dict(item) for item in self._samples_cache]
        results: list[dict[str, Any]] = []
        for sample in SAMPLE_SCENES:
            path = self.assets_dir / sample.filename
            width, height = 480, 360
            if path.is_file():
                img = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if img is not None:
                    height, width = int(img.shape[0]), int(img.shape[1])
            results.append(
                {
                    "id": sample.id,
                    "title": sample.title,
                    "description": sample.description,
                    "filename": sample.filename,
                    "width": width,
                    "height": height,
                }
            )
        self._samples_cache = results
        return [dict(item) for item in results]

    def load_sample_image(self, sample_id: str) -> tuple[npt.NDArray[np.uint8], str]:
        for sample in SAMPLE_SCENES:
            if sample.id == sample_id:
                path = self.assets_dir / sample.filename
                if not path.is_file():
                    raise FileNotFoundError(f"Sample image missing on disk: {path}")
                img = cv2.imread(str(path), cv2.IMREAD_COLOR)
                if img is None:
                    raise ValueError(f"Failed to decode sample image: {path}")
                return np.asarray(img, dtype=np.uint8), sample.title
        raise KeyError(f"Unknown sample_id '{sample_id}'")

    def decode_uploaded_bytes(self, payload: bytes) -> npt.NDArray[np.uint8]:
        arr = np.frombuffer(payload, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None or img.size == 0:
            raise ValueError("Uploaded file is not a valid PNG, JPEG, or WebP image")
        return np.asarray(img, dtype=np.uint8)

    def _run_detection_sync(
        self,
        image_bgr: npt.NDArray[np.uint8],
        mode: PerceptionMode,
        source_name: str,
        grid_width: int,
        grid_height: int,
        protected_cells: set[tuple[int, int]],
    ) -> PerceptionDetectResponse:
        with self._infer_lock:
            return self._run_detection_locked(
                image_bgr=image_bgr,
                mode=mode,
                source_name=source_name,
                grid_width=grid_width,
                grid_height=grid_height,
                protected_cells=protected_cells,
            )

    def _run_detection_locked(
        self,
        image_bgr: npt.NDArray[np.uint8],
        mode: PerceptionMode,
        source_name: str,
        grid_width: int,
        grid_height: int,
        protected_cells: set[tuple[int, int]],
    ) -> PerceptionDetectResponse:
        capped = resize_capped(image_bgr, max_dim=self.max_dim)
        h, w = int(capped.shape[0]), int(capped.shape[1])
        t0 = time.perf_counter()

        if mode == "yolo_onnx":
            if not self.is_yolo_available():
                encoded_ok, buf = cv2.imencode(".png", capped)
                b64 = base64.b64encode(buf.tobytes()).decode("ascii") if encoded_ok else ""
                return PerceptionDetectResponse(
                    mode="yolo_onnx",
                    model_available=False,
                    source_name=source_name,
                    image_width=w,
                    image_height=h,
                    inference_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    detections=[],
                    projected_cells=[],
                    annotated_image_base64=b64,
                    note=(
                        "yolov8n.onnx is not present in backend/models/. "
                        "Run `python scripts/fetch_model.py` to download or export it, "
                        "or use OpenCV Contour mode for zero-weight CPU obstacle detection."
                    ),
                )

            try:
                net, input_size = self._get_yolo_net()
                padded, scale, pad_x, pad_y = letterbox_square(capped, input_size)
                blob = cv2.dnn.blobFromImage(
                    padded,
                    scalefactor=1.0 / 255.0,
                    size=(input_size, input_size),
                    swapRB=True,
                    crop=False,
                )
                net.setInput(blob)
                raw_out = np.asarray(net.forward(), dtype=np.float32)
            except (cv2.error, RuntimeError) as exc:
                self._net = None
                self._loaded_model_mtime = None
                encoded_ok, buf = cv2.imencode(".png", capped)
                b64 = base64.b64encode(buf.tobytes()).decode("ascii") if encoded_ok else ""
                return PerceptionDetectResponse(
                    mode="yolo_onnx",
                    model_available=False,
                    source_name=source_name,
                    image_width=w,
                    image_height=h,
                    inference_ms=round((time.perf_counter() - t0) * 1000.0, 3),
                    detections=[],
                    projected_cells=[],
                    annotated_image_base64=b64,
                    note=(
                        f"Failed to execute {self.yolo_model_path.name} with cv2.dnn ({exc}). "
                        "Re-run `python scripts/fetch_model.py --force` or use OpenCV Contour mode."
                    ),
                )

            detections = decode_yolov8_outputs(raw_out, w, h, scale, pad_x, pad_y)
            annotated = annotate_frame(capped, detections, mask=None)
            note = (
                f"Executed cv2.dnn ONNX inference ({input_size}x{input_size}) "
                f"using {self.yolo_model_path.name}."
            )
            model_available = True
        else:
            detections, mask = detect_obstacles_opencv_contour(capped)
            annotated = annotate_frame(capped, detections, mask=mask)
            note = "Executed classical OpenCV Canny edge + Lab contrast obstacle segmentation."
            model_available = True

        inference_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        projected = project_detections_to_grid(
            detections,
            image_width=w,
            image_height=h,
            grid_width=grid_width,
            grid_height=grid_height,
            protected_cells=protected_cells,
        )

        encoded_ok, buf = cv2.imencode(".png", annotated)
        b64_img = base64.b64encode(buf.tobytes()).decode("ascii") if encoded_ok else ""

        return PerceptionDetectResponse(
            mode=mode,
            model_available=model_available,
            source_name=source_name,
            image_width=w,
            image_height=h,
            inference_ms=inference_ms,
            detections=detections,
            projected_cells=projected,
            annotated_image_base64=b64_img,
            note=note,
        )

    async def detect(
        self,
        image_bgr: npt.NDArray[np.uint8],
        mode: PerceptionMode,
        source_name: str,
        grid_width: int,
        grid_height: int,
        protected_cells: set[tuple[int, int]],
    ) -> PerceptionDetectResponse:
        """Serialize CPU inference behind Semaphore(1) even if a caller cancels mid-inference."""
        await self._semaphore.acquire()
        try:
            worker: asyncio.Task[PerceptionDetectResponse] = asyncio.create_task(
                asyncio.to_thread(
                    self._run_detection_sync,
                    image_bgr,
                    mode,
                    source_name,
                    grid_width,
                    grid_height,
                    protected_cells,
                )
            )
        except BaseException:
            self._semaphore.release()
            raise

        def _release_after_worker(fut: asyncio.Future[PerceptionDetectResponse]) -> None:
            if not fut.cancelled():
                fut.exception()
            self._semaphore.release()

        worker.add_done_callback(_release_after_worker)
        return await asyncio.shield(worker)
