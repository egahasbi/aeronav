"""Fetch or verify a lightweight YOLOv8n ONNX model for OpenCV cv2.dnn CPU inference.

Production containers do NOT install PyTorch or Ultralytics. Run this script once on
a workstation or during VPS provisioning to place `yolov8n.onnx` (~12 MB) into
`backend/models/yolov8n.onnx`, or export it offline from a dev environment with:

    pip install ultralytics onnx
    yolo export model=yolov8n.pt format=onnx imgsz=320 opset=12 simplify=True
    mv yolov8n.onnx backend/models/yolov8n.onnx
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_OUTPUT = Path(__file__).resolve().parent.parent / "backend" / "models" / "yolov8n.onnx"

# Pre-exported YOLOv8n ONNX mirror URL verified with OpenCV 4.10 cv2.dnn (640x640 input).
DEFAULT_MODEL_URL = (
    "https://huggingface.co/Kalray/yolov8/resolve/main/yolov8n.onnx"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_onnx_loadable(path: Path) -> int | None:
    """Confirm cv2.dnn runs a dummy forward pass and return the working input size."""
    try:
        import cv2
        import numpy as np

        cv2.setNumThreads(1)
        net = cv2.dnn.readNetFromONNX(str(path))
        if net.empty():
            return None
        net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        for size in (640, 320):
            try:
                blob = np.zeros((1, 3, size, size), dtype=np.float32)
                net.setInput(blob)
                out = net.forward()
                if out is not None and out.size > 0:
                    return size
            except cv2.error:
                continue
        return None
    except Exception as exc:
        print(f"OpenCV cv2.dnn validation failed: {exc}", file=sys.stderr)
        return None


def download_model(url: str, output_path: Path, timeout_sec: int = 45) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".onnx.part")
    print(f"Downloading YOLOv8n ONNX from:\n  {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "AeroNav-ModelFetcher/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp, tmp_path.open("wb") as out:
            total = int(resp.headers.get("Content-Length", "0"))
            downloaded = 0
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if total > 0:
                    pct = (downloaded / total) * 100.0
                    print(f"\r  Progress: {downloaded / (1024 * 1024):.2f} MB ({pct:.1f}%)", end="")
            print()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        print(f"Download failed ({exc}).", file=sys.stderr)
        print(
            "Fallback: AeroNav still works with zero external models via OpenCV Contour mode, "
            "or export yolov8n.onnx offline and copy it to backend/models/yolov8n.onnx.",
            file=sys.stderr,
        )
        return 1

    verified_size = verify_onnx_loadable(tmp_path)
    if verified_size is None:
        tmp_path.unlink(missing_ok=True)
        print("Downloaded file could not execute a cv2.dnn forward pass.", file=sys.stderr)
        return 2

    tmp_path.replace(output_path)
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(
        f"Saved valid ONNX model to {output_path} ({size_mb:.2f} MB, "
        f"verified cv2.dnn input={verified_size}x{verified_size})"
    )
    print(f"SHA-256: {sha256_file(output_path)}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and verify yolov8n.onnx for AeroNav.")
    parser.add_argument("--url", default=DEFAULT_MODEL_URL, help="Direct URL to yolov8n.onnx")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output .onnx path")
    parser.add_argument("--force", action="store_true", help="Re-download even if file exists")
    args = parser.parse_args()

    if args.output.is_file() and not args.force:
        verified_size = verify_onnx_loadable(args.output)
        if verified_size is not None:
            size_mb = args.output.stat().st_size / (1024 * 1024)
            print(
                f"Model already present and verified: {args.output} "
                f"({size_mb:.2f} MB, input={verified_size}x{verified_size})"
            )
            return 0
        print("Existing model file is invalid; re-downloading...")

    return download_model(args.url, args.output)


if __name__ == "__main__":
    raise SystemExit(main())
