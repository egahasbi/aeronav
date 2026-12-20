"""Smoke-test a running AeroNav container: exercise the planner, then report RSS.

Usage: python scripts/docker_smoke.py http://127.0.0.1:8000 [--expect-backend cpp] [--limit-mb 256]

Drives obstacle placement + replanning and all three OpenCV perception samples (the heaviest
memory path without the optional ONNX model), then reads /health, which reports the server
process RSS from /proc. Exits non-zero if the expected planner backend is not active or the
reported RSS reaches the container memory limit. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any


def call(
    base: str, method: str, path: str, body: Any = None, form: dict[str, str] | None = None
) -> Any:
    data: bytes | None = None
    headers: dict[str, str] = {}
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    elif form is not None:
        data = urllib.parse.urlencode(form).encode()
        headers["Content-Type"] = "application/x-www-form-urlencoded"
    req = urllib.request.Request(base + path, data=data, method=method, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def wait_healthy(base: str, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            call(base, "GET", "/health")
            return
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("base_url")
    parser.add_argument("--expect-backend", choices=["python", "cpp"], default=None)
    parser.add_argument("--limit-mb", type=float, default=256.0)
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    wait_healthy(base, 60.0)
    health = call(base, "GET", "/health")
    print(f"planner_backend={health['planner_backend']}")
    if args.expect_backend and health["planner_backend"] != args.expect_backend:
        print(f"FAIL: expected backend {args.expect_backend}", file=sys.stderr)
        return 1

    # Wall across the corridor forces a replan; clearing it forces another.
    wall = [{"x": 25, "y": y} for y in range(5, 40)]
    for _ in range(5):
        call(base, "POST", "/api/mission/obstacles", {"cells": wall, "occupied": True})
        for _ in range(10):
            call(base, "POST", "/api/mission/step")
        call(base, "POST", "/api/mission/obstacles", {"cells": wall, "occupied": False})
    for sample in ("warehouse_corridor", "urban_rooftop", "forest_canopy"):
        call(
            base,
            "POST",
            "/api/perception/detect",
            form={"mode": "opencv_contour", "sample_id": sample},
        )

    if args.expect_backend == "cpp":
        if not health.get("arm_planner_available"):
            print("FAIL: arm planner should be available with the cpp backend", file=sys.stderr)
            return 1
        scene = call(base, "GET", "/api/arm/demo-scene?seed=3")
        plan = call(base, "POST", "/api/arm/plan", scene)
        print(
            f"arm status={plan['status']} waypoints={len(plan['path'])} "
            f"plan_ms={plan['plan_ms']:.2f}"
        )
        if not plan["found"]:
            print("FAIL: arm planner did not solve the seed-3 demo scene", file=sys.stderr)
            return 1

    health = call(base, "GET", "/health")
    rss = health.get("rss_mb")
    print(f"rss_mb={rss}")
    if rss is None:
        print("FAIL: /health did not report rss_mb", file=sys.stderr)
        return 1
    if rss >= args.limit_mb:
        print(f"FAIL: RSS {rss} MB >= limit {args.limit_mb} MB", file=sys.stderr)
        return 1
    print(f"OK: RSS {rss} MB < {args.limit_mb} MB limit")
    return 0


if __name__ == "__main__":
    sys.exit(main())
