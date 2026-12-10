"""Generate three deterministic synthetic aerial/obstacle test scenes in backend/assets/."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

ASSETS_DIR = Path(__file__).resolve().parent.parent / "backend" / "assets"


def _add_subtle_grain(img: np.ndarray, seed: int, sigma: float = 4.0) -> np.ndarray:
    # Low-frequency coarse texture compresses cleanly into tiny PNG files (~15-35 KB).
    rng = np.random.default_rng(seed)
    h, w, c = img.shape
    coarse = rng.normal(0.0, sigma, size=(h // 8, w // 8, 1))
    tiled = cv2.resize(coarse.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
    noise = np.repeat(tiled[:, :, None], c, axis=2)
    out = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return out


def build_warehouse_corridor() -> np.ndarray:
    """Top-down indoor concrete aisle with shelving racks and staging pallets."""
    h, w = 360, 480
    img = np.full((h, w, 3), (218, 214, 208), dtype=np.uint8)

    # Concrete floor expansion joints.
    for x in range(60, w, 60):
        cv2.line(img, (x, 0), (x, h), (198, 194, 188), 1)
    for y in range(60, h, 60):
        cv2.line(img, (0, y), (w, y), (198, 194, 188), 1)

    # Yellow floor corridor lane markings.
    cv2.line(img, (165, 0), (165, h), (160, 198, 215), 2)
    cv2.line(img, (315, 0), (315, h), (160, 198, 215), 2)

    # Left pallet rack unit with cast shadow.
    cv2.rectangle(img, (48, 42), (146, 215), (150, 146, 142), -1)
    cv2.rectangle(img, (40, 34), (138, 207), (95, 72, 48), -1)
    cv2.rectangle(img, (40, 34), (138, 207), (45, 36, 24), 2)
    for y in range(62, 196, 36):
        cv2.rectangle(img, (48, y), (130, y + 26), (138, 108, 72), -1)
        cv2.rectangle(img, (48, y), (130, y + 26), (52, 40, 28), 1)

    # Central aisle obstacle: stacked shipping crate blocking corridor.
    cv2.rectangle(img, (214, 132), (288, 202), (148, 144, 140), -1)
    cv2.rectangle(img, (206, 124), (280, 194), (58, 92, 145), -1)
    cv2.rectangle(img, (206, 124), (280, 194), (28, 44, 72), 2)
    cv2.line(img, (206, 124), (280, 194), (40, 66, 108), 2)
    cv2.line(img, (280, 124), (206, 194), (40, 66, 108), 2)

    # Right storage rack + forklift pallet cluster.
    cv2.rectangle(img, (346, 144), (446, 316), (150, 146, 142), -1)
    cv2.rectangle(img, (338, 136), (438, 308), (72, 82, 92), -1)
    cv2.rectangle(img, (338, 136), (438, 308), (36, 42, 48), 2)
    for y in range(152, 294, 44):
        cv2.rectangle(img, (348, y), (428, y + 32), (105, 118, 132), -1)
        cv2.rectangle(img, (348, y), (428, y + 32), (42, 48, 56), 1)

    return _add_subtle_grain(img, seed=101, sigma=3.5)


def build_urban_rooftop() -> np.ndarray:
    """Oblique rooftop gravel deck with HVAC chillers, skylight, and antenna mast."""
    h, w = 360, 480
    img = np.full((h, w, 3), (186, 189, 192), dtype=np.uint8)

    # Parapet wall border shadows.
    cv2.rectangle(img, (10, 10), (w - 10, h - 10), (152, 155, 160), 4)

    # HVAC unit 1 (upper left).
    cv2.rectangle(img, (72, 66), (178, 148), (132, 134, 138), -1)
    cv2.rectangle(img, (62, 56), (168, 138), (94, 106, 118), -1)
    cv2.rectangle(img, (62, 56), (168, 138), (44, 52, 60), 2)
    cv2.circle(img, (98, 97), 24, (48, 54, 62), -1)
    cv2.circle(img, (98, 97), 24, (215, 220, 224), 1)
    cv2.circle(img, (144, 97), 18, (48, 54, 62), -1)

    # Central skylight housing (high-contrast teal-slate glass dome frame).
    cv2.rectangle(img, (214, 168), (324, 248), (136, 138, 142), -1)
    cv2.rectangle(img, (204, 158), (314, 238), (112, 92, 46), -1)
    cv2.rectangle(img, (204, 158), (314, 238), (46, 38, 22), 2)
    for x in range(224, 304, 24):
        cv2.line(img, (x, 158), (x, 238), (188, 178, 150), 2)

    # Rooftop antenna mast base & solar rack (right).
    cv2.rectangle(img, (360, 56), (442, 146), (128, 132, 138), -1)
    cv2.rectangle(img, (352, 48), (434, 138), (108, 62, 48), -1)
    cv2.rectangle(img, (352, 48), (434, 138), (52, 30, 24), 2)

    # Water tank cylinder (bottom left).
    cv2.circle(img, (124, 274), 40, (126, 128, 132), -1)
    cv2.circle(img, (116, 266), 38, (64, 92, 112), -1)
    cv2.circle(img, (116, 266), 38, (30, 46, 58), 2)
    cv2.circle(img, (116, 266), 14, (44, 66, 82), -1)

    return _add_subtle_grain(img, seed=202, sigma=4.0)


def build_forest_canopy() -> np.ndarray:
    """Top-down sunlit clearing with dark tree clusters and boulder obstacles."""
    h, w = 360, 480
    img = np.full((h, w, 3), (176, 198, 182), dtype=np.uint8)

    # Subtle terrain contour bands.
    cv2.ellipse(img, (240, 180), (210, 150), 12, 0, 360, (166, 190, 172), 2)
    cv2.ellipse(img, (240, 180), (140, 100), 12, 0, 360, (160, 184, 166), 2)

    # Four distinct tree canopy clusters with shadows and central trunks.
    canopies = [
        (110, 108, 42),
        (252, 92, 38),
        (366, 186, 46),
        (182, 262, 44),
    ]
    for cx, cy, rad in canopies:
        cv2.circle(img, (cx + 10, cy + 10), rad, (124, 142, 128), -1)
        cv2.circle(img, (cx, cy), rad, (42, 88, 52), -1)
        cv2.circle(img, (cx - 6, cy - 6), int(rad * 0.65), (56, 110, 66), -1)
        cv2.circle(img, (cx, cy), rad, (22, 52, 28), 2)
        cv2.circle(img, (cx, cy), 8, (46, 58, 74), -1)

    # Rocky outcrop ridge (bottom right).
    pts = np.array([[312, 272], [386, 258], [418, 304], [362, 326], [306, 308]], dtype=np.int32)
    cv2.fillPoly(img, [pts + np.array([[6, 6]])], (122, 134, 126))
    cv2.fillPoly(img, [pts], (96, 86, 82))
    cv2.polylines(img, [pts], True, (44, 38, 36), 2)

    return _add_subtle_grain(img, seed=303, sigma=4.5)


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    scenes = {
        "scene_warehouse_corridor.png": build_warehouse_corridor(),
        "scene_urban_rooftop.png": build_urban_rooftop(),
        "scene_forest_canopy.png": build_forest_canopy(),
    }
    for filename, img in scenes.items():
        out_path = ASSETS_DIR / filename
        cv2.imwrite(str(out_path), img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        size_kb = out_path.stat().st_size / 1024.0
        print(f"Wrote {out_path} ({img.shape[1]}x{img.shape[0]}, {size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
