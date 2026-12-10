import { useCallback, useEffect, useRef, useState } from "react";
import type { CanvasTool, GridCell, SimulationSnapshot } from "../types/aeronav";

interface MissionCanvasProps {
  snapshot: SimulationSnapshot;
  busy: boolean;
  onUpdateObstacles: (cells: GridCell[], occupied: boolean) => Promise<void>;
  onUpdateWaypoints: (payload: { start?: GridCell; goal?: GridCell }) => Promise<void>;
  onClearObstacles: () => Promise<void>;
  onRestoreDefaultMap: () => Promise<void>;
}

const CANVAS_PX = 600;
const PAD_PX = 28;
const DRAW_PX = CANVAS_PX - PAD_PX * 2;

function bresenhamLine(a: GridCell, b: GridCell): GridCell[] {
  const cells: GridCell[] = [];
  let x0 = a.x;
  let y0 = a.y;
  const x1 = b.x;
  const y1 = b.y;
  const dx = Math.abs(x1 - x0);
  const dy = Math.abs(y1 - y0);
  const sx = x0 < x1 ? 1 : -1;
  const sy = y0 < y1 ? 1 : -1;
  let err = dx - dy;

  while (true) {
    cells.push({ x: x0, y: y0 });
    if (x0 === x1 && y0 === y1) break;
    const e2 = 2 * err;
    if (e2 > -dy) {
      err -= dy;
      x0 += sx;
    }
    if (e2 < dx) {
      err += dx;
      y0 += sy;
    }
  }
  return cells;
}

export function MissionCanvas({
  snapshot,
  busy,
  onUpdateObstacles,
  onUpdateWaypoints,
  onClearObstacles,
  onRestoreDefaultMap,
}: MissionCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [tool, setTool] = useState<CanvasTool>("add_obstacle");
  const [hoverCell, setHoverCell] = useState<GridCell | null>(null);
  const [previewCells, setPreviewCells] = useState<GridCell[]>([]);
  const isDrawingRef = useRef(false);
  const lastDragCellRef = useRef<GridCell | null>(null);
  const pendingBrushRef = useRef<Map<string, GridCell>>(new Map());

  const cellToCanvas = useCallback(
    (gx: number, gy: number): [number, number] => {
      const cellPxX = DRAW_PX / snapshot.grid_width;
      const cellPxY = DRAW_PX / snapshot.grid_height;
      const px = PAD_PX + (gx + 0.5) * cellPxX;
      // Grid y=0 is bottom (North-up), canvas y=0 is top.
      const py = PAD_PX + (snapshot.grid_height - 1 - gy + 0.5) * cellPxY;
      return [px, py];
    },
    [snapshot.grid_height, snapshot.grid_width]
  );

  const worldToCanvas = useCallback(
    (wx: number, wy: number): [number, number] => {
      const worldW = snapshot.grid_width * snapshot.cell_size_m;
      const worldH = snapshot.grid_height * snapshot.cell_size_m;
      const px = PAD_PX + (wx / worldW) * DRAW_PX;
      const py = PAD_PX + (1 - wy / worldH) * DRAW_PX;
      return [px, py];
    },
    [snapshot.cell_size_m, snapshot.grid_height, snapshot.grid_width]
  );

  const pointerToCell = useCallback(
    (clientX: number, clientY: number): GridCell | null => {
      const canvas = canvasRef.current;
      if (!canvas) {
        return null;
      }
      const rect = canvas.getBoundingClientRect();
      const sx = ((clientX - rect.left) / rect.width) * CANVAS_PX;
      const sy = ((clientY - rect.top) / rect.height) * CANVAS_PX;
      const normX = (sx - PAD_PX) / DRAW_PX;
      const normY = (sy - PAD_PX) / DRAW_PX;
      if (normX < 0 || normX >= 1 || normY < 0 || normY >= 1) {
        return null;
      }
      const gx = Math.max(0, Math.min(snapshot.grid_width - 1, Math.floor(normX * snapshot.grid_width)));
      const gy = Math.max(
        0,
        Math.min(snapshot.grid_height - 1, snapshot.grid_height - 1 - Math.floor(normY * snapshot.grid_height))
      );
      return { x: gx, y: gy };
    },
    [snapshot.grid_height, snapshot.grid_width]
  );

  // Render drafting map, obstacles, inflation halo, A* paths, landmarks, trails, and EKF ellipse.
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) {
      return;
    }
    const ctx = canvas.getContext("2d");
    if (!ctx) {
      return;
    }

    const dpr = window.devicePixelRatio || 1;
    if (canvas.width !== CANVAS_PX * dpr || canvas.height !== CANVAS_PX * dpr) {
      canvas.width = CANVAS_PX * dpr;
      canvas.height = CANVAS_PX * dpr;
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    // Drafting paper background.
    ctx.fillStyle = "#ffffff";
    ctx.fillRect(0, 0, CANVAS_PX, CANVAS_PX);

    ctx.fillStyle = "#f8fafc";
    ctx.fillRect(PAD_PX, PAD_PX, DRAW_PX, DRAW_PX);

    const cellPxX = DRAW_PX / snapshot.grid_width;
    const cellPxY = DRAW_PX / snapshot.grid_height;

    // Fine 5-cell drafting coordinate rulings + axis meter ticks.
    ctx.strokeStyle = "#e2e8f0";
    ctx.lineWidth = 1;
    for (let i = 0; i <= snapshot.grid_width; i += 5) {
      const x = PAD_PX + i * cellPxX;
      ctx.beginPath();
      ctx.moveTo(x, PAD_PX);
      ctx.lineTo(x, PAD_PX + DRAW_PX);
      ctx.stroke();
    }
    for (let j = 0; j <= snapshot.grid_height; j += 5) {
      const y = PAD_PX + j * cellPxY;
      ctx.beginPath();
      ctx.moveTo(PAD_PX, y);
      ctx.lineTo(PAD_PX + DRAW_PX, y);
      ctx.stroke();
    }

    // Outer drafting frame and metric labels.
    ctx.strokeStyle = "#64748b";
    ctx.lineWidth = 1.25;
    ctx.strokeRect(PAD_PX, PAD_PX, DRAW_PX, DRAW_PX);

    ctx.fillStyle = "#475569";
    ctx.font = '600 10px "IBM Plex Mono", ui-monospace, monospace';
    ctx.textAlign = "center";
    const worldW = snapshot.grid_width * snapshot.cell_size_m;
    const worldH = snapshot.grid_height * snapshot.cell_size_m;
    for (let i = 0; i <= 5; i += 1) {
      const metersX = (worldW * i) / 5;
      const px = PAD_PX + (DRAW_PX * i) / 5;
      ctx.fillText(`${metersX.toFixed(0)}m`, px, PAD_PX + DRAW_PX + 16);
    }
    ctx.textAlign = "right";
    for (let i = 0; i <= 5; i += 1) {
      const metersY = (worldH * i) / 5;
      const py = PAD_PX + DRAW_PX - (DRAW_PX * i) / 5 + 3;
      ctx.fillText(`${metersY.toFixed(0)}`, PAD_PX - 5, py);
    }

    // Inflated safety margin cells.
    ctx.fillStyle = "#fde68a";
    for (const [gx, gy] of snapshot.inflated_cells) {
      const rx = PAD_PX + gx * cellPxX;
      const ry = PAD_PX + (snapshot.grid_height - 1 - gy) * cellPxY;
      ctx.fillRect(rx, ry, cellPxX + 0.3, cellPxY + 0.3);
    }

    // Solid obstacle cells.
    ctx.fillStyle = "#1e293b";
    for (const [gx, gy] of snapshot.obstacles) {
      const rx = PAD_PX + gx * cellPxX;
      const ry = PAD_PX + (snapshot.grid_height - 1 - gy) * cellPxY;
      ctx.fillRect(rx, ry, cellPxX + 0.4, cellPxY + 0.4);
    }

    // Live drag brush stroke preview before pointer release.
    if (previewCells.length > 0) {
      ctx.fillStyle =
        tool === "erase_obstacle"
          ? "rgba(248, 250, 252, 0.78)"
          : "rgba(15, 118, 110, 0.55)";
      for (const cell of previewCells) {
        const rx = PAD_PX + cell.x * cellPxX;
        const ry = PAD_PX + (snapshot.grid_height - 1 - cell.y) * cellPxY;
        ctx.fillRect(rx, ry, cellPxX + 0.3, cellPxY + 0.3);
      }
    }

    // Visual fiducial landmarks for optional GPS-denied loop closure.
    for (const lm of snapshot.landmarks) {
      const [lx, ly] = worldToCanvas(lm.x, lm.y);
      ctx.save();
      ctx.strokeStyle = lm.active ? "#0f766e" : "#64748b";
      ctx.fillStyle = lm.active ? "#ccfbf1" : "#ffffff";
      ctx.lineWidth = lm.active ? 2.2 : 1.2;
      ctx.beginPath();
      ctx.moveTo(lx, ly - 6);
      ctx.lineTo(lx + 6, ly);
      ctx.lineTo(lx, ly + 6);
      ctx.lineTo(lx - 6, ly);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();

      ctx.fillStyle = lm.active ? "#0f766e" : "#475569";
      ctx.font = '600 9px "IBM Plex Mono", ui-monospace, monospace';
      ctx.textAlign = "left";
      ctx.fillText(lm.id, lx + 8, ly + 3);
      ctx.restore();
    }

    // Raw 8-connected A* path (subtle dashed guide).
    if (snapshot.raw_path.length >= 2) {
      ctx.save();
      ctx.strokeStyle = "#94a3b8";
      ctx.lineWidth = 1.4;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      snapshot.raw_path.forEach(([gx, gy], idx) => {
        const [px, py] = cellToCanvas(gx, gy);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.restore();
    }

    // LOS-smoothed A* trajectory.
    if (snapshot.smoothed_path.length >= 2) {
      ctx.save();
      ctx.strokeStyle = "#0f766e";
      ctx.lineWidth = 2.4;
      ctx.beginPath();
      snapshot.smoothed_path.forEach(([gx, gy], idx) => {
        const [px, py] = cellToCanvas(gx, gy);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      ctx.fillStyle = "#0f766e";
      for (const [gx, gy] of snapshot.smoothed_path) {
        const [px, py] = cellToCanvas(gx, gy);
        ctx.beginPath();
        ctx.arc(px, py, 3, 0, Math.PI * 2);
        ctx.fill();
      }
      ctx.restore();
    }

    // Ground truth trail.
    if (snapshot.ground_truth_trail.length >= 2) {
      ctx.save();
      ctx.strokeStyle = "#0f172a";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      snapshot.ground_truth_trail.forEach(([wx, wy], idx) => {
        const [px, py] = worldToCanvas(wx, wy);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.restore();
    }

    // EKF estimated trail.
    if (snapshot.estimated_trail.length >= 2) {
      ctx.save();
      ctx.strokeStyle = snapshot.gps_denied ? "#b45309" : "#0f766e";
      ctx.lineWidth = 1.8;
      ctx.setLineDash([5, 3]);
      ctx.beginPath();
      snapshot.estimated_trail.forEach(([wx, wy], idx) => {
        const [px, py] = worldToCanvas(wx, wy);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.restore();
    }

    // Start and Goal markers.
    const [startPx, startPy] = cellToCanvas(snapshot.start_cell.x, snapshot.start_cell.y);
    ctx.fillStyle = "#0f766e";
    ctx.beginPath();
    ctx.arc(startPx, startPy, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#ffffff";
    ctx.font = '700 9px "IBM Plex Sans", sans-serif';
    ctx.textAlign = "center";
    ctx.fillText("S", startPx, startPy + 3);

    const [goalPx, goalPy] = cellToCanvas(snapshot.goal_cell.x, snapshot.goal_cell.y);
    ctx.fillStyle = "#b91c1c";
    ctx.beginPath();
    ctx.arc(goalPx, goalPy, 7.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#ffffff";
    ctx.fillText("G", goalPx, goalPy + 3);

    // 95% EKF position covariance ellipse.
    const [estPx, estPy] = worldToCanvas(snapshot.estimated_pose.x, snapshot.estimated_pose.y);
    const pxPerMeter = DRAW_PX / Math.max(worldW, worldH);
    const rxPx = Math.max(4, Math.min(DRAW_PX * 0.48, snapshot.covariance_ellipse.rx * pxPerMeter));
    const ryPx = Math.max(4, Math.min(DRAW_PX * 0.48, snapshot.covariance_ellipse.ry * pxPerMeter));
    ctx.save();
    ctx.translate(estPx, estPy);
    // Flip ellipse angle for canvas y-down coordinates.
    ctx.rotate(-snapshot.covariance_ellipse.angle_rad);
    ctx.fillStyle = snapshot.gps_denied
      ? "rgba(180, 83, 9, 0.16)"
      : "rgba(15, 118, 110, 0.14)";
    ctx.strokeStyle = snapshot.gps_denied ? "#b45309" : "#0f766e";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.ellipse(0, 0, rxPx, ryPx, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    // EKF estimated drone crosshair marker.
    ctx.save();
    ctx.strokeStyle = snapshot.gps_denied ? "#b45309" : "#0f766e";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(estPx - 7, estPy);
    ctx.lineTo(estPx + 7, estPy);
    ctx.moveTo(estPx, estPy - 7);
    ctx.lineTo(estPx, estPy + 7);
    ctx.stroke();
    ctx.restore();

    // Ground truth drone heading triangle.
    const [gtPx, gtPy] = worldToCanvas(snapshot.ground_truth.x, snapshot.ground_truth.y);
    ctx.save();
    ctx.translate(gtPx, gtPy);
    ctx.rotate(-snapshot.ground_truth.yaw);
    ctx.fillStyle = "#0f172a";
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(10, 0);
    ctx.lineTo(-7, -6);
    ctx.lineTo(-4, 0);
    ctx.lineTo(-7, 6);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    ctx.restore();

    // Hover grid reticle.
    if (hoverCell) {
      const rx = PAD_PX + hoverCell.x * cellPxX;
      const ry = PAD_PX + (snapshot.grid_height - 1 - hoverCell.y) * cellPxY;
      ctx.strokeStyle = "#0f766e";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(rx, ry, cellPxX, cellPxY);
    }
  }, [cellToCanvas, hoverCell, previewCells, snapshot, tool, worldToCanvas]);

  const flushBrush = useCallback(async () => {
    if (pendingBrushRef.current.size === 0) {
      setPreviewCells([]);
      return;
    }
    const cells = Array.from(pendingBrushRef.current.values());
    pendingBrushRef.current.clear();
    setPreviewCells([]);
    await onUpdateObstacles(cells, tool === "add_obstacle");
  }, [onUpdateObstacles, tool]);

  const stageBrushSegment = useCallback(
    (fromCell: GridCell, toCell: GridCell) => {
      if (tool !== "add_obstacle" && tool !== "erase_obstacle") {
        return;
      }
      const offsets =
        tool === "add_obstacle"
          ? [
              [0, 0],
              [1, 0],
              [0, 1],
              [1, 1],
            ]
          : [
              [0, 0],
              [1, 0],
              [-1, 0],
              [0, 1],
              [0, -1],
            ];
      for (const pt of bresenhamLine(fromCell, toCell)) {
        for (const [dx, dy] of offsets) {
          const nx = pt.x + dx;
          const ny = pt.y + dy;
          if (nx >= 0 && nx < snapshot.grid_width && ny >= 0 && ny < snapshot.grid_height) {
            pendingBrushRef.current.set(`${nx},${ny}`, { x: nx, y: ny });
          }
        }
      }
      setPreviewCells(Array.from(pendingBrushRef.current.values()));
    },
    [snapshot.grid_height, snapshot.grid_width, tool]
  );

  const handlePointerDown = async (ev: React.PointerEvent<HTMLCanvasElement>) => {
    if (busy) return;
    const cell = pointerToCell(ev.clientX, ev.clientY);
    if (!cell) return;
    setHoverCell(cell);

    if (tool === "set_start") {
      await onUpdateWaypoints({ start: cell });
      return;
    }
    if (tool === "set_goal") {
      await onUpdateWaypoints({ goal: cell });
      return;
    }

    ev.currentTarget.setPointerCapture(ev.pointerId);
    isDrawingRef.current = true;
    lastDragCellRef.current = cell;
    pendingBrushRef.current.clear();
    stageBrushSegment(cell, cell);
  };

  const handlePointerMove = (ev: React.PointerEvent<HTMLCanvasElement>) => {
    const cell = pointerToCell(ev.clientX, ev.clientY);
    setHoverCell(cell);
    if (isDrawingRef.current && cell) {
      const prev = lastDragCellRef.current ?? cell;
      stageBrushSegment(prev, cell);
      lastDragCellRef.current = cell;
    }
  };

  const handlePointerUp = async () => {
    if (!isDrawingRef.current) return;
    isDrawingRef.current = false;
    lastDragCellRef.current = null;
    await flushBrush();
  };

  // Keyboard-accessible dynamic obstacle injection along active A* path.
  const handleDropObstacleOnPath = async () => {
    if (snapshot.smoothed_path.length < 2) {
      return;
    }
    const nextIdx = Math.min(
      Math.max(1, snapshot.active_waypoint_idx),
      snapshot.smoothed_path.length - 1
    );
    const prev = snapshot.smoothed_path[Math.max(0, nextIdx - 1)];
    const next = snapshot.smoothed_path[nextIdx];
    const midX = Math.round((prev[0] + next[0]) / 2);
    const midY = Math.round((prev[1] + next[1]) / 2);
    const block: GridCell[] = [];
    for (let dy = -1; dy <= 1; dy += 1) {
      for (let dx = -1; dx <= 1; dx += 1) {
        const cx = midX + dx;
        const cy = midY + dy;
        if (cx >= 0 && cx < snapshot.grid_width && cy >= 0 && cy < snapshot.grid_height) {
          block.push({ x: cx, y: cy });
        }
      }
    }
    await onUpdateObstacles(block, true);
  };

  return (
    <section className="panel" aria-labelledby="mission-canvas-heading">
      <div className="panel-header">
        <div>
          <h2 id="mission-canvas-heading" className="panel-title">
            2D Occupancy Grid &amp; Live A* Replanning
          </h2>
          <p className="panel-subtitle">
            Click or drag on the map to modify obstacles and watch A* replan around the safety margin.
          </p>
        </div>
        <span className="mono tag-chip">
          {hoverCell
            ? `Cell (${hoverCell.x}, ${hoverCell.y}) | ${(hoverCell.x * snapshot.cell_size_m).toFixed(1)}m, ${(hoverCell.y * snapshot.cell_size_m).toFixed(1)}m`
            : `Arena ${(snapshot.grid_width * snapshot.cell_size_m).toFixed(0)}m x ${(snapshot.grid_height * snapshot.cell_size_m).toFixed(0)}m`}
        </span>
      </div>

      {/* Live verified telemetry strip tied directly to backend simulation snapshot */}
      <div className="telemetry-strip" aria-label="Live navigation metrics">
        <div className="metric-cell">
          <span className="metric-label">Last A* Replan</span>
          <span className="metric-value mono">{snapshot.replan_ms.toFixed(2)} ms</span>
        </div>
        <div className={`metric-cell${snapshot.gps_denied ? " is-warn" : ""}`}>
          <span className="metric-label">EKF Position Error</span>
          <span className="metric-value mono">{snapshot.position_error_m.toFixed(2)} m</span>
        </div>
        <div className={`metric-cell${snapshot.covariance_ellipse.rx > 1.5 ? " is-warn" : ""}`}>
          <span className="metric-label">95% Cov. Semi-Axes</span>
          <span className="metric-value mono">
            {snapshot.covariance_ellipse.rx.toFixed(2)} / {snapshot.covariance_ellipse.ry.toFixed(2)} m
          </span>
        </div>
        <div className={`metric-cell${!snapshot.path_reachable ? " is-alert" : ""}`}>
          <span className="metric-label">Path Length</span>
          <span className="metric-value mono">
            {snapshot.path_reachable ? `${snapshot.path_length_m.toFixed(1)} m` : "Blocked"}
          </span>
        </div>
      </div>

      {/* Canvas tool selector */}
      <div className="btn-group" role="group" aria-label="Map editing tools" style={{ marginBottom: "0.75rem" }}>
        <button
          type="button"
          className={`btn${tool === "add_obstacle" ? " btn-active" : ""}`}
          aria-pressed={tool === "add_obstacle"}
          onClick={() => setTool("add_obstacle")}
        >
          Draw Obstacle
        </button>
        <button
          type="button"
          className={`btn${tool === "erase_obstacle" ? " btn-active" : ""}`}
          aria-pressed={tool === "erase_obstacle"}
          onClick={() => setTool("erase_obstacle")}
        >
          Erase Obstacle
        </button>
        <button
          type="button"
          className={`btn${tool === "set_start" ? " btn-active" : ""}`}
          aria-pressed={tool === "set_start"}
          onClick={() => setTool("set_start")}
        >
          Set Start
        </button>
        <button
          type="button"
          className={`btn${tool === "set_goal" ? " btn-active" : ""}`}
          aria-pressed={tool === "set_goal"}
          onClick={() => setTool("set_goal")}
        >
          Set Goal
        </button>
        <button
          type="button"
          className="btn"
          disabled={busy || !snapshot.path_reachable}
          onClick={() => void handleDropObstacleOnPath()}
        >
          Drop Block on Path
        </button>
        <button
          type="button"
          className="btn"
          disabled={busy}
          onClick={() => void onClearObstacles()}
        >
          Clear Map
        </button>
        <button
          type="button"
          className="btn"
          disabled={busy}
          onClick={() => void onRestoreDefaultMap()}
        >
          Default Obstacles
        </button>
      </div>

      <div className="canvas-stage">
        <canvas
          ref={canvasRef}
          className="mission-canvas"
          aria-label="Interactive 2D occupancy grid showing drone ground truth, EKF estimated pose, covariance ellipse, obstacles, and planned A* trajectory"
          onPointerDown={(e) => void handlePointerDown(e)}
          onPointerMove={handlePointerMove}
          onPointerUp={() => void handlePointerUp()}
          onPointerCancel={() => void handlePointerUp()}
          onPointerLeave={() => setHoverCell(null)}
        />
      </div>

      <div className="canvas-legend" aria-label="Map symbol legend">
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: "#1e293b" }} aria-hidden="true" />
          Obstacle
        </span>
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: "#fde68a" }} aria-hidden="true" />
          Safety Margin ({snapshot.inflation_radius} cell)
        </span>
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: "#0f766e" }} aria-hidden="true" />
          Smoothed A* Path
        </span>
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: "#0f172a" }} aria-hidden="true" />
          Ground Truth UAV
        </span>
        <span className="legend-item">
          <span
            className="legend-swatch"
            style={{ background: snapshot.gps_denied ? "#b45309" : "#0f766e" }}
            aria-hidden="true"
          />
          EKF Pose &amp; 95% Ellipse
        </span>
        <span className="legend-item">
          <span className="legend-swatch" style={{ background: "#ccfbf1", borderColor: "#0f766e" }} aria-hidden="true" />
          Visual Tag (Loop Closure)
        </span>
      </div>
    </section>
  );
}
