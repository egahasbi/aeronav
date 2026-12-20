import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../api/client";
import type { ArmPlanRequest, ArmPlanResponse } from "../types/aeronav";

type Point = [number, number];

const PLAYBACK_RAD_PER_S = 1.0;
const MAX_SEED = 2 ** 32 - 1;

/**
 * Planar forward kinematics, used only to draw in-between animation frames. The planner's
 * own collision checking and waypoint geometry (response.link_points) come from the C++ core.
 */
function forwardKinematics(lengths: number[], base: number[], q: number[]): Point[] {
  const pts: Point[] = [[base[0], base[1]]];
  let angle = 0;
  for (let i = 0; i < lengths.length; i += 1) {
    angle += q[i];
    const prev = pts[i];
    pts.push([prev[0] + lengths[i] * Math.cos(angle), prev[1] + lengths[i] * Math.sin(angle)]);
  }
  return pts;
}

function jointDistance(a: number[], b: number[]): number {
  return Math.hypot(...a.map((v, i) => v - b[i]));
}

/** Joint configuration at fraction `t` (0..1) of the path's joint-space length. */
function poseAt(path: number[][], t: number): number[] {
  if (path.length === 0) return [0, 0, 0];
  if (path.length === 1) return path[0];
  const segLengths = path.slice(1).map((q, i) => jointDistance(path[i], q));
  const total = segLengths.reduce((s, v) => s + v, 0);
  if (total <= 0) return path[0];
  let remaining = Math.min(Math.max(t, 0), 1) * total;
  for (let i = 0; i < segLengths.length; i += 1) {
    if (remaining <= segLengths[i] || i === segLengths.length - 1) {
      const f = segLengths[i] > 0 ? Math.min(remaining / segLengths[i], 1) : 0;
      return path[i].map((v, k) => v + (path[i + 1][k] - v) * f);
    }
    remaining -= segLengths[i];
  }
  return path[path.length - 1];
}

function toPoints(pts: Point[]): string {
  return pts.map(([x, y]) => `${x.toFixed(4)},${y.toFixed(4)}`).join(" ");
}

const STATUS_TEXT: Record<ArmPlanResponse["status"], string> = {
  success: "Path found",
  invalid_input: "Invalid input (start/goal outside joint limits)",
  start_in_collision: "Start configuration is in collision",
  goal_in_collision: "Goal configuration is in collision",
  max_iterations: "No path found within the iteration budget (the goal may be unreachable)",
};

export function ArmPlannerPanel() {
  const [available, setAvailable] = useState<boolean | null>(null);
  const [scene, setScene] = useState<ArmPlanRequest | null>(null);
  const [result, setResult] = useState<ArmPlanResponse | null>(null);
  const [seedInput, setSeedInput] = useState<string>("0");
  const [busy, setBusy] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [progress, setProgress] = useState<number>(0);
  const [playing, setPlaying] = useState<boolean>(false);
  const requestCounter = useRef<number>(0);
  const progressRef = useRef<number>(0);
  progressRef.current = progress;

  const runPlan = useCallback(async (sceneToPlan: ArmPlanRequest) => {
    const ticket = ++requestCounter.current;
    setBusy(true);
    setError(null);
    setPlaying(false);
    try {
      const res = await api.planArm(sceneToPlan);
      if (ticket !== requestCounter.current) return;
      setResult(res);
      setProgress(0);
      setPlaying(res.found && res.path.length > 1);
    } catch (err) {
      if (ticket !== requestCounter.current) return;
      setResult(null);
      setError(err instanceof Error ? err.message : "Arm planning request failed.");
    } finally {
      if (ticket === requestCounter.current) setBusy(false);
    }
  }, []);

  const loadScene = useCallback(
    async (seed: number) => {
      const ticket = ++requestCounter.current;
      setBusy(true);
      setError(null);
      setPlaying(false);
      try {
        const next = await api.getArmDemoScene(seed);
        if (ticket !== requestCounter.current) return;
        setScene(next);
        setSeedInput(String(seed));
        setResult(null);
        setProgress(0);
        await runPlan(next);
      } catch (err) {
        if (ticket !== requestCounter.current) return;
        setError(err instanceof Error ? err.message : "Could not load an arm scene.");
        setBusy(false);
      }
    },
    [runPlan]
  );

  useEffect(() => {
    let cancelled = false;
    api
      .getHealth()
      .then((health) => {
        if (cancelled) return;
        setAvailable(health.arm_planner_available);
        if (health.arm_planner_available) void loadScene(0);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setAvailable(false);
        setError(err instanceof Error ? err.message : "Backend unreachable.");
      });
    return () => {
      cancelled = true;
      requestCounter.current += 1;
    };
  }, [loadScene]);

  // Animate along the planned joint path at a constant joint-space speed.
  const pathDuration = useMemo(() => {
    const len = result?.path_length_rad ?? 0;
    return Math.max(1.5, len / PLAYBACK_RAD_PER_S);
  }, [result]);

  useEffect(() => {
    if (!playing) return undefined;
    let frame = 0;
    let last = performance.now();
    const tick = (now: number) => {
      const dt = (now - last) / 1000;
      last = now;
      const next = Math.min(1, progressRef.current + dt / pathDuration);
      progressRef.current = next;
      setProgress(next);
      if (next >= 1) {
        setPlaying(false);
      } else {
        frame = requestAnimationFrame(tick);
      }
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [playing, pathDuration]);

  const view = useMemo(() => {
    if (!scene) return null;
    const reach = scene.link_lengths.reduce((s, v) => s + v, 0) + scene.link_radius + 0.15;
    const [bx, by] = scene.base;
    return { x: bx - reach, y: by - reach, size: reach * 2, reach };
  }, [scene]);

  const path = result?.found ? result.path : [];
  const currentQ = useMemo(() => {
    if (!scene) return null;
    return path.length > 0 ? poseAt(path, progress) : scene.start;
  }, [scene, path, progress]);

  const tipTrace = useMemo(() => {
    if (!scene || path.length < 2) return [];
    const samples = 160;
    return Array.from({ length: samples + 1 }, (_, i) => {
      const pts = forwardKinematics(scene.link_lengths, scene.base, poseAt(path, i / samples));
      return pts[pts.length - 1];
    });
  }, [scene, path]);

  const ghost = (q: number[]): Point[] =>
    scene ? forwardKinematics(scene.link_lengths, scene.base, q) : [];

  const handleSeedSubmit = () => {
    const n = Number(seedInput);
    if (!Number.isInteger(n) || n < 0 || n > MAX_SEED) {
      setError(`Scene seed must be an integer between 0 and ${MAX_SEED}.`);
      return;
    }
    void loadScene(n);
  };

  const sceneSeed = scene?.seed ?? 0;

  return (
    <section className="panel" aria-labelledby="arm-heading">
      <div className="panel-header">
        <div>
          <h2 id="arm-heading" className="panel-title">
            Planar 3-Link Arm: RRT-Connect in Joint Space
          </h2>
          <p className="panel-subtitle">
            Seeded random scenes, capsule links vs circle/rectangle obstacles, planned by the C++17
            core (<span className="mono">aeronav_core</span>). Software simulation of an idealised
            arm; no real robot hardware is involved.
          </p>
        </div>
        <span className="tag-chip mono is-teal">C++17 | Eigen | RRT-Connect</span>
      </div>

      {available === false && (
        <div className="state-box" role="status">
          <strong>Arm planner unavailable.</strong>
          {error ??
            "This backend was started without the aeronav_core C++ extension. Build it with `pip install ./cpp` and restart."}
        </div>
      )}

      {available === null && (
        <div className="state-box" role="status">
          <strong>Checking arm planner...</strong>
        </div>
      )}

      {available === true && (
        <div className="arm-layout">
          <div className="arm-canvas-box">
            {scene && view && currentQ ? (
              <svg
                viewBox={`${view.x} ${-(view.y + view.size)} ${view.size} ${view.size}`}
                className="arm-svg"
                role="img"
                aria-label={`Planar 3-link arm workspace with ${scene.circles.length} circular and ${scene.rects.length} rectangular obstacles. ${
                  result ? STATUS_TEXT[result.status] : "Planning..."
                }.`}
              >
                {/* World frame is y-up; flip once so all geometry below uses world coordinates. */}
                <g transform="scale(1,-1)">
                  <line className="arm-axis" x1={view.x} y1={scene.base[1]} x2={view.x + view.size} y2={scene.base[1]} />
                  <line className="arm-axis" x1={scene.base[0]} y1={view.y} x2={scene.base[0]} y2={view.y + view.size} />
                  <circle className="arm-reach" cx={scene.base[0]} cy={scene.base[1]} r={view.reach - scene.link_radius - 0.15} />

                  {scene.rects.map((r, i) => (
                    <rect
                      key={`rect-${i}`}
                      className="arm-obstacle"
                      x={r.x_min}
                      y={r.y_min}
                      width={r.x_max - r.x_min}
                      height={r.y_max - r.y_min}
                    />
                  ))}
                  {scene.circles.map((c, i) => (
                    <circle key={`circ-${i}`} className="arm-obstacle" cx={c.x} cy={c.y} r={c.radius} />
                  ))}

                  {result?.found &&
                    result.link_points.map((pts, i) => (
                      <polyline
                        key={`wp-${i}`}
                        className="arm-waypoint"
                        points={toPoints(pts as Point[])}
                        strokeWidth={0.02}
                      />
                    ))}
                  {tipTrace.length > 1 && <polyline className="arm-trace" points={toPoints(tipTrace)} />}

                  <polyline
                    className="arm-ghost arm-ghost-goal"
                    points={toPoints(ghost(scene.goal))}
                    strokeWidth={scene.link_radius * 2}
                  />
                  <polyline
                    className="arm-ghost arm-ghost-start"
                    points={toPoints(ghost(scene.start))}
                    strokeWidth={scene.link_radius * 2}
                  />
                  <polyline
                    className="arm-link"
                    points={toPoints(ghost(currentQ))}
                    strokeWidth={scene.link_radius * 2}
                  />
                  {ghost(currentQ).map(([x, y], i) => (
                    <circle key={`joint-${i}`} className="arm-joint" cx={x} cy={y} r={scene.link_radius * 1.4} />
                  ))}
                </g>
              </svg>
            ) : (
              <div className="state-box" role="status">
                <strong>{busy ? "Loading scene and planning..." : "No scene loaded."}</strong>
              </div>
            )}
            <ul className="arm-legend" aria-label="Legend">
              <li><span className="arm-swatch is-start" /> start pose</li>
              <li><span className="arm-swatch is-goal" /> goal pose</li>
              <li><span className="arm-swatch is-trace" /> end-effector trace</li>
              <li><span className="arm-swatch is-obstacle" /> obstacle</li>
            </ul>
          </div>

          <div className="arm-controls">
            {error && (
              <div className="banner is-error" role="alert">
                <span>{error}</span>
              </div>
            )}

            <div className="control-section">
              <h3 className="control-heading">Scene</h3>
              <div className="field-row">
                <label className="field-label-row" htmlFor="arm-seed">
                  <span>Scene seed</span>
                  <span className="mono">{sceneSeed}</span>
                </label>
                <input
                  id="arm-seed"
                  className="select-input mono"
                  type="number"
                  min={0}
                  max={MAX_SEED}
                  step={1}
                  value={seedInput}
                  onChange={(e) => setSeedInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") handleSeedSubmit();
                  }}
                />
              </div>
              <div className="btn-group">
                <button type="button" className="btn btn-primary" disabled={busy} onClick={handleSeedSubmit}>
                  Load scene and plan
                </button>
                <button
                  type="button"
                  className="btn"
                  disabled={busy}
                  onClick={() => void loadScene(Math.floor(Math.random() * 1_000_000))}
                >
                  Random scene
                </button>
                <button
                  type="button"
                  className="btn"
                  disabled={busy || !scene}
                  onClick={() => scene && void runPlan({ ...scene, seed: (scene.seed + 1) % (MAX_SEED + 1) })}
                >
                  Re-plan (new planner seed)
                </button>
              </div>
            </div>

            <div className="control-section">
              <h3 className="control-heading">Motion playback</h3>
              <div className="field-row">
                <label className="field-label-row" htmlFor="arm-progress">
                  <span>Progress along path</span>
                  <span className="mono">{Math.round(progress * 100)}%</span>
                </label>
                <input
                  id="arm-progress"
                  className="range-input"
                  type="range"
                  min={0}
                  max={1}
                  step={0.005}
                  value={progress}
                  disabled={!result?.found}
                  onChange={(e) => {
                    setPlaying(false);
                    setProgress(Number(e.target.value));
                  }}
                />
              </div>
              <div className="btn-group">
                <button
                  type="button"
                  className="btn"
                  disabled={!result?.found || path.length < 2}
                  onClick={() => {
                    if (progress >= 1) setProgress(0);
                    setPlaying((p) => !p);
                  }}
                >
                  {playing ? "Pause" : "Play"}
                </button>
              </div>
            </div>

            <div className="control-section" aria-live="polite">
              <h3 className="control-heading">Planner result</h3>
              {result ? (
                <>
                  <span className={`tag-chip ${result.found ? "is-teal" : "is-warn"}`}>
                    {STATUS_TEXT[result.status]}
                  </span>
                  <dl className="arm-stats mono">
                    <dt>Plan time</dt>
                    <dd>{result.plan_ms.toFixed(2)} ms</dd>
                    <dt>Iterations</dt>
                    <dd>{result.iterations}</dd>
                    <dt>Tree nodes</dt>
                    <dd>{result.tree_nodes}</dd>
                    <dt>Waypoints</dt>
                    <dd>{result.path.length}</dd>
                    <dt>Joint path length</dt>
                    <dd>{result.path_length_rad.toFixed(3)} rad</dd>
                  </dl>
                </>
              ) : (
                <p className="panel-subtitle">{busy ? "Planning..." : "No result yet."}</p>
              )}
            </div>
          </div>
        </div>
      )}
    </section>
  );
}
