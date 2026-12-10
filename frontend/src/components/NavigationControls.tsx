import { useCallback, useEffect, useRef, useState } from "react";
import type { HeuristicType, MissionConfigPatch, SimulationSnapshot } from "../types/aeronav";

type SliderField = "imu_accel_noise" | "vio_vel_noise" | "imu_gyro_noise" | "inflation_radius";

const SLIDER_DEBOUNCE_MS = 120;

interface NavigationControlsProps {
  snapshot: SimulationSnapshot;
  busy: boolean;
  onStart: () => Promise<void>;
  onPause: () => Promise<void>;
  onStep: () => Promise<void>;
  onReset: () => Promise<void>;
  onPatchConfig: (patch: MissionConfigPatch) => Promise<boolean>;
}

export function NavigationControls({
  snapshot,
  busy,
  onStart,
  onPause,
  onStep,
  onReset,
  onPatchConfig,
}: NavigationControlsProps) {
  const isRunning = snapshot.flight_state === "RUNNING";
  const [drafts, setDrafts] = useState<Partial<Record<SliderField, number>>>({});

  const pendingPatchRef = useRef<Partial<Record<SliderField, number>>>({});
  const fieldSeqRef = useRef<Record<SliderField, number>>({
    imu_accel_noise: 0,
    vio_vel_noise: 0,
    imu_gyro_noise: 0,
    inflation_radius: 0,
  });
  const debounceTimerRef = useRef<number | null>(null);
  const inFlightRef = useRef<boolean>(false);
  const mountedRef = useRef<boolean>(true);
  const onPatchConfigRef = useRef(onPatchConfig);

  useEffect(() => {
    onPatchConfigRef.current = onPatchConfig;
  }, [onPatchConfig]);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (debounceTimerRef.current !== null) {
        window.clearTimeout(debounceTimerRef.current);
        debounceTimerRef.current = null;
      }
    };
  }, []);

  const flushSliderPatches = useCallback(async () => {
    if (inFlightRef.current) {
      return;
    }
    const entries = Object.entries(pendingPatchRef.current) as [SliderField, number][];
    if (entries.length === 0) {
      return;
    }

    const batch: MissionConfigPatch = {};
    const sentSeqs: Partial<Record<SliderField, number>> = {};
    for (const [field, value] of entries) {
      batch[field] = value;
      sentSeqs[field] = fieldSeqRef.current[field];
    }
    pendingPatchRef.current = {};
    inFlightRef.current = true;

    try {
      await onPatchConfigRef.current(batch);
    } finally {
      if (mountedRef.current) {
        setDrafts((prev) => {
          let changed = false;
          const next = { ...prev };
          for (const [field] of entries) {
            if (fieldSeqRef.current[field] === sentSeqs[field] && field in next) {
              delete next[field];
              changed = true;
            }
          }
          return changed ? next : prev;
        });
      }
      inFlightRef.current = false;
      if (
        mountedRef.current &&
        debounceTimerRef.current === null &&
        Object.keys(pendingPatchRef.current).length > 0
      ) {
        void flushSliderPatches();
      }
    }
  }, []);

  const scheduleSliderChange = useCallback(
    (field: SliderField, value: number) => {
      fieldSeqRef.current[field] += 1;
      pendingPatchRef.current[field] = value;
      setDrafts((prev) => ({ ...prev, [field]: value }));

      if (debounceTimerRef.current !== null) {
        window.clearTimeout(debounceTimerRef.current);
      }
      debounceTimerRef.current = window.setTimeout(() => {
        debounceTimerRef.current = null;
        void flushSliderPatches();
      }, SLIDER_DEBOUNCE_MS);
    },
    [flushSliderPatches]
  );

  const flushPendingNow = useCallback(() => {
    if (debounceTimerRef.current !== null) {
      window.clearTimeout(debounceTimerRef.current);
      debounceTimerRef.current = null;
    }
    void flushSliderPatches();
  }, [flushSliderPatches]);

  const accelVal = drafts.imu_accel_noise ?? snapshot.imu_accel_noise;
  const vioVal = drafts.vio_vel_noise ?? snapshot.vio_vel_noise;
  const gyroVal = drafts.imu_gyro_noise ?? snapshot.imu_gyro_noise;
  const inflationVal = drafts.inflation_radius ?? snapshot.inflation_radius;

  return (
    <section className="panel" aria-labelledby="flight-controls-heading">
      <div className="panel-header">
        <div>
          <h2 id="flight-controls-heading" className="panel-title">
            Mission Control &amp; EKF Sensor Fusion
          </h2>
          <p className="panel-subtitle">
            Toggle GPS mid-flight to observe VIO velocity drift and covariance growth.
          </p>
        </div>
        <span
          className={`tag-chip mono ${
            snapshot.flight_state === "FAILSAFE_HOVER"
              ? "is-alert"
              : isRunning
                ? "is-teal"
                : ""
          }`}
        >
          {snapshot.flight_state}
        </span>
      </div>

      {/* Mission transport */}
      <div className="control-section">
        <h3 className="control-heading">Flight Execution</h3>
        <div className="btn-group">
          {!isRunning ? (
            <button
              type="button"
              className="btn btn-primary"
              disabled={busy}
              onClick={() => void onStart()}
            >
              Start Mission
            </button>
          ) : (
            <button
              type="button"
              className="btn btn-warn"
              disabled={busy}
              onClick={() => void onPause()}
            >
              Pause Mission
            </button>
          )}
          <button
            type="button"
            className="btn"
            disabled={busy || isRunning}
            onClick={() => void onStep()}
          >
            Step 0.1 s
          </button>
          <button
            type="button"
            className="btn"
            disabled={busy}
            onClick={() => void onReset()}
          >
            Reset Flight
          </button>
        </div>
        <p className="panel-subtitle" style={{ marginTop: 0 }}>
          Tick <span className="mono">{snapshot.tick}</span> | Flight time{" "}
          <span className="mono">{snapshot.sim_time_sec.toFixed(1)} s</span> | Replans{" "}
          <span className="mono">{snapshot.replan_count}</span> | Expanded{" "}
          <span className="mono">{snapshot.nodes_expanded}</span> nodes
        </p>
      </div>

      {/* GPS-Denied & Visual Loop Closure toggles */}
      <div className="control-section">
        <h3 className="control-heading">Localisation Mode (2D EKF)</h3>

        <div className={`switch-row${snapshot.gps_denied ? " is-warn" : ""}`}>
          <div className="switch-meta">
            <span className="switch-label" id="gps-denied-label">
              {snapshot.gps_denied ? "GPS-Denied Mode (VIO + IMU)" : "GPS + IMU Mode Active"}
            </span>
            <span className="switch-hint">
              {snapshot.gps_denied
                ? "Global position unobservable; covariance grows from VIO velocity drift."
                : "Fusing absolute position fixes; covariance stays bounded."}
            </span>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={snapshot.gps_denied}
            aria-labelledby="gps-denied-label"
            className={`btn ${snapshot.gps_denied ? "btn-warn" : ""}`}
            disabled={busy}
            onClick={() => void onPatchConfig({ gps_denied: !snapshot.gps_denied })}
          >
            {snapshot.gps_denied ? "Restore GPS" : "Cut GPS"}
          </button>
        </div>

        <div className="switch-row">
          <div className="switch-meta">
            <span className="switch-label" id="loop-closure-label">
              Visual Landmark Loop Closure
            </span>
            <span className="switch-hint">
              Range-bearing EKF updates within 3.6 m of TAG-A1, B2, C3 during GPS-denied flight.
            </span>
          </div>
          <button
            type="button"
            role="switch"
            aria-checked={snapshot.loop_closure_enabled}
            aria-labelledby="loop-closure-label"
            className={`btn ${snapshot.loop_closure_enabled ? "btn-active" : ""}`}
            disabled={busy}
            onClick={() =>
              void onPatchConfig({ loop_closure_enabled: !snapshot.loop_closure_enabled })
            }
          >
            {snapshot.loop_closure_enabled ? "Enabled" : "Disabled"}
          </button>
        </div>
      </div>

      {/* Sensor Noise & Drift Parameters */}
      <div className="control-section">
        <h3 className="control-heading">Sensor Noise Parameters</h3>

        <div className="field-row">
          <div className="field-label-row">
            <label htmlFor="slider-imu-accel">IMU Accel Noise (sigma)</label>
            <span className="mono">{accelVal.toFixed(2)} m/s^2</span>
          </div>
          <input
            id="slider-imu-accel"
            type="range"
            className="range-input"
            min={0.05}
            max={1.2}
            step={0.05}
            value={accelVal}
            onChange={(e) => scheduleSliderChange("imu_accel_noise", Number(e.target.value))}
            onPointerUp={flushPendingNow}
            onBlur={flushPendingNow}
          />
        </div>

        <div className="field-row">
          <div className="field-label-row">
            <label htmlFor="slider-vio-vel">VIO Body-Velocity Noise (sigma)</label>
            <span className="mono">{vioVal.toFixed(2)} m/s</span>
          </div>
          <input
            id="slider-vio-vel"
            type="range"
            className="range-input"
            min={0.04}
            max={0.8}
            step={0.02}
            value={vioVal}
            onChange={(e) => scheduleSliderChange("vio_vel_noise", Number(e.target.value))}
            onPointerUp={flushPendingNow}
            onBlur={flushPendingNow}
          />
        </div>

        <div className="field-row">
          <div className="field-label-row">
            <label htmlFor="slider-imu-gyro">IMU Gyro Z Noise (sigma)</label>
            <span className="mono">{gyroVal.toFixed(3)} rad/s</span>
          </div>
          <input
            id="slider-imu-gyro"
            type="range"
            className="range-input"
            min={0.005}
            max={0.2}
            step={0.005}
            value={gyroVal}
            onChange={(e) => scheduleSliderChange("imu_gyro_noise", Number(e.target.value))}
            onPointerUp={flushPendingNow}
            onBlur={flushPendingNow}
          />
        </div>
      </div>

      {/* A* Planner Settings */}
      <div className="control-section">
        <h3 className="control-heading">A* Path Planner Settings</h3>

        <div className="field-row">
          <div className="field-label-row">
            <label htmlFor="slider-inflation">Obstacle Inflation Margin</label>
            <span className="mono">
              {inflationVal} cells ({(inflationVal * snapshot.cell_size_m).toFixed(1)} m)
            </span>
          </div>
          <input
            id="slider-inflation"
            type="range"
            className="range-input"
            min={0}
            max={3}
            step={1}
            value={inflationVal}
            onChange={(e) => scheduleSliderChange("inflation_radius", Number(e.target.value))}
            onPointerUp={flushPendingNow}
            onBlur={flushPendingNow}
          />
        </div>

        <div className="field-row">
          <label htmlFor="select-heuristic" className="field-label-row">
            Search Heuristic
          </label>
          <select
            id="select-heuristic"
            className="select-input"
            value={snapshot.heuristic}
            onChange={(e) =>
              void onPatchConfig({ heuristic: e.target.value as HeuristicType })
            }
          >
            <option value="octile">Octile (8-connected exact admissible)</option>
            <option value="euclidean">Euclidean (L2 straight-line admissible)</option>
          </select>
        </div>
      </div>
    </section>
  );
}
