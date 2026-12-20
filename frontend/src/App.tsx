import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api/client";
import { ArmPlannerPanel } from "./components/ArmPlannerPanel";
import { MavlinkInspector } from "./components/MavlinkInspector";
import { MissionCanvas } from "./components/MissionCanvas";
import { NavigationControls } from "./components/NavigationControls";
import { PerceptionPanel } from "./components/PerceptionPanel";
import { Ros2TopologyTab } from "./components/Ros2TopologyTab";
import { TopBar } from "./components/TopBar";
import type {
  ActiveTab,
  GridCell,
  MissionConfigPatch,
  SimulationSnapshot,
} from "./types/aeronav";

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("mission");
  const [snapshot, setSnapshot] = useState<SimulationSnapshot | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [apiError, setApiError] = useState<string | null>(null);
  const [busy, setBusy] = useState<boolean>(false);
  const [wsStatus, setWsStatus] = useState<"connecting" | "live" | "offline">("connecting");

  const wsRef = useRef<WebSocket | null>(null);
  const reconnectTimerRef = useRef<number | null>(null);
  const latestStateVersionRef = useRef<number>(0);

  const applySnapshot = useCallback((next: SimulationSnapshot, force = false) => {
    const incomingVersion = typeof next.state_version === "number" ? next.state_version : 0;
    if (!force && incomingVersion < latestStateVersionRef.current) {
      return;
    }
    latestStateVersionRef.current = incomingVersion;
    setSnapshot(next);
  }, []);

  const loadInitialState = useCallback(
    async (forceResetVersion = false) => {
      setLoading(true);
      setApiError(null);
      try {
        const snap = await api.getMissionState();
        applySnapshot(snap, forceResetVersion);
      } catch (err) {
        setApiError(
          err instanceof Error
            ? err.message
            : "Unable to connect to AeroNav backend API. Check that uvicorn is running."
        );
        setWsStatus("offline");
      } finally {
        setLoading(false);
      }
    },
    [applySnapshot]
  );

  useEffect(() => {
    void loadInitialState();

    let closedByUnmount = false;

    const connectWs = () => {
      if (closedByUnmount) return;
      setWsStatus("connecting");
      const ws = new WebSocket(api.telemetryWsUrl());
      wsRef.current = ws;

      ws.onopen = () => {
        if (!closedByUnmount) {
          setWsStatus("live");
          setApiError(null);
        }
      };

      ws.onmessage = (event) => {
        try {
          if (typeof event.data === "string" && event.data !== "pong") {
            const parsed = JSON.parse(event.data) as SimulationSnapshot;
            applySnapshot(parsed);
            setLoading(false);
          }
        } catch {
          // Ignore non-JSON keepalive messages.
        }
      };

      ws.onerror = () => {
        if (!closedByUnmount) {
          setWsStatus("offline");
        }
      };

      ws.onclose = () => {
        if (closedByUnmount) return;
        setWsStatus("offline");
        latestStateVersionRef.current = 0;
        reconnectTimerRef.current = window.setTimeout(connectWs, 2500);
      };
    };

    connectWs();

    return () => {
      closedByUnmount = true;
      if (reconnectTimerRef.current !== null) {
        window.clearTimeout(reconnectTimerRef.current);
      }
      wsRef.current?.close();
    };
  }, [applySnapshot, loadInitialState]);

  const runAction = useCallback(
    async (action: () => Promise<SimulationSnapshot>) => {
      setBusy(true);
      setApiError(null);
      try {
        const next = await action();
        applySnapshot(next);
      } catch (err) {
        setApiError(err instanceof Error ? err.message : "Command failed.");
      } finally {
        setBusy(false);
      }
    },
    [applySnapshot]
  );

  const handleUpdateObstacles = useCallback(
    (cells: GridCell[], occupied: boolean) =>
      runAction(() => api.updateObstacles(cells, occupied)),
    [runAction]
  );

  const handleUpdateWaypoints = useCallback(
    (payload: { start?: GridCell; goal?: GridCell }) =>
      runAction(() => api.updateWaypoints(payload)),
    [runAction]
  );

  const handlePatchConfig = useCallback(
    async (patch: MissionConfigPatch): Promise<boolean> => {
      setApiError(null);
      try {
        const next = await api.patchConfig(patch);
        applySnapshot(next);
        return true;
      } catch (err) {
        setApiError(
          err instanceof Error ? err.message : "Failed to update mission configuration."
        );
        return false;
      }
    },
    [applySnapshot]
  );

  return (
    <div className="app-shell">
      <a href="#main-workspace" className="skip-link">
        Skip to main console
      </a>

      <TopBar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        wsStatus={wsStatus}
        flightState={snapshot?.flight_state ?? null}
        gpsDenied={snapshot?.gps_denied ?? false}
      />

      <main id="main-workspace" className="workspace-main">
        {apiError && (
          <div className="banner is-error" role="alert">
            <span>Backend error: {apiError}</span>
            <button type="button" className="btn" onClick={() => void loadInitialState(true)}>
              Retry Connection
            </button>
          </div>
        )}

        {snapshot && (
          <div
            className={`banner${
              snapshot.flight_state === "FAILSAFE_HOVER"
                ? " is-error"
                : snapshot.gps_denied
                  ? " is-warn"
                  : ""
            }`}
            role="status"
            aria-live="polite"
          >
            <span>{snapshot.status_message}</span>
            <span className="mono" style={{ fontSize: "0.8125rem" }}>
              GT ({snapshot.ground_truth.x.toFixed(1)}, {snapshot.ground_truth.y.toFixed(1)}) m |
              EKF ({snapshot.estimated_pose.x.toFixed(1)}, {snapshot.estimated_pose.y.toFixed(1)}) m
            </span>
          </div>
        )}

        {activeTab === "mission" && (
          <div
            id="panel-mission"
            role="tabpanel"
            aria-labelledby="tab-mission"
          >
            {loading && !snapshot ? (
              <div className="state-box" role="status">
                <strong>Connecting to AeroNav simulation backend...</strong>
                Loading initial occupancy grid, EKF state, and MAVLink v2 stream.
              </div>
            ) : !snapshot ? (
              <div className="state-box">
                <strong>No telemetry available.</strong>
                Start the FastAPI backend and press Retry Connection above.
              </div>
            ) : (
              <div style={{ display: "flex", flexDirection: "column", gap: "1rem" }}>
                <div className="mission-layout">
                  <div className="canvas-column">
                    <MissionCanvas
                      snapshot={snapshot}
                      busy={busy}
                      onUpdateObstacles={handleUpdateObstacles}
                      onUpdateWaypoints={handleUpdateWaypoints}
                      onClearObstacles={() => runAction(() => api.clearObstacles())}
                      onRestoreDefaultMap={() => runAction(() => api.resetMission(false))}
                    />
                  </div>
                  <div className="controls-column">
                    <NavigationControls
                      snapshot={snapshot}
                      busy={busy}
                      onStart={() => runAction(() => api.startMission())}
                      onPause={() => runAction(() => api.pauseMission())}
                      onStep={() => runAction(() => api.stepMission())}
                      onReset={() => runAction(() => api.resetMission(true))}
                      onPatchConfig={handlePatchConfig}
                    />
                  </div>
                </div>
                <MavlinkInspector packets={snapshot.recent_mavlink} />
              </div>
            )}
          </div>
        )}

        {activeTab === "perception" && (
          <div
            id="panel-perception"
            role="tabpanel"
            aria-labelledby="tab-perception"
          >
            <PerceptionPanel
              onObstaclesInjected={(snap) => applySnapshot(snap)}
              onJumpToMission={() => setActiveTab("mission")}
            />
          </div>
        )}

        {activeTab === "ros2" && (
          <div id="panel-ros2" role="tabpanel" aria-labelledby="tab-ros2">
            <Ros2TopologyTab />
          </div>
        )}

        {activeTab === "arm" && (
          <div id="panel-arm" role="tabpanel" aria-labelledby="tab-arm">
            <ArmPlannerPanel />
          </div>
        )}
      </main>

      <footer className="app-footer">
        <div className="footer-inner">
          <span>
            AeroNav Ground Control Console | 2D A* + VIO EKF + OpenCV/ONNX + MAVLink v2 + ROS 2 Humble
          </span>
          <span className="mono">Single-worker FastAPI container target (256 MB RAM budget)</span>
        </div>
      </footer>
    </div>
  );
}

export default App;
