import type {
  ArmPlanRequest,
  ArmPlanResponse,
  GridCell,
  HealthResponse,
  MissionConfigPatch,
  PerceptionDetectResponse,
  PerceptionMode,
  PerceptionSamplesResponse,
  SimulationSnapshot,
} from "../types/aeronav";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const parsed = (await res.json()) as { detail?: string };
      if (parsed.detail) {
        detail = parsed.detail;
      }
    } catch {
      const fallback = await res.text();
      if (fallback) {
        detail = fallback.slice(0, 160);
      }
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const api = {
  getHealth(): Promise<HealthResponse> {
    return requestJson<HealthResponse>("/health");
  },

  getMissionState(): Promise<SimulationSnapshot> {
    return requestJson<SimulationSnapshot>("/api/mission/state");
  },

  startMission(): Promise<SimulationSnapshot> {
    return requestJson<SimulationSnapshot>("/api/mission/start", { method: "POST" });
  },

  pauseMission(): Promise<SimulationSnapshot> {
    return requestJson<SimulationSnapshot>("/api/mission/pause", { method: "POST" });
  },

  stepMission(): Promise<SimulationSnapshot> {
    return requestJson<SimulationSnapshot>("/api/mission/step", { method: "POST" });
  },

  resetMission(keepObstacles: boolean): Promise<SimulationSnapshot> {
    return requestJson<SimulationSnapshot>(
      `/api/mission/reset?keep_obstacles=${keepObstacles ? "true" : "false"}`,
      { method: "POST" }
    );
  },

  patchConfig(patch: MissionConfigPatch): Promise<SimulationSnapshot> {
    return requestJson<SimulationSnapshot>("/api/mission/config", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
  },

  updateObstacles(cells: GridCell[], occupied: boolean): Promise<SimulationSnapshot> {
    return requestJson<SimulationSnapshot>("/api/mission/obstacles", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cells, occupied }),
    });
  },

  clearObstacles(): Promise<SimulationSnapshot> {
    return requestJson<SimulationSnapshot>("/api/mission/obstacles", { method: "DELETE" });
  },

  updateWaypoints(payload: { start?: GridCell; goal?: GridCell }): Promise<SimulationSnapshot> {
    return requestJson<SimulationSnapshot>("/api/mission/waypoints", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },

  async downloadQgcPlan(): Promise<string> {
    const res = await fetch("/api/mission/qgc-plan");
    if (!res.ok) {
      throw new Error(`Failed to export QGC mission plan (HTTP ${res.status})`);
    }
    const text = await res.text();
    const blob = new Blob([text], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "aeronav_mission.plan";
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
    return text;
  },

  getArmDemoScene(seed: number): Promise<ArmPlanRequest> {
    return requestJson<ArmPlanRequest>(`/api/arm/demo-scene?seed=${encodeURIComponent(seed)}`);
  },

  planArm(scene: ArmPlanRequest): Promise<ArmPlanResponse> {
    return requestJson<ArmPlanResponse>("/api/arm/plan", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(scene),
    });
  },

  getPerceptionSamples(): Promise<PerceptionSamplesResponse> {
    return requestJson<PerceptionSamplesResponse>("/api/perception/samples");
  },

  runPerceptionDetect(params: {
    mode: PerceptionMode;
    sampleId?: string;
    file?: File;
    signal?: AbortSignal;
  }): Promise<PerceptionDetectResponse> {
    const form = new FormData();
    form.append("mode", params.mode);
    if (params.file) {
      form.append("file", params.file);
    } else if (params.sampleId) {
      form.append("sample_id", params.sampleId);
    }
    return requestJson<PerceptionDetectResponse>("/api/perception/detect", {
      method: "POST",
      body: form,
      signal: params.signal,
    });
  },

  injectPerceptionObstacles(
    cells: GridCell[],
    sourceLabel: string
  ): Promise<SimulationSnapshot> {
    return requestJson<SimulationSnapshot>("/api/perception/inject", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cells, source_label: sourceLabel }),
    });
  },

  telemetryWsUrl(): string {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    return `${proto}//${window.location.host}/ws/telemetry`;
  },
};
