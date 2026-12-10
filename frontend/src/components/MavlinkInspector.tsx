import { useState } from "react";
import { api } from "../api/client";
import type { MavlinkPacket } from "../types/aeronav";

interface MavlinkInspectorProps {
  packets: MavlinkPacket[];
}

const MESSAGE_FILTERS = [
  "ALL",
  "HEARTBEAT",
  "LOCAL_POSITION_NED",
  "SET_POSITION_TARGET_LOCAL_NED",
  "STATUSTEXT",
  "MISSION_ITEM_INT",
] as const;

const PRIORITY_FIELDS: Record<string, string[]> = {
  HEARTBEAT: ["type", "autopilot", "base_mode", "custom_mode", "system_status"],
  LOCAL_POSITION_NED: ["x", "y", "z", "vx", "vy", "vz"],
  SET_POSITION_TARGET_LOCAL_NED: ["x", "y", "z", "vx", "vy", "yaw"],
  STATUSTEXT: ["severity", "text"],
  MISSION_ITEM_INT: ["seq", "command", "x", "y", "z", "current"],
};

function formatFields(pkt: MavlinkPacket): string {
  const preferred = PRIORITY_FIELDS[pkt.name];
  if (preferred) {
    const selected = preferred
      .filter((k) => k in pkt.fields && pkt.fields[k] !== null)
      .map((k) => `${k}=${String(pkt.fields[k])}`);
    if (selected.length > 0) {
      return selected.join("  ");
    }
  }
  const entries = Object.entries(pkt.fields).slice(0, 6);
  return entries.map(([k, v]) => `${k}=${String(v)}`).join("  ");
}

export function MavlinkInspector({ packets }: MavlinkInspectorProps) {
  const [filter, setFilter] = useState<string>("ALL");
  const [exportStatus, setExportStatus] = useState<string | null>(null);
  const [exportError, setExportError] = useState<string | null>(null);
  const [exporting, setExporting] = useState(false);

  const visiblePackets =
    filter === "ALL" ? packets : packets.filter((pkt) => pkt.name === filter);

  const handleExportQgc = async () => {
    setExporting(true);
    setExportError(null);
    setExportStatus(null);
    try {
      const jsonText = await api.downloadQgcPlan();
      const parsed = JSON.parse(jsonText) as { mission?: { items?: unknown[] } };
      const count = parsed.mission?.items?.length ?? 0;
      setExportStatus(`Downloaded aeronav_mission.plan (${count} mission items for QGroundControl).`);
    } catch (err) {
      setExportError(err instanceof Error ? err.message : "Unable to export QGC plan.");
    } finally {
      setExporting(false);
    }
  };

  return (
    <section className="panel" aria-labelledby="mavlink-inspector-heading">
      <div className="panel-header">
        <div>
          <h2 id="mavlink-inspector-heading" className="panel-title">
            Live MAVLink v2 Packet Inspector (pymavlink)
          </h2>
          <p className="panel-subtitle">
            Real binary 0xFD frames serialized and CRC-decoded per tick, plus QGroundControl mission export.
          </p>
        </div>

        <div className="btn-group">
          <label htmlFor="mavlink-filter" className="sr-only">
            Filter MAVLink message type
          </label>
          <select
            id="mavlink-filter"
            className="select-input"
            value={filter}
            onChange={(e) => setFilter(e.target.value)}
          >
            {MESSAGE_FILTERS.map((name) => (
              <option key={name} value={name}>
                {name === "ALL" ? "All MAVLink v2 messages" : name}
              </option>
            ))}
          </select>

          <button
            type="button"
            className="btn btn-primary"
            disabled={exporting}
            onClick={() => void handleExportQgc()}
          >
            {exporting ? "Exporting..." : "Export QGroundControl .plan"}
          </button>
        </div>
      </div>

      {exportStatus && (
        <div className="banner" role="status" style={{ marginBottom: "0.75rem" }}>
          <span>{exportStatus}</span>
        </div>
      )}
      {exportError && (
        <div className="banner is-error" role="alert" style={{ marginBottom: "0.75rem" }}>
          <span>{exportError}</span>
        </div>
      )}

      {visiblePackets.length === 0 ? (
        <div className="state-box">
          <strong>No MAVLink packets match this filter yet.</strong>
          Start or step the mission to emit live {filter === "ALL" ? "telemetry" : filter} frames, or switch filter back to All.
        </div>
      ) : (
        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th scope="col">Seq</th>
                <th scope="col">Msg ID / Type</th>
                <th scope="col">Frame</th>
                <th scope="col">Decoded Payload Fields</th>
                <th scope="col">Wire Hex (0xFD)</th>
              </tr>
            </thead>
            <tbody>
              {visiblePackets.slice(0, 14).map((pkt, idx) => (
                <tr key={`${pkt.timestamp_ms}-${pkt.seq}-${pkt.msgid}-${idx}`}>
                  <td className="mono">{pkt.seq}</td>
                  <td>
                    <span
                      className={`tag-chip mono ${
                        pkt.name === "STATUSTEXT"
                          ? "is-warn"
                          : pkt.name === "HEARTBEAT"
                            ? "is-teal"
                            : ""
                      }`}
                    >
                      #{pkt.msgid} {pkt.name}
                    </span>
                  </td>
                  <td className="mono">
                    {pkt.magic_hex} / {pkt.frame_size_bytes} B
                  </td>
                  <td className="mono" style={{ fontSize: "0.76rem" }}>
                    {formatFields(pkt)}
                  </td>
                  <td className="mono hex-snippet">
                    {pkt.raw_hex.length > 34 ? `${pkt.raw_hex.slice(0, 34)}...` : pkt.raw_hex}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
