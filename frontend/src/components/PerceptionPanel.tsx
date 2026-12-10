import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api/client";
import type {
  PerceptionDetectResponse,
  PerceptionMode,
  PerceptionSampleInfo,
  SimulationSnapshot,
} from "../types/aeronav";

interface PerceptionPanelProps {
  onObstaclesInjected: (snap: SimulationSnapshot) => void;
  onJumpToMission: () => void;
}

export function PerceptionPanel({
  onObstaclesInjected,
  onJumpToMission,
}: PerceptionPanelProps) {
  const [samples, setSamples] = useState<PerceptionSampleInfo[]>([]);
  const [selectedSampleId, setSelectedSampleId] = useState<string>("warehouse_corridor");
  const [yoloAvailable, setYoloAvailable] = useState<boolean>(false);
  const [maxUploadBytes, setMaxUploadBytes] = useState<number>(2 * 1024 * 1024);
  const [mode, setMode] = useState<PerceptionMode>("opencv_contour");
  const [uploadedFile, setUploadedFile] = useState<File | null>(null);

  const [loadingSamples, setLoadingSamples] = useState<boolean>(true);
  const [samplesError, setSamplesError] = useState<string | null>(null);
  const [running, setRunning] = useState<boolean>(false);
  const [detectError, setDetectError] = useState<string | null>(null);
  const [result, setResult] = useState<PerceptionDetectResponse | null>(null);

  const [injecting, setInjecting] = useState<boolean>(false);
  const [injectMessage, setInjectMessage] = useState<string | null>(null);
  const [uploadPreviewUrl, setUploadPreviewUrl] = useState<string | null>(null);
  const [uploadPreviewError, setUploadPreviewError] = useState<boolean>(false);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const detectSeqRef = useRef<number>(0);
  const injectSeqRef = useRef<number>(0);
  const detectAbortRef = useRef<AbortController | null>(null);

  const resetDetectionState = () => {
    detectSeqRef.current += 1;
    injectSeqRef.current += 1;
    detectAbortRef.current?.abort();
    detectAbortRef.current = null;
    setRunning(false);
    setInjecting(false);
    setResult(null);
    setInjectMessage(null);
    setDetectError(null);
  };

  const clearUploadedFile = () => {
    setUploadedFile(null);
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
    resetDetectionState();
  };

  useEffect(() => {
    if (!uploadedFile) {
      setUploadPreviewUrl(null);
      setUploadPreviewError(false);
      return;
    }
    const objectUrl = URL.createObjectURL(uploadedFile);
    setUploadPreviewUrl(objectUrl);
    setUploadPreviewError(false);
    return () => {
      URL.revokeObjectURL(objectUrl);
    };
  }, [uploadedFile]);

  useEffect(() => {
    return () => {
      detectSeqRef.current += 1;
      injectSeqRef.current += 1;
      detectAbortRef.current?.abort();
      detectAbortRef.current = null;
    };
  }, []);

  const samplesReqSeqRef = useRef<number>(0);

  const loadSamples = useCallback(async () => {
    const reqId = ++samplesReqSeqRef.current;
    setLoadingSamples(true);
    setSamplesError(null);
    try {
      const info = await api.getPerceptionSamples();
      if (reqId !== samplesReqSeqRef.current) return;
      setSamples(info.samples);
      setYoloAvailable(info.yolo_model_available);
      setMaxUploadBytes(info.max_upload_bytes);
      if (info.samples.length > 0) {
        setSelectedSampleId(info.samples[0].id);
      }
    } catch (err) {
      if (reqId !== samplesReqSeqRef.current) return;
      setSamplesError(
        err instanceof Error ? err.message : "Failed to load built-in aerial sample scenes."
      );
    } finally {
      if (reqId === samplesReqSeqRef.current) {
        setLoadingSamples(false);
      }
    }
  }, []);

  useEffect(() => {
    void loadSamples();
    return () => {
      samplesReqSeqRef.current += 1;
    };
  }, [loadSamples]);

  const handleRunDetection = async (overrideMode?: PerceptionMode) => {
    const activeMode = overrideMode ?? mode;
    const reqId = ++detectSeqRef.current;
    injectSeqRef.current += 1;
    detectAbortRef.current?.abort();
    const controller = new AbortController();
    detectAbortRef.current = controller;

    setRunning(true);
    setInjecting(false);
    setResult(null);
    setDetectError(null);
    setInjectMessage(null);
    try {
      if (uploadedFile && uploadedFile.size > maxUploadBytes) {
        throw new Error(
          `Selected file exceeds the ${(maxUploadBytes / (1024 * 1024)).toFixed(0)} MB memory guard.`
        );
      }
      const response = await api.runPerceptionDetect({
        mode: activeMode,
        sampleId: uploadedFile ? undefined : selectedSampleId,
        file: uploadedFile ?? undefined,
        signal: controller.signal,
      });
      if (reqId !== detectSeqRef.current) {
        return;
      }
      setResult(response);
      if (activeMode === "yolo_onnx") {
        setYoloAvailable(response.model_available);
      }
    } catch (err) {
      if (reqId !== detectSeqRef.current) {
        return;
      }
      if (err instanceof DOMException && err.name === "AbortError") {
        return;
      }
      setDetectError(err instanceof Error ? err.message : "Perception inference failed.");
    } finally {
      if (reqId === detectSeqRef.current) {
        if (detectAbortRef.current === controller) {
          detectAbortRef.current = null;
        }
        setRunning(false);
      }
    }
  };

  const handleInjectToGrid = async () => {
    if (!result || result.projected_cells.length === 0) {
      return;
    }
    const reqId = ++injectSeqRef.current;
    setInjecting(true);
    setDetectError(null);
    try {
      const snap = await api.injectPerceptionObstacles(
        result.projected_cells,
        result.source_name
      );
      if (reqId !== injectSeqRef.current) {
        return;
      }
      onObstaclesInjected(snap);
      setInjectMessage(
        `Injected ${result.projected_cells.length} obstacle cells. A* replanned in ${snap.replan_ms.toFixed(2)} ms (${snap.path_reachable ? `${snap.path_length_m.toFixed(1)} m path` : "path blocked: failsafe hover"}).`
      );
    } catch (err) {
      if (reqId !== injectSeqRef.current) {
        return;
      }
      setDetectError(err instanceof Error ? err.message : "Failed to inject obstacles into grid.");
    } finally {
      if (reqId === injectSeqRef.current) {
        setInjecting(false);
      }
    }
  };

  const selectedSample = samples.find((item) => item.id === selectedSampleId);

  return (
    <div className="perception-grid">
      {/* Left column: scene picker, file upload, and mode controls */}
      <section className="panel" aria-labelledby="perception-input-heading">
        <div className="panel-header">
          <div>
            <h2 id="perception-input-heading" className="panel-title">
              Perception Input &amp; Detector Mode
            </h2>
            <p className="panel-subtitle">
              Serialized behind Semaphore(1) and 640 px cap for 1 GB VPS memory safety.
            </p>
          </div>
        </div>

        <div className="control-section">
          <h3 className="control-heading">1. Choose Detector Backend</h3>
          <div className="btn-group" role="group" aria-label="Detector backend">
            <button
              type="button"
              className={`btn${mode === "opencv_contour" ? " btn-active" : ""}`}
              aria-pressed={mode === "opencv_contour"}
              onClick={() => {
                if (mode !== "opencv_contour") {
                  setMode("opencv_contour");
                  resetDetectionState();
                }
              }}
            >
              OpenCV Contour Mask
            </button>
            <button
              type="button"
              className={`btn${mode === "yolo_onnx" ? " btn-active" : ""}`}
              aria-pressed={mode === "yolo_onnx"}
              onClick={() => {
                if (mode !== "yolo_onnx") {
                  setMode("yolo_onnx");
                  resetDetectionState();
                }
              }}
            >
              YOLOv8 ONNX (cv2.dnn)
            </button>
          </div>
          <p className="panel-subtitle" style={{ marginTop: 0 }}>
            YOLOv8n ONNX status:{" "}
            <strong className="mono">
              {yoloAvailable ? "Model loaded" : "Not bundled (run scripts/fetch_model.py)"}
            </strong>
          </p>
        </div>

        <div className="control-section">
          <h3 className="control-heading">2. Built-in Synthetic Aerial Scenes</h3>
          {loadingSamples ? (
            <div className="state-box" role="status">
              <strong>Loading built-in sample scenes...</strong>
              Fetching metadata for the local aerial obstacle fixtures.
            </div>
          ) : samplesError ? (
            <div className="banner is-error" role="alert">
              <span>{samplesError}</span>
              <button type="button" className="btn" onClick={() => void loadSamples()}>
                Retry
              </button>
            </div>
          ) : (
            <div className="sample-list">
              {samples.map((s) => {
                const isSelected = !uploadedFile && selectedSampleId === s.id;
                return (
                  <button
                    key={s.id}
                    type="button"
                    className={`sample-card${isSelected ? " is-selected" : ""}`}
                    aria-pressed={isSelected}
                    onClick={() => {
                      if (uploadedFile || selectedSampleId !== s.id) {
                        setUploadedFile(null);
                        if (fileInputRef.current) {
                          fileInputRef.current.value = "";
                        }
                        setSelectedSampleId(s.id);
                        resetDetectionState();
                      }
                    }}
                  >
                    <span className="sample-card-title">{s.title}</span>
                    <span className="sample-card-desc">{s.description}</span>
                    <span className="mono" style={{ fontSize: "0.75rem", color: "var(--ink-muted)" }}>
                      {s.width}x{s.height} PNG
                    </span>
                  </button>
                );
              })}
            </div>
          )}
        </div>

        <div className="control-section">
          <h3 className="control-heading">3. Or Upload Custom Frame (max 2 MB)</h3>
          <div className="upload-zone">
            <label htmlFor="perception-file-input" className="switch-label">
              Upload PNG, JPEG, or WebP aerial image
            </label>
            <input
              ref={fileInputRef}
              id="perception-file-input"
              type="file"
              accept="image/png,image/jpeg,image/webp"
              className="file-input"
              onChange={(e) => {
                const chosen = e.target.files?.[0] ?? null;
                setUploadedFile(chosen);
                resetDetectionState();
              }}
            />
            {uploadedFile && (
              <div className="btn-group" style={{ alignItems: "center" }}>
                <span className="mono" style={{ fontSize: "0.8rem" }}>
                  Selected: {uploadedFile.name} ({(uploadedFile.size / 1024).toFixed(1)} KB)
                </span>
                <button
                  type="button"
                  className="btn"
                  onClick={clearUploadedFile}
                >
                  Clear Upload
                </button>
              </div>
            )}
          </div>
        </div>

        <div className="btn-group">
          <button
            type="button"
            className="btn btn-primary"
            disabled={running}
            onClick={() => void handleRunDetection()}
          >
            {running ? "Running OpenCV Detection..." : "Run Obstacle Detection"}
          </button>
        </div>
      </section>

      {/* Right column: annotated output, detections list, and A* injection */}
      <section className="panel" aria-labelledby="perception-output-heading">
        <div className="panel-header">
          <div>
            <h2 id="perception-output-heading" className="panel-title">
              Detection Output &amp; Grid Projection
            </h2>
            <p className="panel-subtitle">
              Inspect annotated obstacle boxes and project them directly into the live A* occupancy grid.
            </p>
          </div>
          {result && (
            <span className="tag-chip mono is-teal">{result.inference_ms.toFixed(2)} ms</span>
          )}
        </div>

        {detectError && (
          <div className="banner is-error" role="alert" style={{ marginBottom: "0.875rem" }}>
            <span>{detectError}</span>
          </div>
        )}

        {result && !result.model_available && (
          <div className="banner is-warn" role="status" style={{ marginBottom: "0.875rem" }}>
            <span>{result.note}</span>
            <button
              type="button"
              className="btn btn-primary"
              onClick={() => {
                setMode("opencv_contour");
                void handleRunDetection("opencv_contour");
              }}
            >
              Run OpenCV Contour Mode
            </button>
          </div>
        )}

        {injectMessage && (
          <div className="banner" role="status" style={{ marginBottom: "0.875rem" }}>
            <span>{injectMessage}</span>
            <button type="button" className="btn btn-primary" onClick={onJumpToMission}>
              View Replanned Map
            </button>
          </div>
        )}

        {running ? (
          <div className="state-box" role="status">
            <strong>Processing frame through OpenCV pipeline...</strong>
            Running Canny/Lab segmentation or cv2.dnn ONNX forward pass on CPU.
          </div>
        ) : !result ? (
          <div style={{ display: "flex", flexDirection: "column", gap: "0.75rem" }}>
            {uploadedFile && uploadPreviewUrl && !uploadPreviewError ? (
              <div className="frame-preview-box">
                <img
                  src={uploadPreviewUrl}
                  alt={`Input preview for uploaded frame ${uploadedFile.name}`}
                  width={480}
                  height={360}
                  className="frame-preview-img"
                  onError={() => setUploadPreviewError(true)}
                />
              </div>
            ) : !uploadedFile && !samplesError && selectedSampleId ? (
              <div className="frame-preview-box">
                <img
                  src={`/api/perception/sample-image/${selectedSampleId}`}
                  alt={`Input preview for sample scene ${selectedSampleId}`}
                  width={selectedSample?.width ?? 480}
                  height={selectedSample?.height ?? 360}
                  className="frame-preview-img"
                />
              </div>
            ) : null}
            <div className="state-box">
              <strong>No frame analyzed yet.</strong>
              {uploadedFile
                ? uploadPreviewError
                  ? `Uploaded file "${uploadedFile.name}" could not be previewed by the browser. Click Run Obstacle Detection to validate it with OpenCV.`
                  : `Uploaded frame "${uploadedFile.name}" is ready. Click Run Obstacle Detection to extract obstacle bounding boxes.`
                : "Inspect the selected aerial input frame above or upload your own image, then click Run Obstacle Detection."}
            </div>
          </div>
        ) : (
          <>
            <div className="frame-preview-box">
              <img
                src={`data:image/png;base64,${result.annotated_image_base64}`}
                alt={`Annotated obstacle detection frame for ${result.source_name}`}
                width={result.image_width}
                height={result.image_height}
                className="frame-preview-img"
              />
            </div>

            <div className="btn-group" style={{ marginTop: "0.875rem", alignItems: "center" }}>
              <button
                type="button"
                className="btn btn-primary"
                disabled={injecting || result.projected_cells.length === 0}
                onClick={() => void handleInjectToGrid()}
              >
                {injecting
                  ? "Injecting..."
                  : `Inject ${result.projected_cells.length} Detected Obstacle Cells into A* Grid`}
              </button>
              <span className="panel-subtitle" style={{ margin: 0 }}>
                {result.note}
              </span>
            </div>

            {result.detections.length === 0 ? (
              <div className="state-box" style={{ marginTop: "0.875rem" }}>
                <strong>Zero obstacles detected in this frame.</strong>
                Try another sample scene or switch detector mode.
              </div>
            ) : (
              <div className="table-scroll" style={{ marginTop: "0.875rem" }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th scope="col">#</th>
                      <th scope="col">Class Label</th>
                      <th scope="col">Confidence</th>
                      <th scope="col">Bounding Box (px)</th>
                      <th scope="col">Frame Area</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.detections.map((d, i) => (
                      <tr key={`${d.label}-${d.x1}-${d.y1}-${i}`}>
                        <td className="mono">{i + 1}</td>
                        <td className="mono">{d.label}</td>
                        <td className="mono">{(d.confidence * 100).toFixed(1)}%</td>
                        <td className="mono">
                          [{d.x1}, {d.y1}] to [{d.x2}, {d.y2}]
                        </td>
                        <td className="mono">{(d.area_ratio * 100).toFixed(1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </>
        )}
      </section>
    </div>
  );
}
