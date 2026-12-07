
import { useState } from "react";
import VideoAnalytics from "./VideoAnalytics";
import Webcam from "./Webcam";
import {
  ScanLine, Upload, Cpu, Activity,
  Clock, Target, Download, ImageIcon
} from "lucide-react";
import "./App.css";


const API = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  function handleFile(e) {
    const selected = e.target.files[0];
    if (!selected) return;

    if (preview) URL.revokeObjectURL(preview);

    setFile(selected);
    setPreview(URL.createObjectURL(selected));
    setResult(null);
    setError("");
  }

  async function detectObjects() {
    if (!file) return;

    setLoading(true);
    setError("");
    setResult(null);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch(`${API}/detect`, {
        method: "POST",
        body: formData
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : "Detection failed."
        );
      }

      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  function downloadReport() {
    if (!result) return;

    const rows = [
      "Object,Confidence (%)",
      ...result.detections.map(
        d => `${d.object},${d.confidence}`
      )
    ];

    const blob = new Blob(
      [rows.join("\n")],
      { type: "text/csv" }
    );

    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");

    link.href = url;
    link.download = "visiontrack-report.csv";
    link.click();

    URL.revokeObjectURL(url);
  }

  return (
    <div className="app">
      <header>
        <div className="brand">
          <ScanLine size={32} />
          <div>
            <h1>VisionTrack AI</h1>
            <p>Intelligent Computer Vision Platform</p>
          </div>
        </div>
        <span className="status">
          YOLO11 ENGINE
        </span>
      </header>

      <main>
        <section className="intro">
          <span className="eyebrow">
            COMPUTER VISION / ANALYTICS
          </span>
          <h2>See beyond the image.</h2>
          <p>
            AI-powered object detection and
            intelligent visual analytics.
          </p>
        </section>

        <div className="metrics">
          <Metric
            icon={<Target />}
            label="Objects detected"
            value={result?.total_objects ?? "--"}
          />
          <Metric
            icon={<Clock />}
            label="Processing time"
            value={result
              ? `${result.processing_time_ms} ms`
              : "--"}
          />
          <Metric
            icon={<Cpu />}
            label="Processing device"
            value={result?.device.toUpperCase() ?? "--"}
          />
          <Metric
            icon={<Activity />}
            label="Model"
            value="YOLO11n"
          />
        </div>

        <div className="workspace">
          <section className="panel">
            <h3>Original Image</h3>

            <div className="image-area">
              {preview ? (
                <img src={preview} alt="Original" />
              ) : (
                <div className="placeholder">
                  <ImageIcon size={48} />
                  <p>Upload an image to begin</p>
                </div>
              )}
            </div>

            <label className="upload-button">
              <Upload size={18} />
              Choose Image
              <input
                type="file"
                accept="image/jpeg,image/png,image/webp"
                onChange={handleFile}
                disabled={loading}
                hidden
              />
            </label>

            <button
              className="primary-button"
              onClick={detectObjects}
              disabled={!file || loading}
            >
              <ScanLine size={18} />
              {loading
                ? "Analyzing image..."
                : "Detect Objects"}
            </button>

            {error && (
              <p className="error">{error}</p>
            )}
          </section>

          <section className="panel">
            <h3>AI Detection Results</h3>

            <div className="image-area">
              {result ? (
                <img
                  src={`data:image/jpeg;base64,${result.image}`}
                  alt="Detected objects"
                />
              ) : (
                <div className="placeholder">
                  <ScanLine size={48} />
                  <p>Detection results appear here</p>
                </div>
              )}
            </div>

            {result && (
              <button
                className="upload-button"
                onClick={downloadReport}
              >
                <Download size={18} />
                Export CSV Report
              </button>
            )}
          </section>
        </div>

        {result && (
          <div className="workspace analytics">
            <section className="panel">
              <h3>Object Distribution</h3>

              {Object.entries(result.object_counts)
                .map(([name, count]) => (
                  <div className="distribution" key={name}>
                    <div className="distribution-label">
                      <span>{name}</span>
                      <strong>{count}</strong>
                    </div>
                    <div className="bar">
                      <div style={{
                        width: `${count /
                          result.total_objects * 100}%`
                      }} />
                    </div>
                  </div>
              ))}

              {result.total_objects === 0 && (
                <p>No objects detected.</p>
              )}
            </section>

            <section className="panel">
              <h3>Detection Details</h3>

              <table>
                <thead>
                  <tr>
                    <th>Object</th>
                    <th>Confidence</th>
                  </tr>
                </thead>
                <tbody>
                  {result.detections.map((d, i) => (
                    <tr key={i}>
                      <td>{d.object}</td>
                      <td>{d.confidence}%</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
          </div>
        )}
        <Webcam />
        <VideoAnalytics />
      </main>

      <footer>
        VisionTrack AI | Powered by YOLO11,
        PyTorch, OpenCV and FastAPI
      </footer>
    </div>
  );
}

function Metric({ icon, label, value }) {
  return (
    <div className="metric">
      <div className="metric-icon">{icon}</div>
      <p>{label}</p>
      <strong>{value}</strong>
    </div>
  );
}

export default App;
