import { useState, useEffect } from "react";
import {
  Video, Upload, Download, Activity
} from "lucide-react";

const API = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

export default function VideoAnalytics() {

  const [file, setFile] = useState(null);
  const [jobId, setJobId] = useState(null);
  const [progress, setProgress] = useState(0);
  const [status, setStatus] = useState("idle");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");

  async function uploadVideo() {

    if (!file) return;

    setStatus("uploading");
    setProgress(0);
    setResult(null);
    setError("");
    setJobId(null);

    const formData = new FormData();
    formData.append("file", file);

    try {

      const response = await fetch(
        `${API}/video/upload`,
        {
          method: "POST",
          body: formData
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || "Upload failed."
        );
      }

      setJobId(data.job_id);
      setStatus("processing");

    } catch (err) {

      setError(err.message);
      setStatus("failed");
    }
  }

  useEffect(() => {

    if (!jobId || status !== "processing") return;

    let active = true;
    let timer;

    async function checkStatus() {

      try {

        const response = await fetch(
          `${API}/video/status/${jobId}`
        );

        if (!response.ok) {
          throw new Error("Unable to check video status.");
        }

        const data = await response.json();

        if (!active) return;

        setProgress(data.progress);

        if (data.status === "completed") {

          setResult(data.result);
          setStatus("completed");

        } else if (data.status === "failed") {

          setError(data.error);
          setStatus("failed");

        } else {

          timer = setTimeout(checkStatus, 1000);
        }

      } catch (err) {

        if (active) {
          setError(err.message);
          setStatus("failed");
        }
      }
    }

    checkStatus();

    return () => {
      active = false;
      clearTimeout(timer);
    };

  }, [jobId, status]);

  const busy =
    status === "uploading" ||
    status === "processing";

  function exportCSV() {

    if (!result) return;

    const rows = [
      "Object,Unique IDs,Up,Down",
      ...Object.entries(result.object_counts)
        .map(([name, count]) =>
          `${name},${count},${result.up_counts[name] || 0},${result.down_counts[name] || 0}`
        )
    ];

    const blob = new Blob(
      [rows.join("\n")],
      { type: "text/csv" }
    );

    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");

    link.href = url;
    link.download = "video-analytics.csv";
    link.click();

    URL.revokeObjectURL(url);
  }

  return (

    <section className="panel video-panel">

      <h3>Advanced Video Analytics</h3>

      <p className="webcam-description">
        Upload videos for AI-powered object
        tracking and directional counting.
      </p>

      <label className="upload-button">

        <Upload size={18} />

        {file ? file.name : "Choose Video"}

        <input
          type="file"
          accept=".mp4,.mov,.avi"
          disabled={busy}
          hidden
          onChange={e => {
            setFile(e.target.files[0]);
            setResult(null);
            setStatus("idle");
            setProgress(0);
            setError("");
          }}
        />

      </label>

      <button
        className="primary-button"
        disabled={!file || busy}
        onClick={uploadVideo}
      >

        <Video size={18} />

        {busy
          ? "Processing Video..."
          : "Analyze Video"}

      </button>

      {busy && (

        <div className="video-progress">

          <p>
            {status === "uploading"
              ? "Uploading..."
              : `Processing: ${progress}%`}
          </p>

          <div className="bar">

            <div style={{
              width: `${progress}%`
            }} />

          </div>

        </div>

      )}

      {error && <p className="error">{error}</p>}

      {result && (

        <>

          <div className="metrics">

            <div className="metric">
              <p>Unique Track IDs</p>
              <strong>{result.total_objects}</strong>
            </div>

            <div className="metric">
              <p>Total Crossings</p>
              <strong>{result.total_crossings}</strong>
            </div>

            <div className="metric">
              <p>Processing Speed</p>
              <strong>{result.average_fps} FPS</strong>
            </div>

            <div className="metric">
              <p>Processing Time</p>
              <strong>{result.processing_time}s</strong>
            </div>

          </div>

          <video
            className="processed-video"
            controls
            src={`${API}/video/result/${jobId}`}
          />

          <h3>Video Detection Report</h3>

          <table>

            <thead>
              <tr>
                <th>Object</th>
                <th>Unique IDs</th>
                <th>UP</th>
                <th>DOWN</th>
              </tr>
            </thead>

            <tbody>

              {Object.entries(result.object_counts)
                .map(([name, count]) => (

                  <tr key={name}>
                    <td>{name}</td>
                    <td>{count}</td>
                    <td>{result.up_counts[name] || 0}</td>
                    <td>{result.down_counts[name] || 0}</td>
                  </tr>

              ))}

            </tbody>

          </table>

          <button
            className="primary-button"
            onClick={() => {
              window.location.href =
                `${API}/video/download/${jobId}`;
            }}
          >

            <Download size={18} />
            Download Processed Video

          </button>

          <button
            className="upload-button"
            onClick={exportCSV}
          >

            <Activity size={18} />
            Export Analytics CSV

          </button>

        </>

      )}

    </section>

  );
}
