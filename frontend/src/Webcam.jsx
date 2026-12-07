import { useState } from "react";
import { Camera, Square, RotateCcw } from "lucide-react";

const API = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

export default function Webcam() {

  const [running, setRunning] = useState(false);
  const [session, setSession] = useState(0);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  function startCamera() {
    setError("");
    setSession(Date.now());
    setRunning(true);
  }

  async function stopCamera() {

    setRunning(false);

    const response = await fetch(
      `${API}/webcam/stop`,
      { method: "POST" }
    );

    if (!response.ok) {
      throw new Error("Unable to stop camera.");
    }
  }

  async function handleStop() {
    setBusy(true);

    try {
      await stopCamera();
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function resetCamera() {

    setBusy(true);

    try {

      await stopCamera();

      await new Promise(
        resolve => setTimeout(resolve, 1500)
      );

      startCamera();

    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  return (

    <section className="panel webcam-panel">

      <div className="webcam-heading">

        <h3>Live AI Surveillance</h3>

        <span className={
          running ? "live-status" : "offline-status"
        }>
          {running ? "LIVE" : "OFFLINE"}
        </span>

      </div>

      <p className="webcam-description">
        Real-time object detection, tracking
        and directional counting.
      </p>

      <div className="webcam-screen">

        {running ? (

          <img
            src={`${API}/webcam?t=${session}`}
            alt="Live AI camera feed"
            onError={() => {
              setError("Camera stream unavailable.");
              setRunning(false);
            }}
          />

        ) : (

          <div className="placeholder">

            <Camera size={60} />

            <p>Camera is currently offline</p>

          </div>

        )}

      </div>

      <div className="camera-controls">

        <button
          className="primary-button"
          onClick={startCamera}
          disabled={running || busy}
        >
          <Camera size={18} />
          Start Camera
        </button>

        <button
          className="stop-button"
          onClick={handleStop}
          disabled={!running || busy}
        >
          <Square size={18} />
          Stop Camera
        </button>

        <button
          className="upload-button"
          onClick={resetCamera}
          disabled={!running || busy}
        >
          <RotateCcw size={18} />
          Reset Counters
        </button>

      </div>

      {error && <p className="error">{error}</p>}

    </section>

  );
}
