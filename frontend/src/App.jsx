import React, { useEffect, useRef, useState } from "react";
import { apiRequest, clearToken, downloadAttendanceCsv, getToken, setToken } from "./api";

export default function App() {
  const [user, setUser] = useState(null);
  const [view, setView] = useState("dashboard"); // dashboard | add-camera | add-person
  const [cameras, setCameras] = useState([]);
  const [persons, setPersons] = useState([]);
  const [attendance, setAttendance] = useState([]);
  const [dateFilter, setDateFilter] = useState(() => new Date().toISOString().slice(0, 10));

  // Auth form state
  const [isSignup, setIsSignup] = useState(false);
  const [authForm, setAuthForm] = useState({ name: "", email: "", password: "" });
  const [authError, setAuthError] = useState("");

  // Add camera state
  const [camForm, setCamForm] = useState({ name: "Main Gate", rtsp_url: "" });
  const [camError, setCamError] = useState("");
  const [camBusy, setCamBusy] = useState(false);

  // Add person + enrollment state
  const [personForm, setPersonForm] = useState({ name: "", employee_code: "" });
  const [createdPerson, setCreatedPerson] = useState(null);
  const [enrollResults, setEnrollResults] = useState([]);
  const [personError, setPersonError] = useState("");
  const [webcamOpen, setWebcamOpen] = useState(false);
  const [capturedFiles, setCapturedFiles] = useState([]);
  const videoRef = useRef(null);

  async function loadAll() {
    const [me, cams, ppl, att] = await Promise.all([
      apiRequest("/auth/me"),
      apiRequest("/cameras"),
      apiRequest("/persons"),
      apiRequest(`/attendance?date=${encodeURIComponent(dateFilter)}`),
    ]);
    setUser(me);
    setCameras(cams);
    setPersons(ppl);
    setAttendance(att);
    if (cams.length === 0) setView("add-camera");
  }

  useEffect(() => {
    if (getToken()) {
      loadAll().catch(() => {
        clearToken();
        setUser(null);
      });
    }
  }, []);

  // WebSocket live attendance updates
  useEffect(() => {
    if (!user) return;
    const token = getToken();
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(`${proto}//${window.location.host}/ws/attendance?token=${encodeURIComponent(token)}`);
    ws.onmessage = () => {
      apiRequest(`/attendance?date=${encodeURIComponent(dateFilter)}`).then(setAttendance).catch(() => {});
    };
    return () => ws.close();
  }, [user, dateFilter]);

  async function handleAuth(e) {
    e.preventDefault();
    setAuthError("");
    try {
      const path = isSignup ? "/auth/signup" : "/auth/login";
      const body = isSignup ? authForm : { email: authForm.email, password: authForm.password };
      const data = await apiRequest(path, { method: "POST", body: JSON.stringify(body) });
      setToken(data.access_token);
      await loadAll();
    } catch (err) {
      setAuthError(err.message);
    }
  }

  async function handleAddCamera(e) {
    e.preventDefault();
    setCamError("");
    setCamBusy(true);
    try {
      await apiRequest("/cameras", { method: "POST", body: JSON.stringify(camForm) });
      setCamForm({ name: "", rtsp_url: "" });
      await loadAll();
      setView(persons.length === 0 ? "add-person" : "dashboard");
    } catch (err) {
      setCamError(err.message);
    } finally {
      setCamBusy(false);
    }
  }

  async function handleCreatePerson(e) {
    e.preventDefault();
    setPersonError("");
    try {
      const p = await apiRequest("/persons", { method: "POST", body: JSON.stringify(personForm) });
      setCreatedPerson(p);
      setEnrollResults([]);
      setCapturedFiles([]);
      setPersonForm({ name: "", employee_code: "" });
      await loadAll();
    } catch (err) {
      setPersonError(err.message);
    }
  }

  async function uploadFiles(fileList) {
    if (!createdPerson || fileList.length === 0) return;
    const form = new FormData();
    for (const f of fileList) form.append("files", f);
    const res = await apiRequest(`/persons/${createdPerson.id}/images`, { method: "POST", body: form });
    setEnrollResults((prev) => [...prev, ...res.results]);
    await loadAll();
  }

  async function startWebcam() {
    setWebcamOpen(true);
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    if (videoRef.current) videoRef.current.srcObject = stream;
  }

  function captureWebcamFrame() {
    const video = videoRef.current;
    if (!video) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    canvas.toBlob((blob) => {
      if (!blob) return;
      const file = new File([blob], `webcam-${Date.now()}.jpg`, { type: "image/jpeg" });
      setCapturedFiles((prev) => [...prev, file]);
    }, "image/jpeg");
  }

  async function toggleCamera(cam) {
    const action = cam.is_active ? "stop" : "start";
    await apiRequest(`/cameras/${cam.id}/${action}`, { method: "POST" });
    await loadAll();
  }

  if (!user) {
    return (
      <div className="container">
        <div className="card auth-box">
          <h2>{isSignup ? "Create AttendIQ Account" : "Sign In to AttendIQ"}</h2>
          <form onSubmit={handleAuth}>
            {isSignup && (
              <>
                <label>Name</label>
                <input required value={authForm.name} onChange={(e) => setAuthForm({ ...authForm, name: e.target.value })} />
              </>
            )}
            <label>Email</label>
            <input type="email" required value={authForm.email} onChange={(e) => setAuthForm({ ...authForm, email: e.target.value })} />
            <label>Password</label>
            <input type="password" required value={authForm.password} onChange={(e) => setAuthForm({ ...authForm, password: e.target.value })} />
            {authError && <div className="error">{authError}</div>}
            <div className="row">
              <button className="primary" type="submit">{isSignup ? "Sign Up" : "Log In"}</button>
              <button type="button" onClick={() => setIsSignup(!isSignup)}>
                {isSignup ? "Have an account? Log In" : "Need an account? Sign Up"}
              </button>
            </div>
          </form>
        </div>
      </div>
    );
  }

  const token = getToken();
  const activeCamera = cameras.find((c) => c.is_active) || cameras[0];

  return (
    <div>
      <header>
        <strong>AttendIQ</strong>
        <div className="nav-tabs">
          <button onClick={() => setView("dashboard")}>Dashboard</button>
          <button onClick={() => setView("add-camera")}>Add CCTV</button>
          <button onClick={() => { setCreatedPerson(null); setView("add-person"); }}>Add Person</button>
          <button className="danger" onClick={() => { clearToken(); setUser(null); }}>Logout</button>
        </div>
      </header>

      <div className="container">
        {view === "add-camera" && (
          <div className="card">
            <h2>Add CCTV Camera</h2>
            <form onSubmit={handleAddCamera}>
              <label>Camera Name</label>
              <input required value={camForm.name} onChange={(e) => setCamForm({ ...camForm, name: e.target.value })} />
              <label>RTSP URL (or 0 for webcam / local video path)</label>
              <input required placeholder="rtsp://user:pass@192.168.1.55/stream2" value={camForm.rtsp_url} onChange={(e) => setCamForm({ ...camForm, rtsp_url: e.target.value })} />
              {camError && <div className="error">{camError}</div>}
              <div className="row">
                <button className="primary" type="submit" disabled={camBusy}>{camBusy ? "Validating stream..." : "Validate & Save Camera"}</button>
              </div>
            </form>
          </div>
        )}

        {view === "add-person" && (
          <div className="card">
            <h2>{createdPerson ? `Enroll Faces for ${createdPerson.name}` : "Add Person"}</h2>
            {!createdPerson ? (
              <form onSubmit={handleCreatePerson}>
                <label>Full Name</label>
                <input required value={personForm.name} onChange={(e) => setPersonForm({ ...personForm, name: e.target.value })} />
                <label>Employee / Roll Code</label>
                <input required value={personForm.employee_code} onChange={(e) => setPersonForm({ ...personForm, employee_code: e.target.value })} />
                {personError && <div className="error">{personError}</div>}
                <div className="row"><button className="primary" type="submit">Create Person</button></div>
              </form>
            ) : (
              <div>
                <p style={{ color: "var(--muted)", marginBottom: "0.75rem" }}>Upload 5-10 clear single-face images or capture from webcam.</p>
                <input type="file" multiple accept="image/*" onChange={(e) => uploadFiles(Array.from(e.target.files))} />
                <div className="row">
                  <button type="button" onClick={startWebcam}>Open Webcam Capture</button>
                  {capturedFiles.length > 0 && (
                    <button className="primary" type="button" onClick={() => uploadFiles(capturedFiles)}>
                      Upload {capturedFiles.length} Captured Frame(s)
                    </button>
                  )}
                  <button type="button" onClick={() => setView("dashboard")}>Done</button>
                </div>
                {webcamOpen && (
                  <div className="row">
                    <video ref={videoRef} autoPlay playsInline style={{ width: 280, borderRadius: 8 }} />
                    <button type="button" onClick={captureWebcamFrame}>Capture Photo</button>
                  </div>
                )}
                {enrollResults.map((r, idx) => (
                  <div key={idx} className="result-item">
                    <span>{r.filename}</span>
                    <span className={r.success ? "ok" : "error"}>{r.message}</span>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {view === "dashboard" && (
          <div className="grid-2">
            <div className="card">
              <h2>Live CCTV Stream</h2>
              {activeCamera ? (
                <>
                  <div className="stream-box">
                    {activeCamera.is_active ? (
                      <img src={`/cameras/${activeCamera.id}/stream?token=${encodeURIComponent(token)}`} alt="Live stream" />
                    ) : (
                      <span style={{ color: "var(--muted)" }}>Camera stopped. Click Start to begin recognition.</span>
                    )}
                  </div>
                  <div className="row">
                    <button className="primary" onClick={() => toggleCamera(activeCamera)}>
                      {activeCamera.is_active ? "Stop Camera" : "Start Camera"}
                    </button>
                    <span style={{ color: "var(--muted)", fontSize: "0.85rem" }}>{activeCamera.name} ({activeCamera.masked_url})</span>
                  </div>
                </>
              ) : (
                <button className="primary" onClick={() => setView("add-camera")}>Add Your First Camera</button>
              )}
            </div>

            <div className="card">
              <h2>Live Attendance</h2>
              <div className="row" style={{ marginBottom: "0.75rem" }}>
                <input type="date" style={{ width: "auto" }} value={dateFilter} onChange={(e) => setDateFilter(e.target.value)} />
                <button onClick={() => downloadAttendanceCsv(dateFilter)}>Export CSV</button>
              </div>
              <table>
                <thead>
                  <tr><th>Name</th><th>Code</th><th>First Seen</th><th>Last Seen</th></tr>
                </thead>
                <tbody>
                  {attendance.map((a) => (
                    <tr key={a.id}>
                      <td>{a.person_name}</td>
                      <td>{a.employee_code}</td>
                      <td>{new Date(a.first_seen).toLocaleTimeString()}</td>
                      <td>{new Date(a.last_seen).toLocaleTimeString()}</td>
                    </tr>
                  ))}
                  {attendance.length === 0 && (
                    <tr><td colSpan={4} style={{ color: "var(--muted)" }}>No attendance recorded for this date.</td></tr>
                  )}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
