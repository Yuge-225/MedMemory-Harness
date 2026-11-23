const state = {
  sessionId: null,
  mediaRecorder: null,
  mediaStream: null,
  recordedChunks: [],
  liveSocket: null,
  snapshotCounter: 0,
  transcriptReady: false,
  busy: false,
  viewStage: "input",
  stages: {
    input: { status: "active", detail: "Select audio, record, or paste text" },
    transcription: { status: "locked", detail: "Waiting for input" },
    memory: { status: "locked", detail: "Strategy not started" },
    note: { status: "locked", detail: "LLM is idle" },
    output: { status: "locked", detail: "No output yet" },
  },
};

const byId = (id) => document.getElementById(id);
const stageLabels = { locked: "Waiting", active: "Ready", loading: "Running", completed: "Complete", error: "Error" };

async function api(path, options = {}) {
  const response = await fetch(path, options);
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try {
      const payload = await response.json();
      message = payload.detail || message;
    } catch (_) {}
    throw new Error(message);
  }
  return response.json();
}

function renderStages() {
  Object.entries(state.stages).forEach(([name, config]) => {
    const element = document.querySelector(`[data-stage="${name}"]`);
    const selected = state.viewStage === name;
    element.className = `pipeline-step ${config.status}${selected ? " selected" : ""}`;
    element.querySelector("[data-stage-detail]").textContent = config.detail;
    element.querySelector(".step-state").textContent = stageLabels[config.status];
    element.disabled = config.status === "locked";
    element.setAttribute("aria-disabled", String(config.status === "locked"));
    element.setAttribute("aria-selected", String(selected));
  });
}

function showStage(name) {
  if (state.stages[name]?.status === "locked") return;
  state.viewStage = name;
  document.querySelectorAll("[data-panel]").forEach((panel) => {
    panel.hidden = panel.dataset.panel !== name;
  });
  renderStages();
}

function setStage(name, status, detail) {
  state.stages[name] = { status, detail };
  renderStages();
}

function setProgress(value) {
  const progress = Math.max(0, Math.min(100, Math.round(value)));
  byId("progress-fill").style.width = `${progress}%`;
  byId("progress-value").textContent = `${progress}%`;
  document.querySelector(".progress-track").setAttribute("aria-valuenow", String(progress));
}

function setOperation(title, detail, mode = "idle") {
  byId("operation-title").textContent = title;
  byId("operation-detail").textContent = detail;
  byId("operation-status").className = `operation-status ${mode}`;
}

function updateControls() {
  const recording = state.mediaRecorder?.state === "recording";
  byId("create-session").disabled = state.busy || recording;
  byId("upload-audio").disabled = state.busy || recording;
  byId("ingest-transcript").disabled = state.busy || recording;
  byId("start-recording").disabled = state.busy || recording;
  byId("stop-recording").disabled = !recording;
  byId("run-pipeline").disabled = state.busy || recording || !state.transcriptReady;
  byId("strategy-select").disabled = state.busy || !state.transcriptReady;
}

function setBusy(value) {
  state.busy = value;
  updateControls();
}

function resetPipeline() {
  state.transcriptReady = false;
  state.viewStage = "input";
  state.stages = {
    input: { status: "active", detail: "Select audio, record, or paste text" },
    transcription: { status: "locked", detail: "Waiting for input" },
    memory: { status: "locked", detail: "Strategy not started" },
    note: { status: "locked", detail: "LLM is idle" },
    output: { status: "locked", detail: "No output yet" },
  };
  renderStages();
  showStage("input");
  setProgress(0);
  setOperation("Ready for input", "Choose one input method below to begin.");
  byId("transcript-output").textContent = "No transcript available.";
  byId("note-output").textContent = "No run available.";
  byId("metrics-output").textContent = "No metrics available.";
  ["transcript-badge", "note-badge", "metrics-badge"].forEach((id) => {
    byId(id).textContent = "EMPTY";
    byId(id).className = "badge";
  });
  byId("generation-title").textContent = "Waiting for memory context";
  byId("generation-detail").textContent = "This stage starts automatically after memory compilation.";
  document.querySelector(".generation-panel").className = "generation-panel idle";
  updateControls();
}

function setTranscript(transcript) {
  byId("transcript-output").textContent = JSON.stringify(transcript, null, 2);
  byId("transcript-badge").textContent = `${transcript.segments?.length || 0} SEGMENTS`;
  byId("transcript-badge").className = "badge success";
  state.transcriptReady = true;
  setStage("input", "completed", "Input received");
  setStage("transcription", "completed", "Canonical transcript ready");
  setStage("memory", "active", "Select a strategy and run");
  setStage("note", "locked", "Waiting for memory context");
  setStage("output", "locked", "No output yet");
  setProgress(50);
  setOperation("Transcript ready", "Select a memory strategy and run the remaining pipeline.", "success");
  showStage("memory");
  updateControls();
}

function transcriptFromText(text) {
  const lines = text.split("\n").map((line) => line.trim()).filter(Boolean);
  return lines.map((line, index) => {
    const match = line.match(/^(doctor|patient|clinician|unknown)\s*:\s*(.*)$/i);
    const role = match ? match[1].toLowerCase().replace("clinician", "doctor") : "unknown";
    return {
      segment_id: `seg_${String(index).padStart(4, "0")}`,
      start: index * 5,
      end: index * 5 + 4.5,
      speaker_id: role === "unknown" ? "SPEAKER_UNKNOWN" : role.toUpperCase(),
      speaker_role: role,
      text: match ? match[2] : line,
      asr_confidence: null,
    };
  });
}

async function createSession({ quiet = false } = {}) {
  if (!quiet) {
    setBusy(true);
    setOperation("Creating a new session", "Preparing an isolated workspace…", "loading");
  }
  try {
    const session = await api("/api/sessions", { method: "POST" });
    state.sessionId = session.session_id;
    byId("session-status").textContent = `Session · ${state.sessionId}`;
    resetPipeline();
    return session;
  } finally {
    if (!quiet) setBusy(false);
  }
}

async function ensureSession() {
  if (!state.sessionId) await createSession({ quiet: true });
}

function uploadBlob(blob, filename) {
  return new Promise((resolve, reject) => {
    const form = new FormData();
    form.append("file", blob, filename);
    const request = new XMLHttpRequest();
    request.open("POST", `/api/sessions/${state.sessionId}/audio`);
    request.responseType = "json";

    request.upload.addEventListener("progress", (event) => {
      if (!event.lengthComputable) return;
      const percent = Math.round((event.loaded / event.total) * 100);
      setStage("input", "loading", `Uploading · ${percent}%`);
      setProgress(percent * 0.25);
      setOperation("Uploading audio", `${percent}% of the file has been transferred.`, "loading");
    });
    request.upload.addEventListener("load", () => {
      setStage("input", "completed", "Audio uploaded");
      setStage("transcription", "loading", "ASR is processing audio");
      showStage("transcription");
      setProgress(30);
      setOperation("Transcribing audio", "The ASR model is decoding speech and timestamps…", "loading");
    });
    request.addEventListener("load", () => {
      if (request.status >= 200 && request.status < 300) {
        resolve(request.response);
        return;
      }
      reject(new Error(request.response?.detail || `${request.status} ${request.statusText}`));
    });
    request.addEventListener("error", () => reject(new Error("The upload connection failed.")));
    request.send(form);
  });
}

async function uploadSelectedAudio() {
  const file = byId("audio-file").files[0];
  if (!file) throw new Error("Select an audio file first.");
  await ensureSession();
  setBusy(true);
  try {
    const transcript = await uploadBlob(file, file.name);
    setTranscript(transcript);
  } catch (error) {
    setStage("transcription", "error", "Transcription failed");
    throw error;
  } finally {
    setBusy(false);
  }
}

async function ingestTranscript() {
  const segments = transcriptFromText(byId("transcript-input").value);
  if (!segments.length) throw new Error("Paste at least one transcript line.");
  await ensureSession();
  setBusy(true);
  setStage("input", "completed", "Text input received");
  setStage("transcription", "loading", "Normalizing transcript schema");
  showStage("transcription");
  setProgress(30);
  setOperation("Building canonical transcript", "Validating speakers, timestamps, and segment IDs…", "loading");
  try {
    const transcript = await api(`/api/sessions/${state.sessionId}/transcript`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ source: "pasted_transcript", language: "en", duration_seconds: segments.length * 5, segments, metadata: { ingestion: "browser_text" } }),
    });
    setTranscript(transcript);
  } catch (error) {
    setStage("transcription", "error", "Transcript ingestion failed");
    throw error;
  } finally {
    setBusy(false);
  }
}

function connectLiveSocket() {
  const protocol = location.protocol === "https:" ? "wss" : "ws";
  state.liveSocket = new WebSocket(`${protocol}://${location.host}/api/sessions/${state.sessionId}/live`);
  state.liveSocket.onmessage = (event) => {
    const payload = JSON.parse(event.data);
    if (payload.type === "partial_transcript") {
      byId("recording-status").textContent = `Recording · ${payload.segments.length} preview segments`;
      byId("transcript-output").textContent = JSON.stringify({ provisional: true, ...payload }, null, 2);
      byId("transcript-badge").textContent = "LIVE PREVIEW";
    } else {
      byId("recording-status").textContent = payload.message || payload.type;
    }
  };
}

async function startRecording() {
  await ensureSession();
  state.mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  state.recordedChunks = [];
  state.snapshotCounter = 0;
  connectLiveSocket();
  const preferred = "audio/webm;codecs=opus";
  const options = MediaRecorder.isTypeSupported(preferred) ? { mimeType: preferred } : {};
  state.mediaRecorder = new MediaRecorder(state.mediaStream, options);
  state.mediaRecorder.ondataavailable = async (event) => {
    if (!event.data.size) return;
    state.recordedChunks.push(event.data);
    state.snapshotCounter += 1;
    if (state.snapshotCounter % 3 === 0 && state.liveSocket?.readyState === WebSocket.OPEN) {
      state.liveSocket.send(await new Blob(state.recordedChunks, { type: state.mediaRecorder.mimeType }).arrayBuffer());
    }
  };
  state.mediaRecorder.start(3000);
  setStage("input", "loading", "Microphone recording in progress");
  setStage("transcription", "active", "Live preview will appear here");
  setProgress(10);
  setOperation("Recording conversation", "Speak normally. Stop when the encounter is complete.", "recording");
  byId("recording-status").textContent = "Recording…";
  updateControls();
}

async function stopRecording() {
  if (!state.mediaRecorder) return;
  const stopped = new Promise((resolve) => state.mediaRecorder.addEventListener("stop", resolve, { once: true }));
  state.mediaRecorder.stop();
  await stopped;
  state.mediaStream.getTracks().forEach((track) => track.stop());
  state.liveSocket?.close();
  const blob = new Blob(state.recordedChunks, { type: state.mediaRecorder.mimeType || "audio/webm" });
  state.mediaRecorder = null;
  setBusy(true);
  try {
    byId("recording-status").textContent = "Finalizing canonical transcript…";
    const transcript = await uploadBlob(blob, "live-recording.webm");
    setTranscript(transcript);
    byId("recording-status").textContent = "Recording finalized";
  } catch (error) {
    setStage("transcription", "error", "Transcription failed");
    throw error;
  } finally {
    setBusy(false);
  }
}

async function loadStrategies() {
  const payload = await api("/api/memory-strategies");
  byId("strategy-select").innerHTML = payload.strategies.map((name) => `<option value="${name}">${name.replaceAll("_", " ")}</option>`).join("");
}

async function runPipeline() {
  if (!state.transcriptReady) throw new Error("Create a canonical transcript first.");
  setBusy(true);
  setStage("memory", "loading", `Building ${byId("strategy-select").value} context`);
  setStage("note", "locked", "Waiting for compiled context");
  showStage("memory");
  setProgress(58);
  setOperation("Building memory context", "Selecting and compiling evidence segments…", "loading");
  let noteStarted = false;
  const noteTimer = window.setTimeout(() => {
    noteStarted = true;
    setStage("memory", "completed", "Context package compiled");
    setStage("note", "loading", "LLM is generating a structured note");
    byId("generation-title").textContent = "Generating structured clinical note";
    byId("generation-detail").textContent = "Creating SOAP fields and linking claims to transcript evidence…";
    document.querySelector(".generation-panel").className = "generation-panel loading";
    showStage("note");
    setProgress(72);
    setOperation("Generating clinical note", "The LLM is producing structured SOAP fields and evidence links…", "loading");
  }, 450);
  try {
    const result = await api(`/api/sessions/${state.sessionId}/runs`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ strategy: byId("strategy-select").value }),
    });
    window.clearTimeout(noteTimer);
    setStage("memory", "completed", "Context package compiled");
    setStage("note", "completed", "Structured note generated");
    setStage("output", "completed", "Results ready for review");
    setProgress(100);
    setOperation("Pipeline complete", "The note and metrics are ready for review.", "success");
    byId("note-output").textContent = JSON.stringify(result.clinical_note, null, 2);
    byId("metrics-output").textContent = JSON.stringify({ run_id: result.run_id, strategy: result.strategy, metrics: result.metrics, context_metadata: result.context.metadata, note_generator: result.note_generator }, null, 2);
    ["note-badge", "metrics-badge"].forEach((id) => { byId(id).textContent = "READY"; byId(id).className = "badge success"; });
    byId("generation-title").textContent = "Clinical note generated";
    byId("generation-detail").textContent = "Structured SOAP fields and evidence links are ready for review.";
    document.querySelector(".generation-panel").className = "generation-panel complete";
    showStage("output");
  } catch (error) {
    window.clearTimeout(noteTimer);
    const failedStage = noteStarted ? "note" : "memory";
    setStage(failedStage, "error", error.message);
    if (failedStage === "note") {
      byId("generation-title").textContent = "Note generation failed";
      byId("generation-detail").textContent = error.message;
      document.querySelector(".generation-panel").className = "generation-panel error";
    }
    showStage(failedStage);
    throw error;
  } finally {
    setBusy(false);
  }
}

function showError(error) {
  setOperation("Action failed", error.message, "error");
}

function bind(id, event, handler) {
  byId(id).addEventListener(event, async () => {
    try { await handler(); } catch (error) { showError(error); setBusy(false); }
  });
}

async function initialize() {
  renderStages();
  document.querySelectorAll(".pipeline-step").forEach((step) => {
    step.addEventListener("click", () => showStage(step.dataset.stage));
  });
  updateControls();
  byId("audio-file").addEventListener("change", (event) => {
    const file = event.target.files[0];
    byId("file-label").textContent = file ? file.name : "Choose audio file";
    if (file) setStage("input", "active", `${file.name} selected`);
  });
  try {
    const health = await api("/api/health");
    const model = health.note_model ? ` · ${health.note_model}` : "";
    byId("system-status").textContent = `ASR ${health.asr_provider} · Notes ${health.note_generator}${model}`;
    await loadStrategies();
  } catch (error) {
    byId("system-status").textContent = `System unavailable · ${error.message}`;
  }
  bind("create-session", "click", createSession);
  bind("upload-audio", "click", uploadSelectedAudio);
  bind("ingest-transcript", "click", ingestTranscript);
  bind("start-recording", "click", startRecording);
  bind("stop-recording", "click", stopRecording);
  bind("run-pipeline", "click", runPipeline);
}

initialize();
