"use strict";

// Scribe Playground: replays stored visits on a virtual clock and shows every
// strategy's draft side by side. Data comes from /api/playground (read-only).

const STRATEGY_INFO = {
  s0_post: ["S0-post", "One note after the visit (industry baseline)"],
  s0_full: ["S0 Full", "Regenerates the note from the whole transcript"],
  s1_rolling: ["S1 Rolling", "Updates the previous draft with new turns"],
  s2_facts: ["S2 Facts", "Fact store + section rewrite (Mem0-style)"],
  s3_agent: ["S3 Agent", "Self-editing agent with tools (MemGPT-style)"],
};
const SECTIONS = ["subjective", "objective", "assessment", "plan"];
const $ = (id) => document.getElementById(id);

const state = {
  runs: [], run: null, caseData: null, selected: new Set(),
  t: 0, end: 1, playing: false, lastFrame: null, cited: new Set(),
};

function esc(value) {
  return String(value ?? "").replace(/[&<>"']/g, (c) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[c]);
}
function clock(seconds) {
  const s = Math.max(0, Math.round(seconds));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
}
function num(value, digits = 0) {
  if (value === null || value === undefined) return "–";
  return Number(value).toLocaleString(undefined, { maximumFractionDigits: digits });
}
function pct(value) {
  return value === null || value === undefined ? "–" : `${(100 * value).toFixed(0)}%`;
}
async function getJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${response.status} ${url}`);
  return response.json();
}

// ---------------------------------------------------------------- timing model
// A tick fires at fire_time_s and its draft is ready wall_ms later. This is the
// same rule the engine uses for draft lag.
function readyAt(tick) {
  return tick.fire_time_s + (tick.wall_ms || 0) / 1000;
}

function prepareVisit(visit) {
  const versions = new Map(visit.draft_versions.map((v) => [v.tick, v.note]));
  visit.timeline = visit.ticks.map((tick) => ({
    ...tick, ready: readyAt(tick), note: versions.get(tick.index) || null,
  }));
  // Which tick created each fact (S2/S3), so the fact table follows the clock.
  visit.factTick = new Map();
  for (const tick of visit.timeline) {
    for (const op of tick.memory_ops || []) {
      if (op.status === "applied" && op.fact_id) visit.factTick.set(op.fact_id, tick);
    }
  }
}

function draftAt(visit, t) {
  let current = null, previous = null, version = 0;
  for (const tick of visit.timeline) {
    if (tick.ready > t) break;
    if (tick.status === "ok" && tick.note) {
      previous = current;
      current = tick;
      version += 1;
    }
  }
  const pending = visit.timeline.find((tick) => tick.fire_time_s <= t && tick.ready > t) || null;
  const lastDone = [...visit.timeline].reverse().find((tick) => tick.ready <= t) || null;
  return { current, previous, version, pending, lastDone };
}

// ---------------------------------------------------------------- selection
async function loadRuns() {
  state.runs = await getJSON("/api/playground/runs");
  const select = $("run-select");
  if (!state.runs.length) {
    $("empty").hidden = false;
    return;
  }
  select.innerHTML = state.runs.map((run) => {
    const label = `${run.run_id} · ${run.model || run.llm} · ${run.visits} visits` +
      (run.evaluations.length ? " · judged" : "") + (run.status !== "completed" ? ` · ${run.status}` : "");
    return `<option value="${esc(run.run_id)}">${esc(label)}</option>`;
  }).join("");
  const wanted = new URLSearchParams(location.hash.slice(1));
  if (wanted.get("run") && state.runs.some((r) => r.run_id === wanted.get("run"))) {
    select.value = wanted.get("run");
  }
  await selectRun(select.value, wanted.get("case"));
}

async function selectRun(runId, caseId) {
  state.run = state.runs.find((run) => run.run_id === runId);
  const cases = await getJSON(`/api/playground/runs/${encodeURIComponent(runId)}/cases`);
  const select = $("case-select");
  select.innerHTML = cases.map((item) => {
    const tags = [item.dataset, item.correction ? "correction" : null].filter(Boolean).join(", ");
    return `<option value="${esc(item.case_id)}">${esc(item.case_id)}${tags ? ` (${esc(tags)})` : ""}</option>`;
  }).join("");
  if (caseId && cases.some((item) => item.case_id === caseId)) select.value = caseId;
  if (select.value) await selectCase(select.value);
}

async function selectCase(caseId) {
  pause();
  const data = await getJSON(
    `/api/playground/runs/${encodeURIComponent(state.run.run_id)}/cases/${encodeURIComponent(caseId)}`);
  Object.values(data.visits).forEach(prepareVisit);
  state.caseData = data;
  const names = Object.keys(STRATEGY_INFO).filter((name) => data.visits[name])
    .concat(Object.keys(data.visits).filter((name) => !STRATEGY_INFO[name]));
  if (![...state.selected].some((name) => data.visits[name])) state.selected = new Set(names);
  state.order = names;
  const segments = data.transcript ? data.transcript.segments : [];
  const lastSpeech = segments.length ? Math.max(...segments.map((s) => s.end || 0)) : 0;
  const lastReady = Math.max(0, ...Object.values(data.visits).flatMap((v) => v.timeline.map((t) => t.ready)));
  state.speechEnd = lastSpeech;
  state.end = Math.max(lastSpeech, lastReady) + 1;
  $("time").max = state.end;
  location.hash = `run=${encodeURIComponent(state.run.run_id)}&case=${encodeURIComponent(caseId)}`;
  renderToggles();
  renderTranscript();
  renderReference();
  setTime(Math.min(60, state.end));
}

function renderToggles() {
  $("strategy-toggles").innerHTML = state.order.map((name) => {
    const label = (STRATEGY_INFO[name] || [name])[0];
    return `<button type="button" class="toggle ${state.selected.has(name) ? "on" : ""}" data-strategy="${esc(name)}">${esc(label)}</button>`;
  }).join("");
}

// ---------------------------------------------------------------- transcript
function renderTranscript() {
  const data = state.caseData;
  const list = $("transcript");
  if (!data.transcript) {
    list.innerHTML = `<li class="seg"><span></span><span class="small">Transcript file not found for this run.</span></li>`;
    return;
  }
  const correction = data.reference && data.reference.correction;
  list.innerHTML = data.transcript.segments.map((segment) => {
    let badge = "";
    if (correction && segment.segment_id === correction.inserted_segment_id) badge = `<span class="badge bad">correction</span>`;
    if (correction && segment.segment_id === correction.segment_id) badge = `<span class="badge warn">original value</span>`;
    const role = segment.speaker_role || "unknown";
    return `<li class="seg ${esc(role)}" data-sid="${esc(segment.segment_id)}" data-start="${segment.start}" data-end="${segment.end}">
      <span class="sid">${esc(segment.segment_id)}<br>${clock(segment.start)}</span>
      <span><span class="who">${esc(role)}</span>${esc(segment.text)}${badge}</span></li>`;
  }).join("");
}

function updateTranscript(scroll) {
  const showFuture = $("show-future").checked;
  let latest = null;
  for (const item of $("transcript").children) {
    if (!item.dataset.sid) continue;
    const start = Number(item.dataset.start), end = Number(item.dataset.end);
    const future = start > state.t;
    item.classList.toggle("future", future && showFuture);
    item.classList.toggle("hidden", future && !showFuture);
    item.classList.toggle("live", start <= state.t && state.t < end);
    item.classList.toggle("cited", state.cited.has(item.dataset.sid));
    item.classList.toggle("correction", item.querySelector(".badge.bad") !== null);
    if (!future) latest = item;
  }
  if (scroll && latest) latest.scrollIntoView({ block: "nearest" });
}

// ---------------------------------------------------------------- lanes
function renderLanes() {
  const data = state.caseData;
  const lanes = state.order.filter((name) => state.selected.has(name)).map((name) => {
    const visit = data.visits[name];
    const marks = visit.timeline.map((tick) => {
      const left = (100 * tick.fire_time_s) / state.end;
      const width = Math.max(0.25, (100 * (tick.ready - tick.fire_time_s)) / state.end);
      const cls = ["tick-mark", tick.status !== "ok" ? "failed" : "", tick.reason === "final" ? "final" : ""].join(" ");
      const title = `tick ${tick.index} (${tick.reason}) fired ${clock(tick.fire_time_s)}, took ${num(tick.wall_ms / 1000, 1)} s` +
        (tick.error ? ` – ${tick.error}` : "");
      return `<span class="${cls}" style="left:${left}%;width:${width}%" title="${esc(title)}" data-time="${tick.ready}"></span>`;
    }).join("");
    return `<div class="lane"><span>${esc((STRATEGY_INFO[name] || [name])[0])}</span>
      <div class="lane-track">${marks}<span class="cursor" style="left:${(100 * state.t) / state.end}%"></span></div></div>`;
  });
  $("lanes").innerHTML = lanes.join("");
}

function updateLaneCursors() {
  for (const cursor of document.querySelectorAll(".lane .cursor")) {
    cursor.style.left = `${(100 * state.t) / state.end}%`;
  }
}

// ---------------------------------------------------------------- columns
function sentenceKey(sentence) {
  return sentence.text.trim().toLowerCase();
}

function noteHTML(note, previous, supportLabels) {
  const before = new Set();
  if (previous) SECTIONS.forEach((s) => (previous[s] || []).forEach((x) => before.add(sentenceKey(x))));
  let counter = 0;
  return SECTIONS.map((section) => {
    const items = (note && note[section]) || [];
    const body = items.length ? items.map((sentence) => {
      counter += 1;
      const label = supportLabels ? supportLabels.get(`S${counter}`) : null;
      const classes = [
        previous && !before.has(sentenceKey(sentence)) ? "new" : "",
        label && label.label !== "supported" ? label.label : "",
      ].join(" ");
      const title = label && label.label !== "supported" ? ` title="${esc(`${label.label}: ${label.reason}`)}"` : "";
      const cites = (sentence.citations || []).map((id) => `<span class="cite" data-sid="${esc(id)}">${esc(id)}</span>`).join("");
      return `<li class="${classes}"${title} data-cites="${esc((sentence.citations || []).join(" "))}">${esc(sentence.text)}${cites}</li>`;
    }).join("") : `<li class="empty-section">empty</li>`;
    return `<div class="section"><h4>${section}</h4><ul>${body}</ul></div>`;
  }).join("");
}

function factsHTML(visit, t) {
  if (!visit.facts) return "";
  const visible = visit.facts.filter((fact) => {
    const tick = visit.factTick.get(fact.fact_id);
    return tick ? tick.ready <= t : fact.updated_at_s <= t;
  });
  if (!visible.length) return `<details class="panel"><summary>Fact store (0)</summary><div class="panel-body small">No facts yet.</div></details>`;
  const visibleIds = new Set(visible.map((f) => f.fact_id));
  const superseded = new Set(visible.filter((f) => f.supersedes && visibleIds.has(f.supersedes)).map((f) => f.supersedes));
  const last = draftAt(visit, t).lastDone;
  const fresh = new Set(((last && last.memory_ops) || []).filter((op) => op.status === "applied").map((op) => op.fact_id));
  const active = visible.length - superseded.size;
  const rows = visible.map((fact) => {
    const cls = superseded.has(fact.fact_id) ? "superseded" : (fresh.has(fact.fact_id) ? "fresh" : "");
    const value = fact.value ? ` = ${fact.value}` : "";
    const polarity = fact.polarity !== "present" ? ` <span class="badge muted">${esc(fact.polarity)}</span>` : "";
    return `<tr class="${cls}"><td class="mono">${esc(fact.fact_id)}</td>
      <td>${esc(fact.entity)} · ${esc(fact.attribute)}${esc(value)}${polarity}</td>
      <td class="mono">${(fact.evidence || []).map((id) => `<span class="cite" data-sid="${esc(id)}">${esc(id)}</span>`).join("")}</td></tr>`;
  }).join("");
  return `<details class="panel" open><summary>Fact store (${active} active${superseded.size ? `, ${superseded.size} superseded` : ""})</summary>
    <div class="panel-body"><table class="facts">${rows}</table></div></details>`;
}

function tickHTML(tick) {
  if (!tick) return "";
  const calls = tick.llm_calls || [];
  const sum = (key) => calls.reduce((total, call) => total + (call[key] || 0), 0);
  const ops = (tick.memory_ops || []).map((op) => {
    const raw = op.raw || {};
    const what = [raw.entity_type, raw.entity, raw.attribute, raw.value].filter(Boolean).join(" · ");
    return `<div class="op ${op.status !== "applied" ? "rejected" : ""}"><span class="mono">${esc(op.op)} ${esc(op.fact_id || "")}</span>
      ${esc(what)}${op.status !== "applied" ? ` – rejected: ${esc(op.reason)}` : ""}</div>`;
  }).join("");
  const trace = ((tick.details || {}).tool_trace || []).map((step) =>
    `<div class="op"><span class="mono">${esc(step.step)}. ${esc(step.tool)}</span> ${esc((step.result || {}).status || "")}</div>`).join("");
  return `<details class="panel"><summary>Last update: tick ${tick.index} (${esc(tick.reason)}) · ${num(tick.wall_ms / 1000, 1)} s · ${calls.length} call(s)</summary>
    <div class="panel-body">
      <div>Prompt ${num(sum("prompt_tokens"))} · output ${num(sum("completion_tokens"))} · reasoning ${num(sum("reasoning_tokens"))} tokens</div>
      ${tick.error ? `<div class="op rejected">${esc(tick.error)}</div>` : ""}
      ${ops ? `<h4 class="small">Memory operations</h4>${ops}` : ""}
      ${trace ? `<h4 class="small">Agent steps</h4>${trace}` : ""}
    </div></details>`;
}

function correctionBadges(note) {
  const correction = state.caseData.reference && state.caseData.reference.correction;
  if (!correction || !note) return "";
  const text = SECTIONS.flatMap((s) => (note[s] || []).map((x) => x.text)).join(" ").toLowerCase();
  const has = (value) => text.includes(value.toLowerCase());
  return `<span class="badge ${has(correction.corrected) ? "ok" : "muted"}">${esc(correction.corrected)} ${has(correction.corrected) ? "✓" : "–"}</span>
    <span class="badge ${has(correction.original) ? "bad" : "muted"}">${esc(correction.original)} ${has(correction.original) ? "still in note" : "–"}</span>`;
}

function renderColumns() {
  const data = state.caseData;
  const evaluation = data.evaluation ? data.evaluation.visits : {};
  $("columns").innerHTML = state.order.filter((name) => state.selected.has(name)).map((name) => {
    const visit = data.visits[name];
    const [label, desc] = STRATEGY_INFO[name] || [name, ""];
    const s = visit.summary;
    const judged = evaluation[name];
    const at = draftAt(visit, state.t);
    const isFinal = at.current && at.current.reason === "final";
    let status;
    if (at.pending) {
      status = `<div class="state updating"><span class="spinner"></span>Updating: tick ${at.pending.index} (${esc(at.pending.reason)}) fired ${num(state.t - at.pending.fire_time_s, 1)} s ago</div>`;
    } else if (!at.current) {
      status = `<div class="state waiting">${visit.live ? "Waiting for the first update" : "Writes the note only after the visit ends"}</div>`;
    } else {
      status = `<div class="state">Draft v${at.version}${isFinal ? " (final)" : ""} · ready ${clock(at.current.ready)} · ${at.current.segment_count} turns ${correctionBadges(at.current.note)}</div>`;
    }
    let supportLabels = null;
    if (isFinal && judged && judged.support) {
      supportLabels = new Map(judged.support.map((row) => [row.sentence_id, row]));
    }
    const scores = judged && judged.scores ? judged.scores : {};
    const judgedStats = judged ? `
      ${scores.fact_recall !== undefined ? `<span>recall <b>${pct(scores.fact_recall)}</b></span>` : ""}
      ${scores.unsupported_rate !== undefined ? `<span>unsupported <b>${pct(scores.unsupported_rate)}</b></span>` : ""}
      ${scores.correction_label ? `<span>correction <b>${esc(scores.correction_label)}</b></span>` : ""}` : "";
    return `<article class="card">
      <div class="card-head"><h3>${esc(label)}</h3><div class="desc">${esc(desc)}</div>
        <div class="stats">
          <span>note ready <b>${num(s.note_ready_ms / 1000, 1)} s</b></span>
          <span>tick p95 <b>${num(s.tick_wall_ms_p95 / 1000, 1)} s</b></span>
          <span>calls <b>${num(s.llm_calls)}</b></span>
          <span>prompt <b>${num(s.prompt_tokens)}</b></span>
          <span>reasoning <b>${num(s.reasoning_tokens)}</b></span>
          ${s.failed_ticks ? `<span class="badge bad">${s.failed_ticks} failed tick(s)</span>` : ""}
          ${judgedStats}
        </div></div>
      ${status}
      <div class="note">${at.current ? noteHTML(at.current.note, at.previous && at.previous.note, supportLabels) : ""}</div>
      ${factsHTML(visit, state.t)}
      ${tickHTML(at.lastDone)}
    </article>`;
  }).join("");
}

// ---------------------------------------------------------------- reference
function renderReference() {
  const data = state.caseData;
  const section = $("reference");
  if (!data.reference) { section.hidden = true; return; }
  section.hidden = false;
  const correction = data.reference.correction;
  const evaluation = data.evaluation;
  let scoreTable = `<p class="small">Not judged yet. Run scripts/run_eval.py on this replay run.</p>`;
  if (evaluation) {
    const rows = state.order.map((name) => {
      const judged = evaluation.visits[name];
      if (!judged) return "";
      const sc = judged.scores || {};
      const missing = (judged.recall || []).filter((row) => row.label === "missing").length;
      const contradicted = (judged.recall || []).filter((row) => row.label === "contradicted");
      return `<tr><td>${esc((STRATEGY_INFO[name] || [name])[0])}</td>
        <td>${pct(sc.fact_recall)}</td><td>${missing || "–"}</td>
        <td title="${esc(contradicted.map((r) => r.text).join("\n"))}">${contradicted.length || "–"}</td>
        <td>${pct(sc.unsupported_rate)}</td><td>${esc(sc.correction_label || "–")}</td>
        <td>${sc.rougeL !== undefined ? num(sc.rougeL, 2) : "–"}</td></tr>`;
    }).join("");
    scoreTable = `<p class="small">Judge: ${esc(evaluation.judge_model || evaluation.judge)} · evaluation ${esc(evaluation.eval_id)}</p>
      <table class="scores"><tr><th>strategy</th><th>fact recall</th><th>missed facts</th><th>contradicted</th><th>unsupported</th><th>correction</th><th>ROUGE-L</th></tr>${rows}</table>`;
  }
  const correctionBlock = correction ? `<h2>Scripted correction</h2>
    <p>Patient said <b>${esc(correction.original)}</b> (${esc(correction.segment_id)}); corrected to <b>${esc(correction.corrected)}</b> in ${esc(correction.inserted_segment_id)} at ${clock(correction.inserted_at_s)}.
    A good note ends with the corrected value only. The reference note below still has the original value.</p>` : "";
  $("reference-body").innerHTML = `<div><h2>Reference note (${esc(data.reference.dataset)})</h2><pre>${esc(data.reference.reference_note)}</pre></div>
    <div>${correctionBlock}<h2>Evaluation</h2>${scoreTable}</div>`;
}

// ---------------------------------------------------------------- clock
function setTime(t, scroll = false) {
  state.t = Math.max(0, Math.min(state.end, t));
  $("time").value = state.t;
  $("clock").textContent = `${clock(state.t)} / ${clock(state.end)}` + (state.t > state.speechEnd ? " (visit over)" : "");
  renderLanes();
  renderColumns();
  updateTranscript(scroll);
}

function frame(now) {
  if (!state.playing) return;
  if (state.lastFrame !== null) {
    const speed = Number($("speed").value);
    const next = state.t + ((now - state.lastFrame) / 1000) * speed;
    // Redraw the columns only when the visible state can change: every 0.5 s of visit time.
    if (Math.floor(next * 2) !== Math.floor(state.t * 2)) setTime(next, true);
    else { state.t = next; $("time").value = next; updateLaneCursors(); }
    if (state.t >= state.end) pause();
  }
  state.lastFrame = now;
  requestAnimationFrame(frame);
}
function play() {
  if (state.t >= state.end) setTime(0);
  state.playing = true; state.lastFrame = null;
  $("play").textContent = "❚❚";
  requestAnimationFrame(frame);
}
function pause() {
  state.playing = false;
  $("play").textContent = "▶";
}

// ---------------------------------------------------------------- events
function highlight(ids) {
  state.cited = new Set(ids);
  updateTranscript(false);
  const first = ids.length ? document.querySelector(`.seg[data-sid="${CSS.escape(ids[0])}"]`) : null;
  if (first) first.scrollIntoView({ block: "center", behavior: "smooth" });
}

$("run-select").addEventListener("change", (event) => selectRun(event.target.value));
$("case-select").addEventListener("change", (event) => selectCase(event.target.value));
$("time").addEventListener("input", (event) => { pause(); setTime(Number(event.target.value), true); });
$("play").addEventListener("click", () => (state.playing ? pause() : play()));
$("to-end").addEventListener("click", () => { pause(); setTime(state.end, true); });
$("show-future").addEventListener("change", () => updateTranscript(false));
$("strategy-toggles").addEventListener("click", (event) => {
  const name = event.target.dataset.strategy;
  if (!name) return;
  if (state.selected.has(name) && state.selected.size > 1) state.selected.delete(name);
  else state.selected.add(name);
  renderToggles();
  setTime(state.t);
});
$("lanes").addEventListener("click", (event) => {
  if (event.target.dataset.time) { pause(); setTime(Number(event.target.dataset.time) + 0.01, true); }
});
document.addEventListener("click", (event) => {
  const cite = event.target.closest(".cite");
  if (cite) { highlight([cite.dataset.sid]); return; }
  const sentence = event.target.closest(".section li[data-cites]");
  if (sentence) highlight(sentence.dataset.cites.split(" ").filter(Boolean));
});
document.addEventListener("keydown", (event) => {
  if (event.target.tagName === "SELECT" || event.target.tagName === "INPUT" && event.target.type !== "range") return;
  if (event.code === "Space") { event.preventDefault(); state.playing ? pause() : play(); }
  if (event.code === "ArrowRight") { pause(); setTime(state.t + 5, true); }
  if (event.code === "ArrowLeft") { pause(); setTime(state.t - 5, true); }
});

new ResizeObserver(() => {
  document.documentElement.style.setProperty("--sticky-h", `${$("sticky").offsetHeight}px`);
}).observe($("sticky"));

loadRuns().catch((error) => {
  $("empty").hidden = false;
  $("empty").textContent = `Could not load runs: ${error.message}`;
});
