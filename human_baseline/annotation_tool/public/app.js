"use strict";
(() => {
const $ = id => document.getElementById(id);
const S = { tasks: [], idx: 0, saved: {}, segs: [], sel: -1, annotator: "", key: "",
  duration: 0, pendingStart: null, taskOpenedAt: 0, elapsedBase: 0, dirty: false, saving: false };
const MIN_LEN = 0.1;
const fmt = t => (Math.round(t * 10) / 10).toFixed(1);

// ---------- API ----------
async function api(path, opts = {}) {
  const r = await fetch(path, { ...opts, headers: { "content-type": "application/json", "x-access-key": S.key, ...(opts.headers || {}) } });
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw Object.assign(new Error(body.error || r.status), { status: r.status });
  return body;
}

// ---------- login ----------
function isRealName(n) {
  const t = n.replace(/\s+/g, " ").trim();
  if (/\d/.test(t) || /[_.]/.test(t)) return false;
  if (/(익명|무명|아무개|테스트|참가자|평가자|사용자|이름|홍길동|anonymous|anon|unknown|test|user|annotator|guest|none|noname|nickname|asdf|qwer|abc)/i.test(t.replace(/\s/g, ""))) return false;
  if (/^[가-힣]{2,5}$/.test(t)) return true;                 // Korean name
  return /^[A-Za-z][A-Za-z\-']+( [A-Za-z][A-Za-z\-']+)+$/.test(t) && t.length <= 40; // English: first + last
}
const qsKey = new URLSearchParams(location.search).get("k");
if (qsKey) localStorage.setItem("td_key", qsKey);
$("keyInput").value = localStorage.getItem("td_key") || "";
$("nameInput").value = localStorage.getItem("td_name") || "";
if (qsKey) $("keyInput").closest("label").classList.add("hidden");

$("loginForm").addEventListener("submit", async e => {
  e.preventDefault();
  $("loginErr").textContent = "";
  S.annotator = $("nameInput").value.trim();
  S.key = $("keyInput").value.trim();
  if (!/^[\p{L}\p{N} _.\-]{1,40}$/u.test(S.annotator)) { $("loginErr").textContent = "이름은 한글·영문·숫자·공백·-_. 만 40자까지 쓸 수 있습니다."; return; }
  if (!isRealName(S.annotator)) { $("loginErr").textContent = "실명을 입력해 주세요. 익명·별칭·숫자가 섞인 이름은 쓸 수 없습니다."; return; }
  try {
    await api("/api/check");
    const [tasks, prog] = await Promise.all([fetch("/tasks.json").then(r => r.json()), api("/api/progress?annotator=" + encodeURIComponent(S.annotator))]);
    S.tasks = tasks.tasks;
    S.saved = {};
    for (const r of prog.rows) S.saved[r.task_id] = r;
    localStorage.setItem("td_name", S.annotator);
    localStorage.setItem("td_key", S.key);
    $("intro").classList.add("hidden"); $("app").classList.remove("hidden");
    $("whoName").textContent = S.annotator;
    buildTaskList();
    const first = S.tasks.findIndex(t => !S.saved[t.task_id]);
    openTask(first < 0 ? 0 : first);
  } catch (err) {
    $("loginErr").textContent = err.status === 401 ? "접속 코드가 맞지 않습니다." : "서버 연결 실패: " + err.message;
  }
});
$("logout").onclick = () => { if (confirmLeave()) location.reload(); };

// ---------- task list ----------
function buildTaskList() {
  const ol = $("taskList"); ol.innerHTML = "";
  S.tasks.forEach((t, i) => {
    const li = document.createElement("li");
    if (i === 0 || S.tasks[i - 1].video_index !== t.video_index) li.classList.add("vstart");
    li.innerHTML = `<span class="dot"></span><span class="q"></span>`;
    li.querySelector(".q").textContent = `${i + 1}. ${t.query_ko || t.query}`;
    li.title = `영상 ${t.video_index} · ${t.query}${t.query_ko ? " (" + t.query_ko + ")" : ""}`;
    li.onclick = () => { if (i !== S.idx && confirmLeave()) openTask(i); };
    ol.appendChild(li);
  });
  refreshList();
}
function refreshList() {
  const lis = $("taskList").children;
  let n = 0;
  S.tasks.forEach((t, i) => {
    const s = !!S.saved[t.task_id]; if (s) n++;
    lis[i].classList.toggle("saved", s); lis[i].classList.toggle("cur", i === S.idx);
  });
  $("progTxt").textContent = `${n} / ${S.tasks.length}`;
  $("progBar").style.width = (100 * n / S.tasks.length) + "%";
  $("status").textContent = `${S.annotator} · 저장 ${n}/${S.tasks.length}`;
  return n;
}
function confirmLeave() { return !S.dirty || confirm("저장하지 않은 변경이 있습니다. 이동할까요?"); }
window.addEventListener("beforeunload", e => { if (S.dirty) { e.preventDefault(); e.returnValue = ""; } });

// ---------- open task ----------
const video = $("video");
function openTask(i) {
  S.idx = i;
  const t = S.tasks[i];
  $("qnum").textContent = `문항 ${i + 1} / ${S.tasks.length}`;
  $("qvid").textContent = `영상 ${t.video_index} / 30`;
  $("qtext").textContent = t.query;
  $("qko").textContent = t.query_ko ? `(${t.query_ko})` : "";
  const sv = S.saved[t.task_id];
  S.segs = sv ? sv.intervals.map(p => [p[0], p[1]]) : [];
  S.sel = -1; S.pendingStart = null; S.dirty = false;
  $("noEvent").checked = !!(sv && sv.no_event);
  $("note").value = sv ? (sv.note || "") : "";
  S.elapsedBase = sv && sv.elapsed_ms ? sv.elapsed_ms : 0;
  S.taskOpenedAt = performance.now();
  S.duration = t.duration;
  if (video.dataset.src !== t.video_url) {
    $("vload").classList.remove("hidden");
    video.dataset.src = t.video_url; video.src = t.video_url; video.load();
  } else { video.pause(); video.currentTime = 0; if (Number.isFinite(video.duration) && video.duration > 0) S.duration = video.duration; }
  $("saveMsg").textContent = ""; $("saveMsg").className = "saveMsg";
  $("prevBtn").disabled = i === 0;
  refreshList(); drawRuler(); render();
  const li = $("taskList").children[i]; if (li) li.scrollIntoView({ block: "nearest" });
}
video.addEventListener("loadedmetadata", () => {
  if (Number.isFinite(video.duration) && video.duration > 0) S.duration = video.duration;
  $("vload").classList.add("hidden"); drawRuler(); render();
});
video.addEventListener("error", () => { $("vload").textContent = "영상을 불러오지 못했습니다. 새로고침해 주세요."; $("vload").classList.remove("hidden"); });
video.addEventListener("play", () => $("playBtn").textContent = "❚❚ 정지");
video.addEventListener("pause", () => $("playBtn").textContent = "▶ 재생");
$("playBtn").onclick = () => video.paused ? video.play() : video.pause();

// ---------- timeline geometry ----------
const tl = $("tl"), track = $("track"), ruler = $("ruler");
const width = () => tl.clientWidth;
const t2x = t => (t / S.duration) * width();
const x2t = clientX => { const r = tl.getBoundingClientRect(); return Math.max(0, Math.min(S.duration, (clientX - r.left) / r.width * S.duration)); };
$("zoom").addEventListener("input", () => {
  const sc = $("tlScroll"); const center = (sc.scrollLeft + sc.clientWidth / 2) / Math.max(1, tl.clientWidth);
  tl.style.width = (Number($("zoom").value) * 100) + "%";
  drawRuler(); render();
  sc.scrollLeft = center * tl.clientWidth - sc.clientWidth / 2;
});
window.addEventListener("resize", () => { drawRuler(); render(); });

function drawRuler() {
  if (!S.duration) return;
  ruler.innerHTML = "";
  const pxPerSec = width() / S.duration;
  const steps = [1, 2, 5, 10, 15, 30];
  const major = steps.find(s => s * pxPerSec >= 60) || 30;
  const minor = major >= 5 ? major / 5 : major / 2;
  for (let t = 0; t <= S.duration + 1e-6; t += minor) {
    const isMajor = Math.abs(t / major - Math.round(t / major)) < 1e-6;
    const d = document.createElement("div");
    d.className = "tick" + (isMajor ? "" : " minor");
    d.style.left = t2x(t) + "px";
    if (isMajor) d.textContent = Math.round(t) + "s";
    ruler.appendChild(d);
  }
}

function render() {
  track.querySelectorAll(".seg").forEach(n => n.remove());
  S.segs.forEach((p, i) => {
    const d = document.createElement("div");
    d.className = "seg" + (i === S.sel ? " sel" : "");
    d.style.left = t2x(p[0]) + "px"; d.style.width = Math.max(2, t2x(p[1]) - t2x(p[0])) + "px";
    d.dataset.i = i;
    d.innerHTML = '<div class="h l" data-h="l"></div><div class="h r" data-h="r"></div>';
    d.title = `${fmt(p[0])}s – ${fmt(p[1])}s`;
    track.appendChild(d);
  });
  const list = $("segList"); list.innerHTML = "";
  S.segs.forEach((p, i) => {
    const row = document.createElement("div");
    row.className = "segRow" + (i === S.sel ? " sel" : "");
    row.innerHTML = `<b>#${i + 1}</b> 시작 <input type="number" step="0.1" min="0" data-k="0"> 끝 <input type="number" step="0.1" min="0" data-k="1"> <span class="len"></span>
      <button data-a="play">▶ 구간 재생</button><button data-a="del">삭제</button>`;
    const [a, b] = row.querySelectorAll("input");
    a.value = fmt(p[0]); b.value = fmt(p[1]); a.max = b.max = fmt(S.duration);
    row.querySelector(".len").textContent = `(${fmt(p[1] - p[0])}s)`;
    row.onclick = e => { if (e.target.tagName !== "INPUT" && e.target.tagName !== "BUTTON") { S.sel = i; render(); } };
    row.querySelectorAll("input").forEach(inp => inp.onchange = () => {
      const v = Math.max(0, Math.min(S.duration, Number(inp.value)));
      if (!Number.isFinite(v)) return render();
      S.segs[i][Number(inp.dataset.k)] = v;
      if (S.segs[i][0] > S.segs[i][1]) S.segs[i].reverse();
      S.sel = i; markDirty(); render();
    });
    row.querySelector('[data-a="play"]').onclick = () => playRange(p[0], p[1]);
    row.querySelector('[data-a="del"]').onclick = () => { S.segs.splice(i, 1); S.sel = -1; markDirty(); render(); };
    list.appendChild(row);
  });
  $("segCount").textContent = `(${S.segs.length}개)`;
  const pend = $("pending");
  if (S.pendingStart != null) { pend.classList.remove("hidden"); pend.style.left = t2x(S.pendingStart) + "px"; } else pend.classList.add("hidden");
  drawPlayhead();
}
function drawPlayhead() {
  if (!S.duration) return;
  $("playhead").style.left = t2x(video.currentTime || 0) + "px";
  $("timeLabel").textContent = `${fmt(video.currentTime || 0)} / ${fmt(S.duration)} s`;
}
let rangeStop = null;
function playRange(s, e) { rangeStop = e; video.currentTime = s; video.play(); }
function tick() {
  if (rangeStop != null && video.currentTime >= rangeStop) { video.pause(); rangeStop = null; }
  drawPlayhead(); requestAnimationFrame(tick);
}
requestAnimationFrame(tick);
video.addEventListener("pause", () => { rangeStop = null; });
function markDirty() { S.dirty = true; $("saveMsg").textContent = "저장 안 됨"; $("saveMsg").className = "saveMsg"; }

// ---------- pointer interactions ----------
let drag = null;
function seekTo(t) { video.currentTime = t; drawPlayhead(); }
ruler.addEventListener("pointerdown", e => {
  try { ruler.setPointerCapture(e.pointerId); } catch (_) {} drag = { mode: "seek" }; video.pause(); seekTo(x2t(e.clientX));
});
track.addEventListener("pointerdown", e => {
  if (!S.duration) return;
  e.preventDefault();
  try { track.setPointerCapture(e.pointerId); } catch (_) {}
  const t = x2t(e.clientX);
  const segEl = e.target.closest(".seg");
  if (segEl) {
    const i = Number(segEl.dataset.i); S.sel = i;
    const h = e.target.dataset.h;
    drag = h ? { mode: "resize", i, side: h === "l" ? 0 : 1 } : { mode: "move", i, off: t - S.segs[i][0], len: S.segs[i][1] - S.segs[i][0], startX: e.clientX };
  } else {
    S.segs.push([t, t]); S.sel = S.segs.length - 1;
    drag = { mode: "create", i: S.sel, anchor: t, startX: e.clientX };
  }
  video.pause(); render();
});
function onMove(e) {
  if (!drag) return;
  const t = x2t(e.clientX);
  if (drag.mode === "seek") return seekTo(t);
  const p = S.segs[drag.i];
  if (drag.mode === "create") { p[0] = Math.min(drag.anchor, t); p[1] = Math.max(drag.anchor, t); seekTo(t); }
  else if (drag.mode === "resize") {
    p[drag.side] = t; if (p[0] > p[1]) { p.reverse(); drag.side = 1 - drag.side; } seekTo(t);
  } else if (drag.mode === "move") {
    let s = Math.max(0, Math.min(S.duration - drag.len, t - drag.off)); p[0] = s; p[1] = s + drag.len;
  }
  render();
}
function onUp(e) {
  if (!drag) return;
  const d = drag; drag = null;
  if (d.mode === "seek") return;
  const p = S.segs[d.i];
  if (d.mode === "create" && (p[1] - p[0] < MIN_LEN || Math.abs(e.clientX - d.startX) < 4)) {
    S.segs.splice(d.i, 1); S.sel = -1; seekTo(d.anchor); render(); return; // a click = seek
  }
  if (d.mode === "move" && Math.abs(e.clientX - d.startX) < 3) { render(); return; }
  if (p[1] - p[0] < MIN_LEN) { S.segs.splice(d.i, 1); S.sel = -1; }
  markDirty(); render();
}
track.addEventListener("pointermove", onMove); ruler.addEventListener("pointermove", onMove);
track.addEventListener("pointerup", onUp); ruler.addEventListener("pointerup", onUp);
track.addEventListener("pointercancel", onUp); ruler.addEventListener("pointercancel", onUp);

// ---------- keyboard ----------
document.addEventListener("keydown", e => {
  if ($("app").classList.contains("hidden")) return;
  const tag = (e.target.tagName || "").toLowerCase();
  if (tag === "input" && e.target.type !== "checkbox" && e.target.type !== "range") { if (e.key === "Enter" && e.target.id === "note") save(); return; }
  if (e.code === "Space") { e.preventDefault(); video.paused ? video.play() : video.pause(); }
  else if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
    e.preventDefault(); const d = (e.shiftKey ? 0.1 : 1) * (e.key === "ArrowLeft" ? -1 : 1);
    seekTo(Math.max(0, Math.min(S.duration, video.currentTime + d)));
  } else if (e.key === "i" || e.key === "I") { S.pendingStart = video.currentTime; render(); }
  else if (e.key === "o" || e.key === "O") {
    if (S.pendingStart == null) return;
    const a = S.pendingStart, b = video.currentTime; S.pendingStart = null;
    if (Math.abs(b - a) >= MIN_LEN) { S.segs.push([Math.min(a, b), Math.max(a, b)]); S.sel = S.segs.length - 1; markDirty(); }
    render();
  } else if ((e.key === "Delete" || e.key === "Backspace") && S.sel >= 0) {
    e.preventDefault(); S.segs.splice(S.sel, 1); S.sel = -1; markDirty(); render();
  } else if (e.key === "Enter") { e.preventDefault(); save(); }
  else if (e.key === "Escape") { S.sel = -1; S.pendingStart = null; render(); }
});
$("noEvent").onchange = markDirty; $("note").oninput = markDirty;

// ---------- save ----------
function merged() {
  const iv = S.segs.map(p => [Math.min(p[0], p[1]), Math.max(p[0], p[1])]).filter(p => p[1] - p[0] >= 0.05).sort((a, b) => a[0] - b[0]);
  const out = [];
  for (const p of iv) { if (out.length && p[0] <= out[out.length - 1][1]) out[out.length - 1][1] = Math.max(out[out.length - 1][1], p[1]); else out.push(p); }
  return out;
}
async function save() {
  if (S.saving) return;
  const t = S.tasks[S.idx];
  const iv = merged();
  const noEv = $("noEvent").checked;
  if (!iv.length && !noEv) { $("saveMsg").textContent = "구간을 하나 이상 그리거나 '이벤트를 찾지 못했습니다'를 체크해 주세요."; $("saveMsg").className = "saveMsg bad"; return; }
  if (iv.length && noEv) { $("noEvent").checked = false; }
  S.saving = true; $("saveBtn").disabled = true;
  try {
    const elapsed = S.elapsedBase + (performance.now() - S.taskOpenedAt);
    const r = await api("/api/annotation", { method: "PUT", body: JSON.stringify({ annotator: S.annotator, task_id: t.task_id, intervals: iv, duration: S.duration, elapsed_ms: elapsed, no_event: !iv.length && noEv, note: $("note").value }) });
    S.saved[t.task_id] = { task_id: t.task_id, intervals: r.intervals, elapsed_ms: Math.round(elapsed), no_event: !iv.length ? 1 : 0, note: $("note").value, updated_at: r.updated_at };
    S.dirty = false;
    const n = refreshList();
    if (n === S.tasks.length && S.idx === S.tasks.length - 1) { $("done").classList.remove("hidden"); openTask(S.idx); }
    else {
      let next = S.tasks.findIndex((x, j) => j > S.idx && !S.saved[x.task_id]);
      if (next < 0) next = S.tasks.findIndex(x => !S.saved[x.task_id]);
      if (next < 0) { $("done").classList.remove("hidden"); next = Math.min(S.idx + 1, S.tasks.length - 1); }
      openTask(next);
      $("saveMsg").textContent = `문항 ${S.tasks.indexOf(t) + 1} 저장됨`; $("saveMsg").className = "saveMsg ok";
    }
  } catch (err) {
    $("saveMsg").textContent = "저장 실패: " + err.message + " (다시 눌러 주세요)"; $("saveMsg").className = "saveMsg bad";
  } finally { S.saving = false; $("saveBtn").disabled = false; }
}
$("saveBtn").onclick = save;
$("prevBtn").onclick = () => { if (S.idx > 0 && confirmLeave()) openTask(S.idx - 1); };
$("doneClose").onclick = () => $("done").classList.add("hidden");
})();
