// TimeDuet human-baseline annotation API + static assets.
const json = (obj, status = 200) => new Response(JSON.stringify(obj), {
  status, headers: { "content-type": "application/json; charset=utf-8", "cache-control": "no-store" } });

const NAME_RE = /^[\p{L}\p{N} _.\-]{1,40}$/u;
const TASK_RE = /^t\d{3}$/;
const BLOCK_RE = /(익명|무명|아무개|테스트|참가자|평가자|사용자|이름|홍길동|anonymous|anon|unknown|test|user|annotator|guest|none|noname|nickname|asdf|qwer|abc)/i;
function isRealName(n) {
  const t = n.replace(/\s+/g, " ").trim();
  if (/\d/.test(t) || /[_.]/.test(t) || BLOCK_RE.test(t.replace(/\s/g, ""))) return false;
  if (/^[가-힣]{2,5}$/.test(t)) return true;
  return /^[A-Za-z][A-Za-z\-']+( [A-Za-z][A-Za-z\-']+)+$/.test(t) && t.length <= 40;
}

function cleanIntervals(raw, maxT) {
  if (!Array.isArray(raw) || raw.length > 50) return null;
  const iv = [];
  for (const p of raw) {
    if (!Array.isArray(p) || p.length !== 2) return null;
    let [s, e] = p.map(Number);
    if (!Number.isFinite(s) || !Number.isFinite(e)) return null;
    s = Math.max(0, Math.min(maxT, s)); e = Math.max(0, Math.min(maxT, e));
    if (e - s >= 0.05) iv.push([Math.round(s * 1000) / 1000, Math.round(e * 1000) / 1000]);
  }
  iv.sort((a, b) => a[0] - b[0]);
  const out = [];
  for (const p of iv) {
    if (out.length && p[0] <= out[out.length - 1][1]) out[out.length - 1][1] = Math.max(out[out.length - 1][1], p[1]);
    else out.push(p);
  }
  return out;
}

async function sha256(s) {
  const d = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(s));
  return [...new Uint8Array(d)].map(b => b.toString(16).padStart(2, "0")).join("");
}

export default {
  async fetch(request, env) {
    const url = new URL(request.url);
    if (!url.pathname.startsWith("/api/")) return env.ASSETS.fetch(request);
    const key = request.headers.get("x-access-key") || url.searchParams.get("k") || "";
    if (url.pathname === "/api/export") {
      if (!env.ADMIN_KEY || (await sha256(url.searchParams.get("admin") || "")) !== env.ADMIN_KEY) return json({ error: "forbidden" }, 403);
      const { results } = await env.DB.prepare("SELECT * FROM annotations ORDER BY annotator, task_id").all();
      return json({ exported_at: new Date().toISOString(), rows: results.map(r => ({ ...r, intervals: JSON.parse(r.intervals) })) });
    }
    if (env.ACCESS_KEY && key !== env.ACCESS_KEY) return json({ error: "invalid access key" }, 401);
    if (url.pathname === "/api/check") return json({ ok: true });
    if (url.pathname === "/api/progress" && request.method === "GET") {
      const a = (url.searchParams.get("annotator") || "").trim();
      if (!NAME_RE.test(a)) return json({ error: "bad annotator" }, 400);
      const { results } = await env.DB.prepare("SELECT task_id, intervals, elapsed_ms, no_event, note, updated_at FROM annotations WHERE annotator = ?").bind(a).all();
      return json({ annotator: a, rows: results.map(r => ({ ...r, intervals: JSON.parse(r.intervals) })) });
    }
    if (url.pathname === "/api/annotation" && request.method === "PUT") {
      let b; try { b = await request.json(); } catch { return json({ error: "bad json" }, 400); }
      const a = String(b.annotator || "").trim();
      if (!NAME_RE.test(a) || !TASK_RE.test(String(b.task_id || ""))) return json({ error: "bad input" }, 400);
      if (!isRealName(a)) return json({ error: "실명을 입력해 주세요" }, 400);
      const iv = cleanIntervals(b.intervals, Number(b.duration) > 0 ? Math.min(Number(b.duration), 600) : 600);
      if (!iv) return json({ error: "bad intervals" }, 400);
      const noEvent = b.no_event ? 1 : 0;
      if (!iv.length && !noEvent) return json({ error: "empty" }, 400);
      const now = new Date().toISOString();
      const elapsed = Number.isFinite(Number(b.elapsed_ms)) ? Math.round(Number(b.elapsed_ms)) : null;
      const note = String(b.note || "").slice(0, 500);
      await env.DB.batch([
        env.DB.prepare(`INSERT INTO annotations (annotator, task_id, intervals, elapsed_ms, no_event, note, user_agent, updated_at)
          VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)
          ON CONFLICT(annotator, task_id) DO UPDATE SET intervals=?3, elapsed_ms=?4, no_event=?5, note=?6, user_agent=?7, updated_at=?8`)
          .bind(a, b.task_id, JSON.stringify(iv), elapsed, noEvent, note, (request.headers.get("user-agent") || "").slice(0, 200), now),
        env.DB.prepare("INSERT INTO annotation_log (annotator, task_id, intervals, elapsed_ms, created_at) VALUES (?, ?, ?, ?, ?)")
          .bind(a, b.task_id, JSON.stringify(iv), elapsed, now),
      ]);
      return json({ ok: true, intervals: iv, updated_at: now });
    }
    return json({ error: "not found" }, 404);
  },
};
