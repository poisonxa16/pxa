// Starting a model through Control: stop, then start with the last request and only the model changed.
import { listModels, findModel, stem, baseName } from "./models.js";
import { T, clean } from "./text.js";
import { TIMEOUT } from "./http.js";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** none | loading | ready | stopping, from /api/status. @param {any} st */
export function phaseOf(st) {
  if (!st || !st.running) return "none";
  const ph = String(st.phase || "").toLowerCase();
  if (ph.startsWith("stopping") || ph.startsWith("stuck")) return "stopping";
  if (ph === "listening" || ph.startsWith("ready")) return "ready";
  if (ph.startsWith("loading") || ph === "weights on the gpus" || ph.startsWith("starting")) return "loading";
  if (st.health && (st.health === "ok" || st.health.ok === true || st.health.status === "ok")) return "ready";
  return "ready";
}

export function pctOf(st) {
  const p = st && st.load_progress && Number(st.load_progress.percent);
  return Number.isFinite(p) ? p : null;
}

/** The sentence for a code that came from the network, never a stack. */
export function sayCode(code, ctx = {}) {
  switch (code) {
    case "unreachable":
    case "timeout":
      return ctx.where === "other-pc" ? T.otherDown(ctx.url || "", !ctx.lan) : code === "timeout" ? T.timeout() : T.off();
    case "needs_secret":
      return T.needsSecret();
    case "unauthorized":
      return T.badSecret();
    case "rate_limited":
      return T.rateLimited();
    case "no_engine":
      return T.noModel();
    default:
      return T.unknown(code);
  }
}

/**
 * Card indexes for a first start: the cards with the most free memory right now (cards that already
 * hold something else come last), as many as the best fit used, else one. Never a guess like "card 0"
 * when Control told us which cards exist.
 */
export function pickGpus(list, item) {
  const n = Math.max(1, item.cards_used || 0);
  const live = list && list.live && Array.isArray(list.live.cards) ? list.live.cards : [];
  const free = new Map();
  for (const c of live) {
    const i = Number(c.index);
    if (Number.isInteger(i)) free.set(i, Math.max(0, (Number(c.mem_total_mib) || 0) - (Number(c.mem_used_mib) || 0)));
  }
  const known = (list.cards || []).map((c) => Number(c.index)).filter((x) => Number.isInteger(x));
  const all = known.length ? known : [...free.keys()];
  if (!all.length) return [0];
  // most free memory first; the order Control gave breaks ties
  const ranked = all.map((i, pos) => ({ i, pos, f: free.has(i) ? free.get(i) : 0 })).sort((x, y) => y.f - x.f || x.pos - y.pos);
  const pick = ranked.slice(0, Math.min(n, ranked.length)).map((r) => r.i);
  return pick.sort((x, y) => x - y);
}

async function waitStopped(client, ms = 25000) {
  const end = Date.now() + ms;
  while (Date.now() < end) {
    const s = await client.get("/api/status", { timeout: TIMEOUT.status });
    if (s.ok && !(s.data && s.data.running)) return true;
    if (!s.ok && s.code === "unreachable") return false;
    await sleep(700);
  }
  return false;
}

/**
 * @param {any} client @param {string} id @param {number} [ctx] @param {{ where?: string, lan?: boolean }} [env]
 * @returns {Promise<{ result: "started"|"already"|"refused", say: string, code?: string, model?: string }>}
 */
export async function startModel(client, id, ctx, env = {}) {
  const sc = { where: env.where, url: client.url, lan: env.lan };
  try {
    const list = await listModels(client, { ctx });
    if (!list.ok) return { result: "refused", say: sayCode(list.code, sc), code: list.code };
    const item = findModel(list.items, id);
    if (!item) return { result: "refused", say: T.unknownModel(id), code: "unknown_model" };
    const name = stem(item.id);
    if (item.verdict === "no") return { result: "refused", say: item.say || T.noFit(name, null, null), code: "no_fit", model: item.id };

    const st = await client.get("/api/status", { timeout: TIMEOUT.status });
    if (!st.ok) return { result: "refused", say: sayCode(st.code, sc), code: st.code };
    const s = st.data || {};
    let body;
    if (s.running) {
      if (baseName(s.model || "") === item.id && !ctx) {
        return { result: "already", say: phaseOf(s) === "ready" ? T.already(name) : T.loading(name), model: item.id };
      }
      body = { ...(s.request && typeof s.request === "object" ? s.request : {}), model: item.path };
      delete body.sid;
      if (ctx) body.ctx = Math.floor(ctx);
      const stop = await client.post("/api/stop", {}, { timeout: TIMEOUT.start });
      if (!stop.ok) {
        const busy = stop.status === 409 || stop.code === "conflict" || stop.code === "busy";
        return { result: "refused", say: busy ? T.busy() : sayCode(stop.code, sc), code: stop.code };
      }
      if (!(await waitStopped(client))) return { result: "refused", say: T.busy(), code: "busy", model: item.id };
    } else {
      body = { model: item.path, gpus: pickGpus(list, item) };
      if (ctx) body.ctx = Math.floor(ctx);
    }
    let r = await client.post("/api/start", body, { timeout: TIMEOUT.start });
    if (!r.ok && /stop it first/i.test(textOf(r))) {
      if (await waitStopped(client, 15000)) r = await client.post("/api/start", body, { timeout: TIMEOUT.start });
    }
    const failed = !r.ok || (r.data && r.data.ok === false);
    if (failed) {
      if (r.status === 409 || r.code === "busy") return { result: "refused", say: T.busy(), code: "busy", model: item.id };
      if (!r.ok && (r.code === "unreachable" || r.code === "timeout" || r.code === "unauthorized" || r.code === "needs_secret" || r.code === "rate_limited")) {
        return { result: "refused", say: sayCode(r.code, sc), code: r.code };
      }
      return { result: "refused", say: T.startFailed(name, textOf(r)), code: "start_failed", model: item.id };
    }
    const say = item.verdict === "tight" ? `${T.loading(name)} ${T.tight(name)}` : T.loading(name);
    return { result: "started", say, model: item.id };
  } catch (e) {
    return { result: "refused", say: T.unknown(e && e.code ? e.code : "start"), code: "internal" };
  }
}

function textOf(r) {
  const d = r.data || {};
  return clean(d.text || d.error || "", 200);
}

/** One look at how far the load is. @returns {Promise<{ state: "idle"|"loading"|"ready"|"failed", pct: number|null, say: string, model?: string }>} */
export async function loadProgress(client, env = {}) {
  const st = await client.get("/api/status", { timeout: TIMEOUT.status });
  if (!st.ok) return { state: "failed", pct: null, say: sayCode(st.code, { where: env.where, url: client.url, lan: env.lan }) };
  const s = st.data || {};
  const ph = phaseOf(s);
  const name = s.model ? stem(baseName(s.model)) : "";
  if (ph === "ready") return { state: "ready", pct: 100, say: T.ready(name), model: name };
  if (ph === "loading") {
    const p = pctOf(s);
    return { state: "loading", pct: p, say: p != null ? T.loadingPct(name, p) : T.loading(name), model: name };
  }
  if (ph === "stopping") return { state: "loading", pct: null, say: T.loading(name || "the model") };
  const le = s.last_end;
  if (le && le.how === "self") return { state: "failed", pct: null, say: clean(le.text || le.say || le.why || "", 200) || T.startFailed(name || "The model", "") };
  return { state: "idle", pct: null, say: T.noModel() };
}

/** Wait until the server answers or fails. For the hook that runs before a request. */
export async function waitReady(client, { timeoutMs = 300000, onProgress, env } = {}) {
  const end = Date.now() + timeoutMs;
  for (;;) {
    const p = await loadProgress(client, env);
    if (p.state === "ready" || p.state === "failed" || p.state === "idle") return p;
    if (onProgress) onProgress(p);
    if (Date.now() > end) return { ...p, state: "failed", say: T.timeout() };
    await sleep(1500);
  }
}
