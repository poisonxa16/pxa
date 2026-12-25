// What PXA is running and which models it can run, read from Control's own pages.
import { T, clean } from "./text.js";

export function baseName(p) {
  const s = String(p || "");
  const i = Math.max(s.lastIndexOf("/"), s.lastIndexOf("\\"));
  return i >= 0 ? s.slice(i + 1) : s;
}

export function stem(file) {
  return baseName(file).replace(/\.gguf$/i, "");
}

/** The window of the running server: per-request slot first. @param {any} props */
export function windowOf(props) {
  if (!props || typeof props !== "object") return null;
  const slot = Number(props.n_ctx_slot);
  if (slot > 0) return Math.floor(slot);
  const dg = Number(props.default_generation_settings && props.default_generation_settings.n_ctx);
  if (dg > 0) return Math.floor(dg);
  const n = Number(props.n_ctx);
  const slots = Number(props.total_slots) || 1;
  if (n > 0) return Math.floor(n / Math.max(1, slots));
  return null;
}

/** Facts about the running model. @param {any} props */
export function runningFacts(props) {
  if (!props || typeof props !== "object") return null;
  const caps = props.chat_template_caps || {};
  const ctx = windowOf(props);
  const path = props.model_path || props.model || "";
  return {
    id: baseName(path) || null,
    ctx,
    vision: !!(props.modalities && props.modalities.vision),
    tools: caps.supports_tools !== false,
    thinking: !!caps.supports_thinking,
  };
}

/** @typedef {{ id: string, path: string, size_h: string, verdict: "fits"|"tight"|"ram"|"no"|"unknown", say: string, vision: boolean, thinking: boolean, n_ctx_train: number|null }} Item */

function verdictOf(v) {
  return v === "fits" || v === "tight" || v === "ram" || v === "no" ? v : "unknown";
}

/** One sentence about the fit; empty when it just fits. */
export function fitSay(item, row, live) {
  if (item.verdict === "no") {
    let need = null;
    let have = null;
    if (row && Number(row.weights_mib) > 0) {
      need = (Number(row.weights_mib) + (Number(row.kv_mib) || 0) + (Number(row.headroom_mib) || 0)) / 1024;
      if (Number.isFinite(Number(row.have_mib))) have = Number(row.have_mib) / 1024;
    }
    if (have == null) have = live ? freeGb(live) : null;
    return T.noFit(stem(item.id), need, have);
  }
  if (item.verdict === "tight") return T.tight(stem(item.id));
  return "";
}

export function freeGb(live) {
  const cards = live && Array.isArray(live.cards) ? live.cards : [];
  if (!cards.length) return null;
  let free = 0;
  for (const c of cards) free += Math.max(0, (Number(c.mem_total_mib) || 0) - (Number(c.mem_used_mib) || 0));
  return free / 1024;
}

/**
 * Lists the models Control knows, with their fit verdicts. Never throws.
 * @param {any} client @param {{ ctx?: number }} [o]
 */
export async function listModels(client, o = {}) {
  const ctx = o.ctx && o.ctx > 0 ? Math.floor(o.ctx) : 8192;
  const [m, f, l, p] = await Promise.all([
    client.get("/api/models"),
    client.get(`/api/models/cardfit?ctx=${ctx}`),
    client.get("/api/rig/live"),
    client.get("/api/engine/props", { timeout: 5000 }),
  ]);
  if (!m.ok) return { ok: false, code: m.code || "unreachable", items: [], running: null, props: null };
  const rows = new Map();
  // Control's page names the list "models"; "rows" is accepted too.
  const fr = f.ok && f.data ? (Array.isArray(f.data.models) ? f.data.models : Array.isArray(f.data.rows) ? f.data.rows : []) : [];
  for (const r of fr) rows.set(r.path, r);
  const live = l.ok ? l.data : null;
  const list = m.data && Array.isArray(m.data.models) ? m.data.models : [];
  /** @type {Item[]} */
  const items = [];
  for (const x of list) {
    const file = x.file || baseName(x.path);
    if (!/\.gguf$/i.test(file) || /mmproj/i.test(file) || x.withdrawn) continue;
    const row = rows.get(x.path);
    if (row && row.skip) continue;
    const it = {
      cards_used: row && Number(row.cards_used) > 0 ? Number(row.cards_used) : 0,
      id: file,
      path: x.path,
      size_h: clean(x.size_h || "", 20),
      verdict: verdictOf(row && row.verdict),
      say: "",
      vision: !!x.vision,
      thinking: !!x.thinking,
      n_ctx_train: Number(x.n_ctx_train) > 0 ? Number(x.n_ctx_train) : null,
    };
    it.say = fitSay(it, row, live);
    items.push(it);
  }
  const facts = p.ok ? runningFacts(p.data) : null;
  const cards = f.ok && f.data && Array.isArray(f.data.cards) ? f.data.cards : [];
  return { ok: true, items, running: facts && facts.id, props: p.ok ? p.data : null, facts, live, cards };
}

/** Find a model by what the member typed: exact file, file without .gguf, then a unique part. @param {Item[]} items @param {string} name */
export function findModel(items, name) {
  const n = String(name || "").trim().toLowerCase();
  if (!n) return null;
  const exact = items.find((i) => i.id.toLowerCase() === n || stem(i.id).toLowerCase() === n);
  if (exact) return exact;
  const part = items.filter((i) => i.id.toLowerCase().includes(n));
  return part.length === 1 ? part[0] : null;
}
