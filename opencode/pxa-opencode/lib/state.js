// What the plugin keeps while OpenCode runs: the shared connection to PXA, the notice throttle, which folders were
// auto-loaded, and how far a memory job is. Nothing here holds folder text, and nothing here is written to disk
// except small numbers (a file count) in OpenCode's own plugin storage.
import { discover, clearDiscoverCache } from "./discover.js";
import { PxaClient, TIMEOUT } from "./http.js";
import { Auth } from "./auth.js";
import { T, clean } from "./text.js";
import { sayCode, phaseOf } from "./start.js";
import { runningFacts, baseName, stem, windowOf } from "./models.js";
import { cardsOf, folderLabel, tidy } from "./memory.js";

const NOTICE_MS = 5 * 60 * 1000;
const DOWN_MS = 3000;

export class Runtime {
  /**
   * @param {{ storage?: any, getSecret?: () => Promise<string|null|undefined>, getSecrets?: () => Promise<Array<{label?:string,value:string}>>, env?: object, fetchImpl?: typeof fetch,
   *   pluginDir?: string, url?: string, now?: () => number, sleep?: (ms:number)=>Promise<void>, pollMs?: number, maxJobMs?: number, home?: string }} o
   */
  constructor(o = {}) {
    this.storage = o.storage || null;
    this.getSecret = o.getSecret || (async () => null);
    this.getSecrets = o.getSecrets || null;
    this.env = o.env || process.env;
    this.fetchImpl = o.fetchImpl || globalThis.fetch;
    this.pluginDir = o.pluginDir;
    this.url = o.url;
    this.home = o.home;
    this.now = o.now || Date.now;
    this.sleep = o.sleep;
    this.pollMs = o.pollMs;
    this.maxJobMs = o.maxJobMs;
    this.auth = new Auth({ getSecret: () => this.getSecret(), getSecrets: this.getSecrets ? () => this.getSecrets() : null, storage: this.storage, now: this.now });
    /** @type {PxaClient|null} */
    this.client = null;
    this.downUntil = 0;
    this.lastDown = null;
    this.notices = new Map();
    /** @type {((n:{level:string,text:string})=>void)|null} */
    this.emit = null;
    this.autoDone = new Set();
    /** @type {Map<string, any>} progress of a memory job per directory */
    this.progress = new Map();
    /** @type {Map<string, Promise<any>>} */
    this.running = new Map();
    this.ctxUsed = null;
    this.counts = {
      get: async (name) => {
        if (!this.storage) return 0;
        return Number(await this.storage.get(countKey(name))) || 0;
      },
      set: async (name, n) => {
        if (!this.storage) return;
        if (n) await this.storage.set(countKey(name), n);
        else if (typeof this.storage.remove === "function") await this.storage.remove(countKey(name));
      },
    };
  }

  sleepMs(ms) {
    return this.sleep ? this.sleep(ms) : new Promise((r) => setTimeout(r, ms));
  }

  /** Where PXA is and a client for it. Never throws. */
  async connect() {
    try {
      if (this.now() < this.downUntil && this.lastDown) return this.lastDown;
      const d = await discover({ url: this.url, pluginDir: this.pluginDir, env: this.env, fetchImpl: this.fetchImpl, home: this.home });
      if (!d.up) {
        this.lastDown = { up: false, code: "off", where: d.where, url: d.url, lan: d.lan, say: sayCode("unreachable", { where: d.where, url: d.url, lan: d.lan }) };
        this.downUntil = this.now() + DOWN_MS;
        return this.lastDown;
      }
      this.downUntil = 0;
      this.lastDown = null;
      this.auth.setRunToken(d.token);
      if (!this.client || this.client.url !== d.url.replace(/\/+$/, "")) {
        this.client = new PxaClient({ url: d.url, auth: this.auth, fetchImpl: this.fetchImpl });
      }
      const env = {
        where: d.where, url: d.url, lan: d.lan, version: d.version, counts: this.counts,
        sleep: this.sleep, pollMs: this.pollMs, maxJobMs: this.maxJobMs,
      };
      return { up: true, client: this.client, env, d };
    } catch {
      return { up: false, code: "off", where: "this-pc", url: "", lan: false, say: T.off() };
    }
  }

  /**
   * Run a call against PXA. fn gets (client, env) and returns an object; a failure sentence in `say` is kept.
   * @template T
   * @param {(client: PxaClient, env: any) => Promise<T>} fn
   * @returns {Promise<T | { ok: false, code: string, say: string }>}
   */
  async run(fn) {
    const c = await this.connect();
    if (!c.up) return { ok: false, code: "off", say: c.say };
    try {
      const r = /** @type {any} */ (await fn(c.client, c.env));
      if (r && (r.code === "unreachable" || r.code === "timeout")) clearDiscoverCache();
      return r;
    } catch {
      return { ok: false, code: "internal", say: T.unknown("internal") };
    }
  }

  /** One short line for a member, at most once per five minutes per kind. */
  notice(key, level, text) {
    const t = this.now();
    const at = this.notices.get(key);
    if (at != null && t - at < NOTICE_MS) return false;
    this.notices.set(key, t);
    if (this.emit) {
      try {
        this.emit({ level, text: clean(text, 400) });
      } catch {
        /* a notice that cannot be shown is not an error */
      }
    }
    return true;
  }

  /** Run `fn` once per key at a time; a second caller gets the same promise. */
  once(key, fn) {
    const p = this.running.get(key);
    if (p) return p;
    const q = Promise.resolve()
      .then(fn)
      .finally(() => this.running.delete(key));
    this.running.set(key, q);
    return q;
  }

  /** The `status` answer: everything a status page needs, in one call. */
  async getStatus(directory) {
    const folder = { name: folderLabel(directory || "."), remembered: false };
    const empty = { model: null, phase: "none", cards: [], speed: null, context: null, memory: null, folder };
    const c = await this.connect();
    if (!c.up) return { ok: true, up: false, say: c.say, where: c.where, url: c.url, version: null, ...empty };
    const cl = c.client;
    const [st, pr, live, sp, ss] = await Promise.all([
      cl.get("/api/status", { timeout: TIMEOUT.status }),
      cl.get("/api/engine/props", { timeout: TIMEOUT.status }),
      cl.get("/api/rig/live", { timeout: TIMEOUT.status }),
      cl.get("/api/engine/pxa/speed", { timeout: TIMEOUT.status }),
      cl.get("/api/chat/states", { timeout: TIMEOUT.other }),
    ]);
    if (!st.ok) {
      if (["unauthorized", "needs_secret", "rate_limited"].includes(st.code)) return { ok: false, code: st.code, say: sayCode(st.code, c.env) };
      if (st.code === "unreachable" || st.code === "timeout") {
        clearDiscoverCache();
        return { ok: true, up: false, say: sayCode(st.code, c.env), where: c.where, url: c.env.url, version: null, ...empty };
      }
      return { ok: false, code: st.code || "error", say: T.unknown(st.code) };
    }
    const s = st.data || {};
    let phase = phaseOf(s);
    let note = "";
    // The engine answers but Control does not hold it (it was started by hand): say so, show what it is.
    if (phase === "none" && pr.ok) {
      const f0 = runningFacts(pr.data);
      if (f0 && f0.id) {
        phase = "ready";
        note = T.detached();
      }
    }
    const facts = phase === "ready" && pr.ok ? runningFacts(pr.data) : null;
    const name = facts && facts.id ? stem(facts.id) : s.model ? stem(baseName(s.model)) : null;
    const model = phase === "none" || !name
      ? null
      : { name, ctx: facts ? facts.ctx || 0 : 0, vision: !!(facts && facts.vision), tools: !!(facts && facts.tools), thinking: !!(facts && facts.thinking) };
    const cards = live.ok && live.data && Array.isArray(live.data.cards)
      ? live.data.cards.map((x) => ({ name: clean(x.name, 60), used_mib: Number(x.mem_used_mib) || 0, total_mib: Number(x.mem_total_mib) || 0 }))
      : [];
    const speed = sp.ok && sp.data && (Number(sp.data.prefill_tps) || Number(sp.data.decode_tps))
      ? { prefill_tps: Number(sp.data.prefill_tps) || 0, decode_tps: Number(sp.data.decode_tps) || 0 }
      : null;
    let memory = null;
    if (ss.ok && ss.data && ss.data.on !== false) {
      const on = ss.data.plug && ss.data.plug.on;
      folder.remembered = cardsOf(ss.data, directory || ".").length > 0;
      if (on && on.name) {
        let files = 0;
        try {
          files = await this.counts.get(on.name);
        } catch {
          files = 0;
        }
        memory = { name: tidy(String(on.name).replace(/^opencode · /, "").replace(/ · [0-9a-f]{6}$/, ""), 60), tokens: Number(on.tokens) || 0, files };
      }
    }
    const total = facts && facts.ctx ? facts.ctx : windowOf(pr.ok ? pr.data : null);
    const context = phase === "ready" && total ? { used: this.ctxUsed != null ? this.ctxUsed : memory ? memory.tokens : 0, total } : null;
    return {
      ok: true, up: true, say: note, where: c.env.where, url: c.env.url, version: c.env.version || null,
      model, phase, cards, speed, context, memory, folder,
    };
  }
}

function countKey(name) {
  const h = String(name).split(" · ").pop();
  return `files.${/^[0-9a-f]{6}$/.test(h) ? h : "x"}`;
}
