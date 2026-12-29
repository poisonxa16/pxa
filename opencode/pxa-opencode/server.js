// PXA for OpenCode, server part. Connects OpenCode to the member's own PXA server and PXA Control:
// a "PXA" provider with the real window of the running model, the other models (picking one starts it),
// long memory per folder, and a few slash commands. Everything stays on the PXA address; nothing is sent elsewhere.
// Every hook catches its own errors: PXA being off never breaks OpenCode.
import { fileURLToPath } from "node:url";
import { dirname } from "node:path";
import { Pxa } from "./rpc.js";
import { Runtime } from "./lib/state.js";
import { PxaClient } from "./lib/http.js";
import { T, clean } from "./lib/text.js";
import { buildProviderInfo, PROVIDER_ID, INTEGRATION_ID, emptyProvider } from "./lib/provider.js";
import { makeOps, registerCommands } from "./lib/commands.js";
import { startModel, waitReady, phaseOf } from "./lib/start.js";
import { loadFolder, realDir } from "./lib/memory.js";
import { baseName } from "./lib/models.js";

/** @type {any} */
let Plugin = { define: (d) => d };
/** @type {any} */
let Model = null;
/** @type {any} */
let Provider = null;
try {
  const m = await import("@opencode/plugin");
  if (m && m.Plugin && typeof m.Plugin.define === "function") Plugin = m.Plugin;
  Model = (m && m.Model) || null;
  Provider = (m && m.Provider) || null;
} catch {
  /* running outside OpenCode (tests): Plugin.define is the identity */
}

const SETUP_WAIT_MS = 6000;
const AUTOLOAD_WAIT_MS = 4000;
const ENSURE_WAIT_MS = 240000;
const ENSURE_CACHE_MS = 10000;
const TOUCH_MS = 15000;
const TOUCH_WAIT_MS = 4000;
const PLUG_CHECK_MS = 10000;
const PROMPT_DOWN_MS = 45000;
const SESSION_LOOK_MS = 1500;
// when to look at PXA again after the start (milliseconds)
const LOOK_AT_MS = [2000, 6000, 15000, 30000, 60000];
const EMPTY_EVERY_MS = 20000;

/** A promise that gives up after ms with `fallback`. Never rejects. */
function within(p, ms, fallback) {
  return new Promise((resolve) => {
    const t = setTimeout(() => resolve(fallback), ms);
    if (typeof t.unref === "function") t.unref();
    Promise.resolve(p).then(
      (v) => {
        clearTimeout(t);
        resolve(v);
      },
      () => {
        clearTimeout(t);
        resolve(fallback);
      },
    );
  });
}

/** OpenCode's own constructors for Model.Info and Provider.Info, when its helpers are there. */
function helpers() {
  const h = {};
  try {
    if (Model && Model.Info && typeof Model.Info.default === "function") {
      h.modelDefault = (p, id) => Model.Info.default(Provider && Provider.ID ? Provider.ID.make(p) : p, Model.ID ? Model.ID.make(id) : id);
    }
    if (Provider && Provider.Info && typeof Provider.Info.empty === "function") {
      h.providerEmpty = (id) => Provider.Info.empty(Provider.ID ? Provider.ID.make(id) : id);
    }
  } catch {
    /* the plain shapes in lib/provider.js are used instead */
  }
  return h;
}

/** The directory the plugin was loaded for. */
function directoryOf(ctx) {
  try {
    return (ctx.location && ctx.location.directory) || process.cwd();
  } catch {
    return process.cwd();
  }
}

/** Remove OpenCode's dummy Authorization and set PXA's own header, on a plain headers object. */
function applyHeaders(obj, add) {
  for (const k of Object.keys(obj)) if (/^(authorization|cookie|x-pxa-token)$/i.test(k)) delete obj[k];
  if (add) for (const [k, v] of Object.entries(add)) obj[k] = v;
}

/** Same, on a Headers object. */
function applyHeadersObject(h, add) {
  try {
    h.delete("authorization");
    h.delete("cookie");
    h.delete("x-pxa-token");
    if (add) for (const [k, v] of Object.entries(add)) h.set(k, v);
  } catch {
    /* headers that cannot be changed are left alone */
  }
}

/**
 * The plugin. Exported by name so tests can run it with a stand-in context.
 * @param {any} ctx @param {{ env?: object, fetchImpl?: typeof fetch, url?: string, home?: string, sleep?: any, pollMs?: number, maxJobMs?: number, pluginDir?: string }} [opts]
 */
export async function setupPlugin(ctx, opts = {}) {
  const log = (e) => {
    try {
      if (ctx.log && typeof ctx.log.warn === "function") ctx.log.warn(clean(e && e.message, 200));
    } catch {
      /* no log, no problem */
    }
  };
  const guard = async (fn, fallback) => {
    try {
      return await fn();
    } catch (e) {
      log(e);
      return fallback;
    }
  };

  // The one credential OpenCode calls active (used when it cannot list them all).
  const singleSecret = async () => {
    try {
      const conn = await ctx.integration.connection.active(INTEGRATION_ID);
      if (!conn) return [];
      const cred = await ctx.integration.connection.resolve(conn);
      return cred && cred.key ? [{ label: conn.label ? String(conn.label) : "", value: String(cred.key) }] : [];
    } catch {
      return [];
    }
  };

  const rt = new Runtime({
    storage: ctx.storage,
    getSecret: async () => {
      try {
        const conn = await ctx.integration.connection.active(INTEGRATION_ID);
        if (!conn) return null;
        const cred = await ctx.integration.connection.resolve(conn);
        return cred && cred.key ? String(cred.key) : null;
      } catch {
        return null;
      }
    },
    // OpenCode may keep several stored credentials for PXA (labels "pxa", "pxa 2", ...). After a restart it names
    // the oldest as the active one, which may be a wrong password. So all of them are read (newest first); the
    // plugin tries at most three, each once, and remembers the label of the one that worked.
    getSecrets: async () => {
      if (typeof ctx.integration.get !== "function") return singleSecret();
      const out = [];
      let conns = [];
      try {
        const got = await ctx.integration.get({ integrationID: INTEGRATION_ID });
        const info = got && got.data ? got.data : got;
        conns = ((info && info.connections) || []).filter((x) => x && (x.type === "credential" || x.type === "env"));
      } catch {
        // OpenCode does not know the integration yet (the first second after a start): no secret yet, the next call sees them all
        return [];
      }
      if (!conns.length) return singleSecret();
      // newest first: the ids grow with time (OpenCode also lists the newest first)
      conns.sort((a, b) => String(b.id || "").localeCompare(String(a.id || "")));
      for (const conn of conns) {
        if (out.length >= 6) break;
        try {
          const cred = await ctx.integration.connection.resolve(conn);
          if (cred && cred.key) out.push({ label: conn.label ? String(conn.label) : "", value: String(cred.key) });
        } catch {
          /* one unreadable credential does not stop the others */
        }
      }
      return out;
    },
    env: opts.env,
    fetchImpl: opts.fetchImpl,
    url: opts.url,
    home: opts.home,
    sleep: opts.sleep,
    pollMs: opts.pollMs,
    maxJobMs: opts.maxJobMs,
    pluginDir: opts.pluginDir || dirname(fileURLToPath(import.meta.url)),
  });

  // ---- provider ----
  const source = { info: null, models: [], sig: "" };
  const h = helpers();
  const emptySource = (url) => ({
    info: {
      ...(h.providerEmpty || emptyProvider)(PROVIDER_ID),
      name: "PXA",
      activation: "enabled",
      package: "@opencode/ai/providers/openai-compatible",
      settings: { baseURL: `${(url || "http://127.0.0.1:7777").replace(/\/+$/, "")}/api/engine/v1`, apiKey: "pxa" },
    },
    models: [],
  });

  /** Read PXA and rebuild the provider data. @returns {Promise<boolean>} true when it changed */
  async function rebuild() {
    const c = await rt.connect();
    let next;
    if (!c.up) {
      // keep what we had; the models stay listed until PXA answers again
      if (source.info) return false;
      next = emptySource(c.url);
    } else {
      const b = await buildProviderInfo(c.client, { helpers: h });
      if (!b.ok && source.info) return false;
      next = { info: b.info, models: b.models };
    }
    const sig = JSON.stringify([next.info.settings, next.models.map((m) => [m.id, m.limit && m.limit.context, m.name, m.capabilities, m.variants])]);
    const changed = sig !== source.sig;
    source.info = next.info;
    source.models = next.models;
    source.sig = sig;
    return changed;
  }

  // a throttled refresh: PXA may have come up, moved, or got a new model since OpenCode started
  let lastTouch = 0;
  async function touch(force = false) {
    const t = Date.now();
    if (!force && t - lastTouch < TOUCH_MS) return;
    lastTouch = t;
    await within(refresh(), TOUCH_WAIT_MS, null);
  }

  async function refresh() {
    await guard(async () => {
      if (await rebuild()) {
        if (ctx.provider && typeof ctx.provider.reload === "function") await ctx.provider.reload();
        if (ctx.model && typeof ctx.model.reload === "function") await ctx.model.reload();
      }
    });
  }

  await within(guard(() => rebuild()), SETUP_WAIT_MS, false);
  if (!source.info) {
    const e = emptySource("");
    source.info = e.info;
    source.models = e.models;
  }
  await guard(() =>
    ctx.provider.transform((editor) => {
      editor.add({ info: source.info, models: source.models });
    }),
  );

  // A second and third look soon after the start. The first read often runs before OpenCode can hand over the saved
  // password (or before PXA is up), and without these the list stays empty until the member types a /pxa command.
  const looks = Array.isArray(opts.lookAtMs) ? opts.lookAtMs : LOOK_AT_MS;
  for (const ms of looks) {
    const tm = setTimeout(() => {
      void guard(() => touch(true));
    }, ms);
    if (tm && typeof tm.unref === "function") tm.unref();
  }
  // While the list is still empty (PXA off, or no password given yet) look again every 20 s, so it fills by itself
  // after the member connects or starts PXA. Once there is a list this stops looking.
  const every = Number.isFinite(opts.emptyEveryMs) ? opts.emptyEveryMs : EMPTY_EVERY_MS;
  if (every > 0) {
    const iv = setInterval(() => {
      if (source.models.length > 0) clearInterval(iv);
      else void guard(() => touch(true));
    }, every);
    if (iv && typeof iv.unref === "function") iv.unref();
  }

  // ---- password / token: OpenCode's own key store ----
  await guard(() =>
    ctx.integration.transform((editor) => {
      if (editor.method && typeof editor.method.update === "function") {
        editor.method.update({
          integrationID: INTEGRATION_ID,
          method: { id: "key", type: "key", label: "PXA Control password or access token" },
        });
      }
    }),
  );

  // ---- operations, commands, RPC ----
  const ops = makeOps(rt, { refresh, touch: () => touch(true) });
  let registration = null;
  rt.emit = (n) => {
    if (!registration || !registration.events || typeof registration.events.emit !== "function") return;
    Promise.resolve(registration.events.emit("notice", { level: n.level === "warn" ? "warn" : "info", text: n.text })).catch(() => {});
  };

  await guard(() => registerCommands(ctx, ops, () => directoryOf(ctx), { notify: (level, text) => rt.emit && rt.emit({ level, text }) }));

  // every handler answers; none throws
  const wrap = (fn, bad = "internal") => async (input) => {
    try {
      const r = await fn(input || {});
      return r && typeof r === "object" ? r : { ok: false, code: bad, say: T.unknown(bad) };
    } catch {
      return { ok: false, code: bad, say: T.unknown(bad) };
    }
  };
  const dirOf = (i) => (i && typeof i.directory === "string" && i.directory ? i.directory : directoryOf(ctx));
  registration = await guard(() =>
    ctx.rpc.register(Pxa, {
      status: wrap((i) => ops.status(dirOf(i))),
      models: wrap(() => ops.models()),
      use: wrap((i) => ops.use({ model: i.model, ctx: i.ctx })),
      "load.progress": wrap(() => ops.loadProgress()),
      "memory.info": wrap((i) => ops.memoryInfo(dirOf(i))),
      "memory.read": wrap((i) => ops.memoryRead(dirOf(i))),
      "memory.progress": wrap((i) => ops.memoryProgress(dirOf(i))),
      "memory.load": wrap((i) => ops.memoryLoad(dirOf(i))),
      "memory.forget": wrap((i) => ops.memoryForget(dirOf(i))),
      "connect.check": wrap(() => ops.connectCheck()),
    }),
    null,
  );

  // ---- before each request to PXA: right credentials, right model running ----
  // Each chat window remembers the model it asked for last. The engine is swapped only when this window picked a
  // different model than before (or asks for the first time). Otherwise a window that still names an old model
  // would pull the engine back each time another window or Control picked a new one.
  const asked = new Map();
  let ensured = { id: "", until: 0 };
  async function ensureLoaded(modelID, windowID) {
    if (!modelID) return;
    const wid = windowID || "?";
    const changed = asked.get(wid) !== modelID;
    if (!changed && Date.now() < ensured.until && ensured.id === modelID) return;
    const c = await rt.connect();
    if (!c.up) return;
    const st = await c.client.get("/api/status", { timeout: 5000 });
    if (!st.ok) return;
    const s = st.data || {};
    const same = s.running && baseName(s.model || "") === modelID;
    const phase = phaseOf(s);
    if (same && phase === "ready") {
      asked.set(wid, modelID);
      ensured = { id: modelID, until: Date.now() + ENSURE_CACHE_MS };
      return;
    }
    if (same && phase === "loading") {
      asked.set(wid, modelID);
      rt.notice("loading:" + modelID, "info", T.loading(modelID.replace(/\.gguf$/i, "")));
      await waitReady(c.client, { timeoutMs: ENSURE_WAIT_MS, env: c.env });
      return;
    }
    if (!changed && s.running) {
      // another window or Control picked a different model: leave it running, say so once
      const now = baseName(s.model || "").replace(/\.gguf$/i, "");
      rt.notice("other:" + now, "info", `PXA is running ${now}. Type /pxa-model ${modelID.replace(/\.gguf$/i, "")} to switch back.`);
      return;
    }
    asked.set(wid, modelID);
    const r = await startModel(c.client, modelID, undefined, c.env);
    if (r.result === "refused") {
      // not one of our models, or it does not fit: say it once and let the request go on
      if (r.code !== "unknown_model") rt.notice("refused:" + modelID, "warn", r.say);
      return;
    }
    if (r.result === "started") {
      rt.notice("start:" + modelID, "info", r.say);
      const p = await waitReady(c.client, { timeoutMs: ENSURE_WAIT_MS, env: c.env });
      if (p.state === "ready") {
        ensured = { id: modelID, until: Date.now() + ENSURE_CACHE_MS };
        await refresh();
      } else {
        rt.notice("failed:" + modelID, "warn", p.say);
      }
    }
  }

  async function authFor() {
    const c = await rt.connect();
    if (!c.up) return { c, add: undefined };
    const p = await rt.auth.prepare(c.client);
    if (!p.ok) {
      const say = p.code === "needs_secret" ? T.needsSecret() : p.code === "rate_limited" ? T.rateLimited() : T.badSecret();
      rt.notice("auth:" + p.code, "warn", say);
      return { c, add: undefined };
    }
    return { c, add: rt.auth.headers() };
  }

  // ---- memory of this folder: plugged once per run, checked again at most every 10 s, only for PXA chats ----
  let promptDownUntil = 0;
  let plugCheckAt = 0;
  async function memoryCheck() {
    const t = Date.now();
    if (t < promptDownUntil) return; // PXA was off a moment ago: do not wait for it on every prompt
    const dir = directoryOf(ctx);
    const key = realDir(dir);
    if (rt.autoDone.has(key) && t - plugCheckAt < PLUG_CHECK_MS) return;
    plugCheckAt = t;
    const job = rt.once("auto:" + key, async () => {
      const c = await rt.connect();
      if (!c.up) {
        promptDownUntil = Date.now() + PROMPT_DOWN_MS;
        return;
      }
      rt.autoDone.add(key);
      const r = await loadFolder(c.client, dir, c.env);
      if (r && r.ok && ((r.loaded && !r.silent && !r.already) || r.unplugged)) rt.notice("auto:" + key, "info", r.say);
      else if (r && r.ok === false && r.say) rt.notice("autofail:" + r.code, "warn", r.say);
    });
    await within(job, AUTOLOAD_WAIT_MS, null);
  }

  await guard(() =>
    ctx.session.hook(
      "model.request",
      async (event) => {
        await guard(async () => {
          if (!event) return;
          const { c, add } = await authFor();
          // nothing answers at the PXA address: say so in one line, OpenCode itself would only show a connection error
          if (!c.up && (event.kind === undefined || event.kind === "primary")) rt.notice("noanswer", "warn", T.noAnswer(c.url));
          if (event.headers && typeof event.headers === "object") applyHeaders(event.headers, add);
          // PXA moved (another port, or it was off when OpenCode started): send to where it answers now
          if (c.up && c.env && c.env.url && source.info) {
            const want = `${String(c.env.url).replace(/\/+$/, "")}/api/engine/v1`;
            if (want !== String(source.info.settings && source.info.settings.baseURL)) {
              event.baseURL = want;
              void touch(true);
            }
          }
          if (event.kind === undefined || event.kind === "primary") {
            const id = event.model && (event.model.id || event.model.modelID);
            await ensureLoaded(id ? String(id) : "", event.sessionID ? String(event.sessionID) : "");
            await memoryCheck();
          }
        });
      },
      { providerID: PROVIDER_ID },
    ),
  );

  // a second way in for the credential, in case model.request does not carry headers on the wire
  await guard(() =>
    ctx.session.hook("http.request", async (event) => {
      await guard(async () => {
        const req = event && event.request;
        if (!req || !req.url || !source.info) return;
        const base = String(source.info.settings && source.info.settings.baseURL || "");
        if (!base || !String(req.url).startsWith(base)) return;
        const { add } = await authFor();
        applyHeadersObject(req.headers, add);
      });
    }),
  );

  // ---- before a prompt in a PXA chat: look at PXA again, and plug the memory of this folder ----
  // Chats on any other provider are left alone: nothing is read, nothing is sent.
  await guard(() =>
    ctx.session.hook("prompt", async (event) => {
      await guard(async () => {
        const sid = event && event.sessionID;
        if (!sid || !ctx.session || typeof ctx.session.get !== "function") return;
        const info = await within(ctx.session.get({ sessionID: sid }), SESSION_LOOK_MS, null);
        const pid = info && info.model && info.model.providerID;
        if (String(pid || "") !== PROVIDER_ID) return;
        await touch();
        await memoryCheck();
      });
    }),
  );

  return { rt, ops, refresh, registration, source };
}

export default Plugin.define({
  id: "pxa",
  async setup(ctx) {
    try {
      await setupPlugin(ctx);
    } catch {
      /* PXA being unavailable must never stop OpenCode */
    }
  },
});
