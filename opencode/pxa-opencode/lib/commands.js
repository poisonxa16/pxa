// The things a member can ask for, as plain functions (used by the RPC and by the slash commands), plus the
// slash commands themselves. Every function resolves with a plain object, never throws.
import { T, clean } from "./text.js";
import { makeReplier } from "./reply.js";
import { listModels, findModel } from "./models.js";
import { startModel, loadProgress, waitReady } from "./start.js";
import { rememberFolder, loadFolder, forgetFolder, folderInfo, folderLabel, realDir } from "./memory.js";

/** Numbers with thousands marks. */
function num(n) {
  const v = Number(n);
  return Number.isFinite(v) ? Math.round(v).toLocaleString("en-US") : "?";
}

/** MiB as GB with one decimal. */
function gb(mib) {
  const v = Number(mib);
  return Number.isFinite(v) ? (v / 1024).toFixed(1) : "?";
}

/**
 * The text of /pxa-status. @param {any} st the answer of the `status` method
 */
export function statusText(st) {
  if (!st || typeof st !== "object") return T.unknown("status");
  if (st.ok === false) return clean(st.say, 400) || T.unknown(st.code);
  if (!st.up) return clean(st.say, 400) || T.off();
  const out = [];
  out.push(st.where === "other-pc" ? "PXA is on (another computer)." : "PXA is on (this computer).");
  if (st.model) {
    const caps = [];
    if (st.model.vision) caps.push("images");
    if (st.model.tools) caps.push("tools");
    if (st.model.thinking) caps.push("thinking");
    const state = st.phase === "loading" ? "starting" : st.phase === "stopping" ? "stopping" : "running";
    out.push(`Model: ${st.model.name} (${state})${st.model.ctx ? `, window ${num(st.model.ctx)} tokens` : ""}${caps.length ? `, ${caps.join(", ")}` : ""}.`);
  } else {
    out.push(T.noModel());
  }
  if (st.say) out.push(clean(st.say, 300));
  if (st.speed) out.push(`Speed: about ${num(st.speed.prefill_tps)} tokens per second reading, ${num(st.speed.decode_tps)} writing.`);
  if (Array.isArray(st.cards) && st.cards.length) {
    out.push("Cards: " + st.cards.map((c) => `${c.name} ${gb(c.used_mib)} of ${gb(c.total_mib)} GB`).join("; ") + ".");
  }
  if (st.context && st.context.total) out.push(`Context in use: ${num(st.context.used)} of ${num(st.context.total)} tokens.`);
  if (st.memory) {
    out.push(`Memory in use: ${st.memory.name} (${num(st.memory.tokens)} tokens${st.memory.files ? `, ${num(st.memory.files)} files` : ""}).`);
  }
  if (st.folder) {
    out.push(st.folder.remembered ? `This folder (${st.folder.name}) has a saved memory.` : `This folder (${st.folder.name}) has no saved memory yet. Type /pxa-remember.`);
  }
  return out.join("\n");
}

/** The text of /pxa-models. @param {any} r the answer of `models` */
export function modelsText(r) {
  if (!r || r.ok === false) return clean(r && r.say, 400) || T.unknown("models");
  const items = Array.isArray(r.items) ? r.items : [];
  if (!items.length) return "PXA lists no models yet. Add a model in PXA Control.";
  const lines = ["Models:"];
  for (const it of items.slice(0, 40)) {
    const mark = r.running && it.id === r.running ? " (running)" : "";
    lines.push(`- ${it.id}${it.size_h ? `, ${it.size_h}` : ""}${mark}: ${it.say || verdictWord(it.verdict)}`);
  }
  if (items.length > 40) lines.push(`and ${items.length - 40} more.`);
  lines.push("Type /pxa-model <name> to start one.");
  return lines.join("\n");
}

function verdictWord(v) {
  return v === "fits" ? "fits your cards." : v === "tight" ? "will be tight." : v === "ram" ? "runs partly from the computer's memory (slower)." : v === "no" ? "does not fit your cards." : "fit not known.";
}

/** The arguments a member typed after the command. @param {any} prompt */
export function argText(prompt) {
  if (typeof prompt === "string") return prompt.trim();
  if (prompt && typeof prompt.text === "string") return prompt.text.trim();
  return "";
}

/**
 * The operations. `hooks.refresh()` is called after the model list may have changed (provider reload).
 * @param {import("./state.js").Runtime} rt
 * @param {{ refresh?: () => Promise<void>|void, touch?: () => Promise<void>|void, watch?: boolean }} [hooks]
 */
export function makeOps(rt, hooks = {}) {
  const refresh = async () => {
    try {
      if (hooks.refresh) await hooks.refresh();
    } catch {
      /* the list refreshes on the next start of OpenCode instead */
    }
  };
  const watch = hooks.watch !== false;
  /** A cheap look at whether the model list or address changed (throttled by the caller). */
  const touch = async () => {
    try {
      if (hooks.touch) await hooks.touch();
    } catch {
      /* a look that fails changes nothing */
    }
  };

  const ops = {
    async status(directory) {
      await touch();
      return rt.getStatus(directory);
    },

    async models() {
      await touch();
      const r = /** @type {any} */ (await rt.run((c) => listModels(c)));
      if (!r.ok) return { ok: false, code: r.code || "error", say: r.say || sayList(r) };
      return { ok: true, running: r.running || null, items: r.items.map((i) => ({ id: i.id, size_h: i.size_h, verdict: i.verdict, say: i.say })) };
    },

    async use({ model, ctx } = {}) {
      await touch();
      if (!model || !String(model).trim()) return { ok: false, code: "no_model", say: T.needModelName() };
      const r = /** @type {any} */ (await rt.run((c, env) => startModel(c, String(model), ctx, env)));
      if (r.ok === false) return { ok: false, code: r.code || "error", say: r.say };
      if (r.result === "started" && watch) watchLoad(r.model || String(model));
      return { ok: true, result: r.result, say: r.say };
    },

    async loadProgress() {
      const r = /** @type {any} */ (await rt.run((c, env) => loadProgress(c, env)));
      if (r.ok === false) return { ok: true, state: "idle", pct: null, say: r.say };
      return { ok: true, state: r.state, pct: r.pct == null ? null : r.pct, say: r.say };
    },

    async memoryInfo(directory) {
      const r = /** @type {any} */ (await rt.run((c, env) => folderInfo(c, directory, env)));
      if (r.ok === false) return { ok: false, code: r.code || "error", say: r.say };
      return { ok: true, remembered: !!r.remembered, loaded: !!r.loaded, name: r.name || folderLabel(directory), files: r.files | 0, words: r.words | 0, tokens: r.tokens | 0 };
    },

    /** Starts the reading and returns at once; `memoryProgress` tells how far it is. */
    async memoryRead(directory) {
      const key = "mem:" + realDir(directory);
      const cur = rt.progress.get(key);
      if (rt.running.has(key) && cur && (cur.state === "reading" || cur.state === "saving")) return { ok: true, started: true, say: T.reading(cur.read, cur.total) };
      // a quick check first, so "no model" or "switched off" is answered now and not as a job
      const c = await rt.connect();
      if (!c.up) return { ok: false, code: "off", say: c.say };
      rt.progress.set(key, { state: "reading", read: 0, total: 0, words: 0, say: T.reading(0, 0) });
      rt.once(key, async () => {
        const res = await rememberFolder(c.client, directory, (p) => rt.progress.set(key, p), c.env);
        rt.progress.set(key, res.ok ? { state: "done", read: 1, total: 1, words: res.words | 0, say: res.say } : { state: "error", read: 0, total: 0, words: 0, say: res.say });
        if (res.ok) await refresh();
        return res;
      });
      return { ok: true, started: true, say: T.reading(0, 0) };
    },

    async memoryProgress(directory) {
      const p = rt.progress.get("mem:" + realDir(directory));
      if (!p) return { ok: true, state: "none", read: 0, total: 0, words: 0, say: "" };
      return { ok: true, state: p.state, read: p.read | 0, total: p.total | 0, words: p.words | 0, say: p.say || "" };
    },

    /** Remember and wait for the end. For the slash command. */
    async rememberAndWait(directory, onLine) {
      const start = await ops.memoryRead(directory);
      if (!start.ok) return start.say;
      const key = "mem:" + realDir(directory);
      if (onLine) onLine(T.reading(0, 0));
      const p = rt.running.get(key);
      if (p) await p.catch(() => {});
      const fin = rt.progress.get(key);
      return fin && fin.say ? fin.say : T.unknown("memory");
    },

    async memoryLoad(directory) {
      const r = /** @type {any} */ (await rt.run((c, env) => loadFolder(c, directory, env)));
      if (r.ok === false) return { ok: false, code: r.code || "error", say: r.say };
      return { ok: true, loaded: !!r.loaded, say: r.say };
    },

    async memoryForget(directory) {
      const r = /** @type {any} */ (await rt.run((c, env) => forgetFolder(c, directory, env)));
      if (r.ok === false) return { ok: false, code: r.code || "error", say: r.say };
      rt.autoDone.delete(realDir(directory));
      rt.progress.delete("mem:" + realDir(directory));
      return { ok: true, forgot: !!r.forgot, say: r.say };
    },

    async connectCheck() {
      await touch();
      if (rt.auth && typeof rt.auth.retry === "function") rt.auth.retry();
      const c = await rt.connect();
      if (!c.up) return { ok: true, reachable: false, needs: "nothing", say: `${c.say} ${T.connectHelp()}` };
      const r = await c.client.get("/api/status", { timeout: 5000 });
      if (!r.ok && (r.code === "needs_secret" || r.code === "unauthorized")) return { ok: true, reachable: true, needs: "secret", say: r.code === "needs_secret" ? T.needsSecret() : T.badSecret() };
      if (!r.ok && r.code === "rate_limited") return { ok: true, reachable: true, needs: "nothing", say: T.rateLimited() };
      return { ok: true, reachable: true, needs: "nothing", say: T.connectOk(c.env.url) };
    },
  };

  /** After a start: say when it is ready (or failed) and refresh the model list. One watcher at a time. */
  function watchLoad(name) {
    rt.once("watch-load", async () => {
      await rt.sleepMs(2000);
      const c = await rt.connect();
      if (!c.up) return;
      const p = await waitReady(c.client, { env: c.env });
      if (p.state === "ready") {
        await refresh();
        rt.notice("ready:" + name, "info", T.ready(name));
      } else if (p.state === "failed") {
        rt.notice("failed:" + name, "warn", p.say);
      }
    }).catch(() => {});
  }
  return ops;
}

function sayList(r) {
  return r && r.code ? T.unknown(r.code) : T.unknown("models");
}

/** Name, description, and what to do for each slash command of this plugin. */
export const COMMAND_LIST = [
  { name: "pxa-status", description: "Show PXA, the running model and this folder's memory" },
  { name: "pxa-models", description: "List the PXA models and whether they fit your cards" },
  { name: "pxa-model", description: "Start a PXA model: /pxa-model <name>" },
  { name: "pxa-remember", description: "Read this folder into long memory" },
  { name: "pxa-forget", description: "Remove the memory of this folder" },
  { name: "pxa-memory", description: "Show what memory is loaded" },
  { name: "pxa-connect", description: "Help when PXA does not answer" },
  { name: "pxa-help", description: "List the PXA commands" },
];

/**
 * The text each command answers with.
 * @param {ReturnType<typeof makeOps>} ops
 * @returns {Record<string, (args: string, directory: string, say?: (t:string)=>Promise<void>|void) => Promise<string>>}
 */
export function commandTexts(ops) {
  return {
    "pxa-status": async (_a, dir) => statusText(await ops.status(dir)),
    "pxa-models": async () => modelsText(await ops.models()),
    "pxa-model": async (args) => {
      const r = await ops.use({ model: args });
      if (r.ok === false && r.code === "no_model") return r.say;
      return r.say;
    },
    "pxa-remember": async (_a, dir, say) => ops.rememberAndWait(dir, say),
    "pxa-forget": async (_a, dir) => (await ops.memoryForget(dir)).say,
    "pxa-memory": async (_a, dir) => {
      const r = await ops.memoryInfo(dir);
      if (!r.ok) return r.say;
      if (!r.remembered) return T.noMemory();
      const parts = [`${r.name}: ${r.loaded ? "loaded in the model" : "saved, not loaded"}`];
      if (r.files) parts.push(`${num(r.files)} files`);
      parts.push(`${num(r.words)} words`, `${num(r.tokens)} tokens`);
      return parts.join(", ") + ".";
    },
    "pxa-connect": async () => (await ops.connectCheck()).say,
    "pxa-help": async () => T.help(),
  };
}

/**
 * Register the slash commands. Every answer goes to the chat as a note (a form), never as a model turn.
 * @param {any} ctx @param {ReturnType<typeof makeOps>} ops @param {() => string} directoryOf
 */
export async function registerCommands(ctx, ops, directoryOf, opts = {}) {
  const texts = commandTexts(ops);
  const reply = makeReplier(ctx, opts);
  await ctx.command.transform((editor) => {
    for (const c of COMMAND_LIST) {
      editor.add({
        name: c.name,
        description: c.description,
        execute: async (input) => {
          let text;
          try {
            const args = argText(input && input.prompt);
            text = await texts[c.name](args, directoryOf(), (line) => reply(input.sessionID, line));
          } catch {
            text = T.unknown("command");
          }
          await reply(input && input.sessionID, text);
        },
      });
    }
  });
}
