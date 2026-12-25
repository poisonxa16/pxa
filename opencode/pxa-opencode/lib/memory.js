// Long memory per project: the folder is read into a Save State of the member's own PXA and plugged into the model.
// The text is built here (so .gitignore and keys are respected), goes only to the member's own PXA address, and is
// never kept: not in a log, not in a variable that outlives the call.
import { createHash } from "node:crypto";
import { realpathSync } from "node:fs";
import { basename } from "node:path";
import { TIMEOUT } from "./http.js";
import { T, clean } from "./text.js";
import { windowOf } from "./models.js";
import { buildCorpus, MAX_TEXT } from "./ignore.js";
import { sayCode } from "./start.js";

const PREFIX = "opencode · ";
const MAX_JOB_MS = 15 * 60 * 1000;
const sleepMs = (ms) => new Promise((r) => setTimeout(r, ms));

/** Control's own tidy: whitespace collapsed, cut at n. */
export function tidy(s, n = 80) {
  return String(s ?? "").split(/\s+/).filter(Boolean).join(" ").slice(0, n);
}

/** The real folder, so two paths to one folder are one memory. Falls back to the given path. */
export function realDir(dir) {
  try {
    return realpathSync(dir);
  } catch {
    return String(dir);
  }
}

/** First 6 hex of the sha256 of the real path (lowercased on Windows). */
export function folderKey(dir) {
  let p = realDir(dir);
  if (process.platform === "win32") p = p.toLowerCase();
  return createHash("sha256").update(p).digest("hex").slice(0, 6);
}

/** `opencode · <folder name> · <h6>`, at most 80 characters, so Control keeps it whole. */
export function cardName(dir) {
  const h = folderKey(dir);
  const tail = ` · ${h}`;
  let base = tidy(basename(realDir(dir).replace(/[\\/]+$/, "")) || "folder", 80 - PREFIX.length - tail.length);
  if (!base) base = "folder";
  return `${PREFIX}${base}${tail}`;
}

/** The folder name inside a card name, for sentences. */
export function folderLabel(dir) {
  return tidy(basename(realDir(dir).replace(/[\\/]+$/, "")) || "folder", 60);
}

/** The folder name out of one of our card names (no prefix, no hash). */
function folderOf(cardNameText) {
  return tidy(String(cardNameText).replace(PREFIX, "").replace(/ · [0-9a-f]{6}$/, ""), 60);
}

/** What is wrong with the states answer, as a member sentence, or null when all is well. */
function stateProblem(r, env) {
  if (!r.ok) return { code: r.code || "error", say: sayCode(r.code, env) };
  const d = r.data || {};
  if (d.on === false) return { code: "states_off", say: T.statesOff() };
  if (d.engine === "old") return { code: "old_engine", say: T.oldEngine() };
  if (d.engine === "none") return { code: "no_engine", say: T.engineNone() };
  return null;
}

/** @returns {Promise<{ok:true, data:any}|{ok:false, code:string, say:string}>} */
export async function readStates(client, env = {}) {
  const r = await client.get("/api/chat/states", { timeout: TIMEOUT.other });
  const bad = stateProblem(r, env);
  if (bad) return { ok: false, ...bad };
  return { ok: true, data: r.data || {} };
}

/** All cards of one folder (a name match, so a crash between steps leaves no stray state unseen). */
export function cardsOf(data, dir) {
  const want = tidy(cardName(dir));
  return (Array.isArray(data.states) ? data.states : []).filter((s) => s && !s.trash && tidy(s.name) === want);
}

function errText(r) {
  const d = r.data || {};
  return clean(d.error || d.text || "", 300);
}

/** One failed call to Control in a member sentence. */
function sayFail(r, env) {
  const d = r.data || {};
  if (r.status === 409 || d.code === "busy" || r.code === "conflict") {
    if (d.code === "old_engine") return T.oldEngine();
    return T.modelBusy();
  }
  if (["unreachable", "timeout", "unauthorized", "needs_secret", "rate_limited", "no_engine", "engine_unreachable"].includes(r.code)) {
    return sayCode(r.code, env);
  }
  const t = errText(r);
  return t ? T.jobError(t) : T.unknown(r.code);
}

/**
 * Wait for the job of Control (reading, saving) to end.
 * @returns {Promise<{state:"done"|"error"|"stopped"|"timeout", job:any, say?:string}>}
 */
async function waitJob(client, jobId, env, onProgress) {
  const sleep = env.sleep || sleepMs;
  const pollMs = env.pollMs ?? 1000;
  const maxMs = env.maxJobMs ?? MAX_JOB_MS;
  const t0 = Date.now();
  let seen = false;
  for (;;) {
    const r = await client.get("/api/chat/states", { timeout: TIMEOUT.other });
    if (r.ok) {
      const j = r.data && r.data.job;
      if (j && (jobId == null || j.id == null || j.id === jobId)) {
        seen = true;
        if (onProgress) {
          try {
            onProgress({ state: j.state === "saving" ? "saving" : "reading", read: j.read | 0, total: j.total | 0, words: j.words | 0, say: j.state === "saving" ? T.saving() : T.reading(j.read | 0, j.total | 0) });
          } catch {
            /* a progress callback must not break the job */
          }
        }
        if (j.state === "done") return { state: "done", job: j };
        if (j.state === "error") return { state: "error", job: j, say: T.jobError(j.error) };
        if (j.state === "stopped") return { state: "stopped", job: j, say: T.jobError("The reading was stopped.") };
      } else if (seen) {
        return { state: "done", job: null };
      }
    } else if (r.code === "unreachable" || r.code === "unauthorized" || r.code === "needs_secret" || r.code === "rate_limited") {
      return { state: "error", job: null, say: sayCode(r.code, env) };
    }
    if (Date.now() - t0 > maxMs) return { state: "timeout", job: null, say: T.timeout() };
    await sleep(pollMs);
  }
}

/** Plug one card into the model, waiting for a job when Control starts one. */
async function plugCard(client, id, env) {
  const r = await client.post("/api/chat/states/plug", { id, keep: true }, { timeout: TIMEOUT.other });
  if (!r.ok) return { ok: false, say: sayFail(r, env) };
  const d = r.data || {};
  if (d.job != null) {
    const w = await waitJob(client, typeof d.job === "object" ? d.job.id : d.job, env);
    if (w.state !== "done") return { ok: false, say: w.say };
  }
  return { ok: true };
}

/**
 * Read the folder into a Save State and plug it. The old card goes only after the new one is plugged.
 * @param {import("./http.js").PxaClient} client
 * @param {string} dir
 * @param {(p:{state:string,read:number,total:number,words:number,say:string})=>void} [onProgress]
 * @param {{where?:string,lan?:boolean,sleep?:Function,pollMs?:number,maxJobMs?:number,counts?:{get:Function,set:Function}}} [env]
 * @returns {Promise<{ok:boolean, say:string, code?:string, files?:number, words?:number}>}
 */
export async function rememberFolder(client, dir, onProgress, env = {}) {
  try {
    const e = { ...env, url: client.url };
    const st = await readStates(client, e);
    if (!st.ok) return { ok: false, say: st.say, code: st.code };
    if (st.data.job && ["reading", "saving"].includes(st.data.job.state)) return { ok: false, say: T.modelBusy(), code: "busy" };

    const pr = await client.get("/api/engine/props", { timeout: TIMEOUT.status });
    const win = pr.ok ? windowOf(pr.data) : null;
    const cap = Math.min(MAX_TEXT, win ? Math.max(4000, Math.floor(win * 3)) : MAX_TEXT);
    const corpus = await buildCorpus(dir, { maxChars: cap });
    if (!corpus.included.length) {
      return corpus.leftOut.length
        ? { ok: false, say: T.tooBig("", leftShown(corpus.leftOut)), code: "too_big" }
        : { ok: false, say: T.emptyFolder(), code: "empty" };
    }
    const name = cardName(dir);
    const old = cardsOf(st.data, dir).map((s) => s.id);
    const body = { file: `${folderLabel(dir).replace(/[\\/:*?"<>|]+/g, "_")}.txt`, data: Buffer.from(corpus.text, "utf8").toString("base64"), name };
    corpus.text = ""; // the folder text is not kept past the upload
    if (onProgress) onProgress({ state: "reading", read: 0, total: corpus.included.length, words: 0, say: T.reading(0, corpus.included.length) });

    const up = await client.post("/api/chat/states/upload", body, { timeout: TIMEOUT.upload });
    body.data = "";
    if (!up.ok) {
      const d = up.data || {};
      if (d.code === "too_big") return { ok: false, say: T.tooBig(d.error, leftShown(corpus.leftOut)), code: "too_big" };
      return { ok: false, say: sayFail(up, e), code: up.code || d.code || "upload" };
    }
    const jobRef = up.data && up.data.job;
    const w = await waitJob(client, jobRef && typeof jobRef === "object" ? jobRef.id : jobRef, env, onProgress);
    if (w.state !== "done") return { ok: false, say: w.say, code: w.state };

    // the new card: by the job, else by its name among the cards that were not there before
    let id = w.job && w.job.card ? w.job.card : null;
    if (!id) {
      const again = await readStates(client, e);
      if (again.ok) {
        const fresh = cardsOf(again.data, dir).find((s) => !old.includes(s.id));
        id = fresh ? fresh.id : null;
      }
    }
    if (!id) return { ok: false, say: T.jobError("The memory was saved but could not be found again."), code: "not_found" };

    const pl = await plugCard(client, id, { ...env, url: client.url });
    if (!pl.ok) {
      // the new card stays on the shelf; the old one is untouched
      return { ok: false, say: pl.say, code: "plug_failed" };
    }
    for (const oid of old) {
      if (oid === id) continue;
      await client.post("/api/chat/states/delete", { id: oid }, { timeout: TIMEOUT.other });
    }
    const files = corpus.included.length;
    const words = (w.job && w.job.words) | 0;
    if (env.counts && typeof env.counts.set === "function") {
      try {
        await env.counts.set(name, files);
      } catch {
        /* a count that is not saved only costs a number in a sentence */
      }
    }
    let say = T.remembered(folderLabel(dir), files, words);
    if (corpus.leftOut.length) say += ` Left out because of the window: ${leftShown(corpus.leftOut).join(", ")}.`;
    if (corpus.truncated) say += ` ${T.tooManyEntries()}`;
    return { ok: true, say, files, words };
  } catch (err) {
    return { ok: false, say: T.unknown(err && err.code ? err.code : "memory"), code: "internal" };
  }
}

/** At most 8 names, then "and N more". */
function leftShown(names) {
  const shown = names.slice(0, 8);
  if (names.length > 8) shown.push(`and ${names.length - 8} more`);
  return shown;
}

/**
 * What this folder has on the shelf and whether it is in the model now.
 * @returns {Promise<{ok:boolean, remembered:boolean, loaded:boolean, other?:string|null, name:string, files:number, words:number, tokens:number, say?:string, code?:string, id?:string}>}
 */
export async function folderInfo(client, dir, env = {}) {
  const base = { remembered: false, loaded: false, name: folderLabel(dir), files: 0, words: 0, tokens: 0 };
  try {
    const st = await readStates(client, { ...env, url: client.url });
    if (!st.ok) return { ok: false, ...base, say: st.say, code: st.code };
    const card = cardsOf(st.data, dir)[0];
    if (!card) {
      // a card of another folder of ours may still be plugged in: report it so it can be taken out
      const other = (Array.isArray(st.data.states) ? st.data.states : []).find((x) => x && !x.trash && x.plugged && String(x.name || "").startsWith(PREFIX));
      return { ok: true, ...base, other: other ? String(other.name) : null };
    }
    let files = 0;
    if (env.counts && typeof env.counts.get === "function") {
      try {
        files = Number(await env.counts.get(card.name)) || 0;
      } catch {
        files = 0;
      }
    }
    return { ok: true, remembered: true, loaded: !!card.plugged, name: base.name, files, words: card.words | 0, tokens: card.tokens | 0, id: card.id };
  } catch {
    return { ok: false, ...base, say: T.unknown("memory"), code: "internal" };
  }
}

/**
 * Plug the memory of this folder into the model. Absent memory is not an error: `silent` is true.
 * @returns {Promise<{ok:boolean, loaded:boolean, silent?:boolean, already?:boolean, unplugged?:boolean, say:string, code?:string}>}
 */
export async function loadFolder(client, dir, env = {}) {
  try {
    const info = await folderInfo(client, dir, env);
    if (!info.ok) return { ok: false, loaded: false, say: info.say, code: info.code };
    if (!info.remembered) {
      if (info.other) {
        // the memory of another folder must not answer questions about this one
        const u = await client.post("/api/chat/states/unplug", {}, { timeout: TIMEOUT.other });
        if (u.ok) return { ok: true, loaded: false, unplugged: true, say: T.otherOut(folderOf(info.other)) };
      }
      return { ok: true, loaded: false, silent: true, say: T.noMemory() };
    }
    const sayLoaded = () => (info.files ? T.loaded(info.files, info.words) : T.loadedNoCount());
    if (info.loaded) return { ok: true, loaded: true, already: true, say: sayLoaded() };
    const pl = await plugCard(client, info.id, { ...env, url: client.url });
    if (!pl.ok) return { ok: false, loaded: false, say: pl.say, code: "plug_failed" };
    return { ok: true, loaded: true, say: sayLoaded() };
  } catch {
    return { ok: false, loaded: false, say: T.unknown("memory"), code: "internal" };
  }
}

/**
 * Remove the memory of this folder (unplug when it is in, then delete: Control keeps it in the trash).
 * @returns {Promise<{ok:boolean, forgot:boolean, say:string, code?:string}>}
 */
export async function forgetFolder(client, dir, env = {}) {
  try {
    const e = { ...env, url: client.url };
    const st = await readStates(client, e);
    if (!st.ok) return { ok: false, forgot: false, say: st.say, code: st.code };
    const cards = cardsOf(st.data, dir);
    if (!cards.length) return { ok: true, forgot: false, say: T.noMemory() };
    for (const c of cards) {
      if (c.plugged) await client.post("/api/chat/states/unplug", {}, { timeout: TIMEOUT.other });
      const r = await client.post("/api/chat/states/delete", { id: c.id }, { timeout: TIMEOUT.other });
      if (!r.ok) return { ok: false, forgot: false, say: sayFail(r, e), code: r.code || "delete" };
    }
    if (env.counts && typeof env.counts.set === "function") {
      try {
        await env.counts.set(cards[0].name, 0);
      } catch {
        /* nothing to do */
      }
    }
    return { ok: true, forgot: true, say: T.forgot() };
  } catch {
    return { ok: false, forgot: false, say: T.unknown("memory"), code: "internal" };
  }
}
