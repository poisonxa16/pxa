// The /pxa menu. Talks to half A only through the RPC `pxa.v1` (a `pxa` object with one function per method).
// Nothing here throws out of a command: a failed call becomes one short line in a toast.
import { statusMessage, modelOptions, loadLine, memoryLine, noticeVariant, short, HELP } from "./format.js";

const UNKNOWN = "Something went wrong talking to PXA. Nothing was changed.";

/**
 * @typedef {{ok:boolean, code?:string, say?:string, [k:string]:any}} Reply
 * @typedef {(method:string, input?:object, ms?:number)=>Promise<Reply>} Call
 */

/**
 * Wrap the RPC object so that every call resolves to a Reply (never throws, never hangs).
 * @param {any} rpc
 * @param {number} [defaultMs]
 * @returns {Call}
 */
export function makeCall(rpc, defaultMs = 150000) {
  return async (method, input = {}, ms = defaultMs) => {
    /** @type {any} */
    let timer;
    try {
      const fn = rpc && rpc[method];
      if (typeof fn !== "function") return { ok: false, code: "no_method", say: UNKNOWN };
      const timeout = new Promise((resolve) => {
        timer = setTimeout(() => resolve({ ok: false, code: "timeout", say: "PXA is slow to answer. Try again in a moment." }), ms);
      });
      const res = await Promise.race([Promise.resolve().then(() => fn.call(rpc, input)), timeout]);
      if (!res || typeof res !== "object") return { ok: false, code: "bad_reply", say: UNKNOWN };
      if (res.ok === false) return { ok: false, code: String(res.code || "error"), say: String(res.say || UNKNOWN) };
      return /** @type {Reply} */ (res);
    } catch {
      return { ok: false, code: "rpc", say: UNKNOWN };
    } finally {
      clearTimeout(timer);
    }
  };
}

/**
 * @param {{
 *   ui: any,
 *   call: Call,
 *   directory: () => string,
 *   sleep?: (ms:number)=>Promise<void>,
 *   pollMs?: number,
 * }} deps
 */
export function createMenu(deps) {
  const { ui, call } = deps;
  const sleep = deps.sleep || ((ms) => new Promise((r) => setTimeout(r, ms)));
  const pollMs = deps.pollMs ?? 1000;
  /** @type {{text:string,at:number}|null} */
  let lastToast = null;

  /** @param {string} message @param {"info"|"success"|"warning"|"error"} [variant] */
  function toast(message, variant = "info") {
    const text = short(message, 400);
    if (!text) return;
    const now = Date.now();
    if (lastToast && lastToast.text === text && now - lastToast.at < 5000) return; // the same line twice in a row: once
    lastToast = { text, at: now };
    try {
      ui.toast.show({ title: "PXA", message: text, variant, duration: 6000 });
    } catch {
      /* a toast that cannot show is not worth a crash */
    }
  }

  /** @template T @param {()=>Promise<T>} fn @returns {Promise<T|undefined>} */
  async function guard(fn) {
    try {
      return await fn();
    } catch {
      toast(UNKNOWN, "error");
      return undefined;
    }
  }

  async function status() {
    const st = await call("status", {}, 15000);
    if (!st.ok || !st.up) return toast(st.say || "PXA is not running on this computer. Start PXA Control, then try again.", "warning");
    await ui.dialog.alert({ title: "PXA", message: statusMessage(st) });
  }

  async function models() {
    const res = await call("models", {}, 20000);
    if (!res.ok) return toast(res.say, "warning");
    const options = modelOptions(res);
    if (!options.length) return toast("PXA lists no models yet. Add one in PXA Control.", "warning");
    const pick = await ui.dialog.select({ title: "Pick a PXA model", options, current: res.running || undefined });
    if (typeof pick !== "string" || !pick) return;
    const r = await call("use", { model: pick }, 60000);
    if (!r.ok) return toast(r.say, "warning");
    if (r.say) toast(r.say, r.result === "refused" ? "warning" : "info");
    if (r.result === "started") await watchLoad(pick);
  }

  /** @param {string} model */
  async function watchLoad(model) {
    let lastPct = -1;
    for (let i = 0; i < 600; i++) {
      await sleep(pollMs);
      const p = await call("load.progress", {}, 15000);
      if (!p.ok) return toast(p.say, "warning");
      if (p.state === "ready") return toast(short(model, 60) + " is ready.", "success");
      if (p.state === "failed") return toast(loadLine(p), "error");
      if (p.state === "idle") return;
      if (typeof p.pct === "number" && Math.floor(p.pct / 25) > lastPct) {
        lastPct = Math.floor(p.pct / 25);
        toast(loadLine(p));
      }
    }
    toast("The model is still starting. Open PXA Control to see how it goes.", "warning");
  }

  async function remember() {
    const dir = deps.directory();
    const ok = await ui.dialog.confirm({
      title: "Remember this folder?",
      message: "PXA will read the text files in this folder and keep them as memory, on your own PXA, nowhere else. Files named in .gitignore, keys and .env files are skipped.",
      label: { confirm: "Remember", cancel: "Not now" },
    });
    if (!ok) return;
    const r = await call("memory.read", { directory: dir }, 150000);
    if (!r.ok) return toast(r.say, "warning");
    toast(r.say || "Reading this folder.");
    let n = 0;
    for (let i = 0; i < 900; i++) {
      await sleep(pollMs);
      const p = await call("memory.progress", { directory: dir }, 15000);
      if (!p.ok) return toast(p.say, "warning");
      if (p.state === "done") return toast(memoryLine(p), "success");
      if (p.state === "error") return toast(memoryLine(p), "error");
      if (p.state === "none") return;
      if (++n % 10 === 0) toast(memoryLine(p));
    }
    toast("This is taking long. Open PXA Control to see how it goes.", "warning");
  }

  async function forget() {
    const dir = deps.directory();
    const info = await call("memory.info", { directory: dir }, 15000);
    if (!info.ok) return toast(info.say, "warning");
    if (!info.remembered) return toast("This folder has no saved memory yet.");
    const ok = await ui.dialog.confirm({
      title: "Forget this folder?",
      message: "PXA drops the memory of this folder. It stays in Control's trash if you change your mind.",
      label: { confirm: "Forget", cancel: "Keep it" },
    });
    if (!ok) return;
    const r = await call("memory.forget", { directory: dir }, 30000);
    toast(r.say || (r.ok ? "Done." : UNKNOWN), r.ok ? "success" : "warning");
  }

  async function help() {
    await ui.dialog.alert({ title: "PXA", message: HELP });
  }

  const actions = { status, models, model: models, remember, forget, help };

  /** The menu, or a direct word: /pxa status. @param {string} [input] */
  async function open(input) {
    await guard(async () => {
      const word = String(input || "").trim().split(/\s+/)[0].toLowerCase();
      if (word && Object.prototype.hasOwnProperty.call(actions, word)) return actions[/** @type {keyof typeof actions} */ (word)]();
      const pick = await ui.dialog.select({
        title: "PXA",
        options: [
          { title: "Status", value: "status", description: "How PXA is doing" },
          { title: "Models", value: "models", description: "Pick the model PXA runs" },
          { title: "Remember this folder", value: "remember", description: "Keep the project as memory" },
          { title: "Forget this folder", value: "forget", description: "Drop the memory of this folder" },
          { title: "Help", value: "help", description: "The commands" },
        ],
      });
      if (typeof pick === "string" && Object.prototype.hasOwnProperty.call(actions, pick)) return actions[/** @type {keyof typeof actions} */ (pick)]();
    });
  }

  /** @param {any} ev an event of the contract: {data:{level,text}} or the data itself */
  function notice(ev) {
    const d = ev && typeof ev === "object" && ev.data && typeof ev.data === "object" ? ev.data : ev;
    if (!d || typeof d.text !== "string") return;
    toast(d.text, noticeVariant(d.level));
  }

  return {
    open,
    notice,
    status: () => guard(status),
    models: () => guard(models),
    remember: () => guard(remember),
    forget: () => guard(forget),
    help: () => guard(help),
  };
}
