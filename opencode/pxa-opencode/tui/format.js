// Plain words for the /pxa dialogs. No network, no OpenCode import: only strings in, strings out.

/** @typedef {{ok:true,[k:string]:any}|{ok:false,code:string,say:string}} Reply */

const VERDICT = {
  fits: "fits your cards",
  tight: "a tight fit",
  ram: "runs partly from the computer's memory (slower)",
  no: "does not fit your cards",
  unknown: "not checked yet",
};

/** @param {string|undefined} v */
export function verdictWords(v) {
  return VERDICT[/** @type {string} */ (v)] || VERDICT.unknown;
}

/** @param {number|null|undefined} mib  @returns {string} */
export function gb(mib) {
  if (typeof mib !== "number" || !isFinite(mib) || mib < 0) return "?";
  return (mib / 1024).toFixed(1) + " GB";
}

/** @param {number|null|undefined} n  @returns {string} */
export function count(n) {
  if (typeof n !== "number" || !isFinite(n)) return "?";
  return Math.round(n).toLocaleString("en-US");
}

/** @param {number|null|undefined} n  @returns {string} */
export function perSecond(n) {
  if (typeof n !== "number" || !isFinite(n) || n <= 0) return "";
  return n >= 100 ? String(Math.round(n)) : n.toFixed(1);
}

/** @param {string} s @param {number} max */
export function short(s, max) {
  const t = String(s ?? "").replace(/\s+/g, " ").trim();
  return t.length > max ? t.slice(0, max - 1) + "…" : t;
}

/**
 * The lines of the status dialog. `st` is the answer of the `status` method.
 * @param {any} st
 * @returns {string}
 */
export function statusMessage(st) {
  if (!st || st.ok === false) return short(st && st.say, 300) || "PXA does not answer.";
  if (!st.up) return short(st.say, 300) || "PXA is not running on this computer. Start PXA Control, then try again.";
  /** @type {string[]} */
  const out = [];
  out.push("PXA is on" + (st.version ? " (version " + short(st.version, 20) + ")" : "") + (st.where === "other-pc" ? ", on another computer: " + short(st.url, 80) : " on this computer") + ".");
  if (st.model && st.model.name) {
    const m = st.model;
    const can = [];
    if (m.vision) can.push("pictures");
    if (m.tools) can.push("tools");
    if (m.thinking) can.push("thinking");
    out.push("Model: " + short(m.name, 80) + (st.phase === "loading" ? " (starting)" : ""));
    if (m.ctx) out.push("Window: " + count(m.ctx) + " tokens" + (can.length ? "; can use " + can.join(", ") : ""));
  } else {
    out.push("No model is running. Pick a PXA model, or start one in Control.");
  }
  if (st.say) out.push(short(st.say, 300));
  if (st.speed && (st.speed.prefill_tps || st.speed.decode_tps)) {
    const p = perSecond(st.speed.prefill_tps);
    const d = perSecond(st.speed.decode_tps);
    out.push("Speed: " + [p && "reading " + p + " tokens a second", d && "writing " + d + " tokens a second"].filter(Boolean).join(", "));
  }
  if (st.context && st.context.total) out.push("Used in this chat: " + count(st.context.used) + " of " + count(st.context.total) + " tokens");
  if (Array.isArray(st.cards) && st.cards.length) {
    out.push("Cards: " + st.cards.map((c) => short(c.name, 24) + " " + gb(c.used_mib) + " of " + gb(c.total_mib)).join("; "));
  }
  if (st.folder) {
    if (st.memory && st.memory.name) {
      out.push("Memory in use: " + short(st.memory.name, 60) + " (" + count(st.memory.tokens) + " tokens" + (st.memory.files ? ", " + count(st.memory.files) + " files" : "") + ")");
    } else if (st.folder.remembered) {
      out.push("This folder has a saved memory. It loads when you open a chat here.");
    } else {
      out.push("This folder has no saved memory yet. Pick Remember this folder in /pxa.");
    }
  }
  return out.join("\n");
}

/**
 * Dialog options for the model list.
 * @param {any} res the answer of the `models` method
 */
export function modelOptions(res) {
  const items = res && Array.isArray(res.items) ? res.items : [];
  return items.map((it) => {
    const running = res.running && res.running === it.id;
    return {
      title: short(it.id, 70),
      value: String(it.id),
      description: [it.size_h, running ? "running now" : verdictWords(it.verdict)].filter(Boolean).join(", "),
      footer: it.say && it.verdict !== "fits" ? short(it.say, 90) : undefined,
      category: running ? "Running now" : "Your models",
    };
  });
}

/** One line for a load that is going on. @param {any} p */
export function loadLine(p) {
  if (!p || p.ok === false) return short(p && p.say, 200) || "";
  if (p.state === "ready") return "The model is ready.";
  if (p.state === "failed") return short(p.say, 200) || "The model did not start. Open PXA Control to see why.";
  if (typeof p.pct === "number") return "Loading the model: " + Math.round(p.pct) + "%.";
  return short(p.say, 200) || "Loading the model.";
}

/** One line for a memory job that is going on. @param {any} p */
export function memoryLine(p) {
  if (!p || p.ok === false) return short(p && p.say, 200) || "";
  if (p.state === "done") return short(p.say, 200) || "Done.";
  if (p.state === "error") return short(p.say, 200) || "Something went wrong. Nothing was changed.";
  if (p.state === "saving") return "Saving the memory in PXA.";
  if (p.state === "reading" && p.total) return "Reading this folder: " + count(p.read) + " of " + count(p.total) + ".";
  return short(p.say, 200) || "Reading this folder.";
}

/** @param {string|undefined} level @returns {"info"|"warning"} */
export function noticeVariant(level) {
  return level === "warn" ? "warning" : "info";
}

export const HELP = [
  "PXA for OpenCode",
  "",
  "/pxa            a menu: status, models, remember, forget",
  "/pxa status     how PXA is doing",
  "/pxa models     pick the model PXA runs",
  "/pxa remember   keep this folder as project memory",
  "/pxa forget     drop the memory of this folder",
  "",
  "Also in the chat: /pxa-status /pxa-models /pxa-model /pxa-remember /pxa-forget /pxa-memory /pxa-connect /pxa-help",
].join("\n");
