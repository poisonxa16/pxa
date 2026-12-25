// How a slash command answers in the chat. A command must never start a model turn: the answer would go to
// whatever model the session uses (possibly a hosted one) and cost a turn for nothing. So the answer is shown
// as a form (a note with one "Got it" box): nothing is sent to any model. If a form cannot be made, the
// answer goes out as a notice for the terminal part to show. `ctx.session.synthetic` is never used (a real
// OpenCode 2.6.7 starts a model turn after it).
import { clean } from "./text.js";

const KEEP_MS = 10 * 60 * 1000;

/**
 * @param {any} ctx the OpenCode server context
 * @param {{ notify?: (level: "info"|"warn", text: string) => void, keepMs?: number }} [opts]
 * @returns {(sessionID: string, text: string) => Promise<boolean>} resolves true when a form was shown
 */
export function makeReplier(ctx, opts = {}) {
  const keepMs = opts.keepMs ?? KEEP_MS;
  /** @type {Map<string, string>} the open PXA note of each session */
  const open = new Map();
  /** @type {Map<string, any>} */
  const timers = new Map();

  async function settle(sessionID) {
    const id = open.get(sessionID);
    open.delete(sessionID);
    const t = timers.get(sessionID);
    if (t) clearTimeout(t);
    timers.delete(sessionID);
    if (!id) return;
    try {
      await ctx.session.form.cancel({ sessionID, formID: id });
    } catch {
      /* already answered or gone */
    }
  }

  return async function reply(sessionID, text) {
    // keep the line breaks (clean() would flatten them): clean each line, drop empty ones
    const body = String(text ?? "").split("\n").map((l) => clean(l, 600)).filter(Boolean).join("\n").slice(0, 4000) || "PXA has nothing to add.";
    const sid = typeof sessionID === "string" ? sessionID : "";
    try {
      if (!sid || !ctx.session || !ctx.session.form || typeof ctx.session.form.create !== "function") throw new Error("no form");
      await settle(sid); // one note at a time per chat
      const lines = body.split("\n");
      const title = clean(lines[0], 140) || "PXA";
      const rest = lines.slice(1).join("\n").trim();
      const made = await ctx.session.form.create({
        sessionID: sid,
        title,
        // a form has no text of its own besides the title: the lines after the first ride on the field
        fields: [{ key: "ok", type: "boolean", title: "Got it", ...(rest ? { description: rest } : {}) }],
      });
      const fid = made && (made.id || made.formID);
      if (fid) {
        open.set(sid, fid);
        const t = setTimeout(() => void settle(sid), keepMs);
        if (t && typeof t.unref === "function") t.unref();
        timers.set(sid, t);
      }
      return true;
    } catch {
      if (opts.notify) opts.notify("info", body);
      return false;
    }
  };
}
