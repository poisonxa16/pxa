// Every sentence a member can read (SPEC section 6). Plain and friendly.
// No stack, no address with a token, no secret ever goes into these.

/** @param {string} url */
export function tidyUrl(url) {
  try {
    const u = new URL(url);
    return `${u.protocol}//${u.host}`;
  } catch {
    return "the PXA address";
  }
}

export const T = {
  off: () => "PXA is not running on this computer. Start PXA Control, then try again.",
  noAnswer: (url) =>
    url
      ? `PXA did not answer at ${tidyUrl(url)}. Start PXA Control there, then send your message again.`
      : "PXA did not answer. Start PXA Control, then send your message again.",
  otherDown: (url, lanHint = false) =>
    `PXA at ${tidyUrl(url)} does not answer. Check that PXA Control runs there with Allow other computers.` +
    (lanHint ? " Control answers its own computer alone unless it runs with Allow other computers." : ""),
  needsSecret: () =>
    "PXA asks for its password. In OpenCode choose Connect, PXA, and enter the PXA Control password.",
  badSecret: () => "PXA did not accept that password. Enter it again with Connect, PXA.",
  rateLimited: () => "PXA asks to wait a minute before the next try.",
  detached: () => "A model answers, but PXA Control did not start it, so Control cannot stop or switch it. Stop it where you started it, or start a model from Control.",
  noModel: () => "PXA is on but no model is running. Pick a PXA model, or start one in Control. A model started with the `pxa` command in a terminal is not seen yet.",
  noFit: (model, needGb, freeGb) => {
    const sizes =
      needGb != null && freeGb != null
        ? ` (needs about ${fmtGb(needGb)} GB, you have ${fmtGb(freeGb)} GB free)`
        : "";
    return `${model} does not fit your cards at this size${sizes}. Pick a smaller model.`;
  },
  tight: (model) => `${model} will be tight on your cards. It starts, but the window may be smaller.`,
  loading: (model) => `Starting ${model}. This takes about a minute.`,
  loadingPct: (model, pct) => `Starting ${model}: ${Math.round(pct)} percent.`,
  ready: (model) => `${model} is ready.`,
  already: (model) => `${model} is already running.`,
  startFailed: (model, text) => {
    const t = clean(text, 200);
    // Control's own words are shown only when they are a plain sentence: no process numbers, paths or stack lines.
    if (t && !/\bpid\b|\bpids\b|[\\/]\w|\bTraceback\b|\bat line\b|0x[0-9a-f]{4,}|\b\d{5,}\b/i.test(t)) return t;
    if (/busy|in use|already|another program|out of memory|oom/i.test(t)) return `${model} did not start, because a card is busy or full. Close the other program or pick a smaller model.`;
    return `${model} did not start. Open PXA Control to see why.`;
  },
  busy: () => "PXA is still answering. Wait for it or press Stop, then pick the model again.",
  statesOff: () => "Project memory is switched off in PXA Control. Switch on Save States there.",
  oldEngine: () => "This PXA engine cannot keep project memory yet. Update PXA.",
  engineNone: () => "Project memory needs a running model. Pick a PXA model before you use it.",
  emptyFolder: () => "No text or source files were found in this folder.",
  tooBig: (controlText, left) =>
    `${clean(controlText, 400) || "That folder is too big for the model's window."}` +
    (left && left.length ? ` Left out: ${left.join(", ")}.` : ""),
  modelBusy: () => "The model is still answering. Wait for it or press Stop.",
  otherOut: (name) => `Took out the memory of ${clean(name, 60)}, because this folder has none yet. Type /pxa-remember to make one.`,
  noMemory: () => "This folder has no saved memory yet. Type /pxa-remember.",
  jobError: (err) => `${clean(err, 300) || "PXA could not finish."} Nothing was changed.`,
  unknown: (code) => `Something went wrong talking to PXA (${safeCode(code)}). Nothing was changed.`,
  tooManyEntries: () => "This folder has more than 60000 files and folders, so the rest was not read.",
  remembered: (name, files, words) =>
    `Remembered '${name}': ${files} files, ${words} words. It loads by itself next time you open this folder.`,
  reading: (read, total) => (total ? `Reading the folder: ${read} of ${total}.` : "Reading the folder."),
  saving: () => "PXA is saving the memory.",
  loaded: (files, words) => `Loaded the memory of this folder (${files} files, ${words} words).`,
  loadedNoCount: () => "Loaded the memory of this folder.",
  forgot: () =>
    "Forgot the memory of this folder. It sits in Control's trash if you change your mind.",
  timeout: () => "PXA took too long to answer. Nothing was changed.",
  connectHelp: () =>
    "To connect: start PXA Control on this computer and OpenCode finds it by itself. For another computer, install with --url and choose Connect, PXA to enter its password.",
  connectOk: (url) => `PXA answers at ${tidyUrl(url)}.`,
  help: () =>
    [
      "PXA commands:",
      "/pxa-status shows PXA, the running model and this folder's memory.",
      "/pxa-models lists the models and whether they fit your cards.",
      "/pxa-model <name> starts a model.",
      "/pxa-remember reads this folder into long memory.",
      "/pxa-forget removes this folder's memory.",
      "/pxa-memory shows what is loaded.",
      "/pxa-connect helps when PXA does not answer.",
    ].join("\n"),
  unknownModel: (name) => `PXA has no model called '${clean(name, 80)}'. Type /pxa-models to see the list.`,
  needModelName: () => "Type /pxa-model and a model name. /pxa-models shows the list.",
};

function fmtGb(n) {
  const v = Number(n);
  return Number.isFinite(v) ? (v >= 10 ? String(Math.round(v)) : v.toFixed(1)) : "?";
}

/** One line of Control text, trimmed, control characters out. @param {unknown} s @param {number} max */
export function clean(s, max = 200) {
  if (s == null) return "";
  const t = String(s).replace(/[\u0000-\u001f\u007f]+/g, " ").replace(/\s+/g, " ").trim();
  return t.length > max ? t.slice(0, max - 1).trimEnd() + "…" : t;
}

/** Error codes in text: short and plain only, never a path or an address. */
export function safeCode(code) {
  const c = String(code ?? "unknown");
  return /^[A-Za-z0-9_.-]{1,40}$/.test(c) ? c : "unknown";
}
