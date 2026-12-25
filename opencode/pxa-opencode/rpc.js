// The contract between the server part (server.js) and the terminal part (tui.js): ten methods and one event.
// Every method answers { ok: true, ... } or { ok: false, code, say }; `say` is a plain sentence for the member.
// This file loads in plain node too: when OpenCode's helper cannot be imported, Rpc.define is the identity.

/** @type {{ define: (d: any) => any }} */
let Rpc = { define: (d) => d };
try {
  const m = await import("@opencode/plugin/rpc");
  if (m && m.Rpc && typeof m.Rpc.define === "function") Rpc = m.Rpc;
} catch {
  /* running outside OpenCode (tests, tooling) */
}

const EMPTY = { type: "object", additionalProperties: false };
const DIR = { type: "object", properties: { directory: { type: "string" } }, required: ["directory"], additionalProperties: false };
const str = { type: "string" };
const num = { type: "number" };
const bool = { type: "boolean" };
const nul = (s) => ({ ...s, type: Array.isArray(s.type) ? [...s.type, "null"] : [s.type, "null"] });

/** An answer: ok plus the listed fields, all optional, extra fields allowed. */
function out(props = {}) {
  return {
    type: "object",
    properties: { ok: bool, code: str, say: str, ...props },
    required: ["ok"],
  };
}

const model = nul({
  type: "object",
  properties: { name: str, ctx: num, vision: bool, tools: bool, thinking: bool },
});

export const Pxa = Rpc.define({
  id: "pxa.v1",
  methods: {
    status: {
      input: EMPTY,
      output: out({
        up: bool, where: str, url: str, version: nul({ type: "string" }), model, phase: str,
        cards: { type: "array", items: { type: "object", properties: { name: str, used_mib: num, total_mib: num } } },
        speed: nul({ type: "object", properties: { prefill_tps: num, decode_tps: num } }),
        context: nul({ type: "object", properties: { used: num, total: num } }),
        memory: nul({ type: "object", properties: { name: str, tokens: num, files: num } }),
        folder: { type: "object", properties: { name: str, remembered: bool } },
      }),
    },
    models: {
      input: EMPTY,
      output: out({
        running: nul({ type: "string" }),
        items: { type: "array", items: { type: "object", properties: { id: str, size_h: str, verdict: str, say: str } } },
      }),
    },
    use: {
      input: { type: "object", properties: { model: str, ctx: num }, required: ["model"], additionalProperties: false },
      output: out({ result: str }),
    },
    "load.progress": { input: EMPTY, output: out({ state: str, pct: nul({ type: "number" }) }) },
    "memory.info": {
      input: DIR,
      output: out({ remembered: bool, loaded: bool, name: str, files: num, words: num, tokens: num }),
    },
    "memory.read": { input: DIR, output: out({ started: bool }) },
    "memory.progress": { input: DIR, output: out({ state: str, read: num, total: num, words: num }) },
    "memory.load": { input: DIR, output: out({ loaded: bool }) },
    "memory.forget": { input: DIR, output: out({ forgot: bool }) },
    "connect.check": { input: EMPTY, output: out({ reachable: bool, needs: str }) },
  },
  events: {
    notice: {
      schema: {
        type: "object",
        properties: { level: { type: "string", enum: ["info", "warn"] }, text: str },
        required: ["level", "text"],
        additionalProperties: false,
      },
    },
  },
});

export const METHODS = Object.keys(Pxa && Pxa.methods ? Pxa.methods : {});
export default Pxa;
