// PXA for OpenCode: the terminal part. It adds /pxa (a menu) and palette entries, and shows PXA notices as toasts.
// It does nothing at start-up that touches the network: PXA being off costs nothing until you ask.
// It never reads the project and never talks to PXA itself; half A (server.js) does that, over the RPC `pxa.v1`.
// Plain object export on purpose: no import of @opencode/plugin/tui, so this file loads without a build step.
import { makeCall, createMenu } from "./tui/menu.js";

export const RPC_ID = "pxa.v1";

/** Find the contract in rpc.js whatever the export is called. @returns {Promise<any|null>} */
export async function loadContract() {
  try {
    const mod = await import("./rpc.js");
    for (const v of [mod.default, ...Object.values(mod)]) {
      if (v && typeof v === "object" && /** @type {any} */ (v).id === RPC_ID) return v;
    }
  } catch {
    /* rpc.js missing or broken: the menu then says so when used */
  }
  return null;
}

/**
 * @param {any} context the TUI context of OpenCode
 * @param {{contract?: any}} [opts] tests hand in a contract
 */
export async function setup(context, opts = {}) {
  const contract = opts.contract ?? (await loadContract());
  /** @type {any} */
  let rpc = null;
  try {
    if (contract && context.client && typeof context.client.rpc === "function") rpc = context.client.rpc(contract);
  } catch {
    rpc = null;
  }
  const directory = () => {
    const d = context.location && context.location.directory;
    return typeof d === "string" && d ? d : process.cwd();
  };
  const menu = createMenu({ ui: context.ui, call: makeCall(rpc), directory });

  try {
    context.keymap.layer(() => ({
      mode: "global",
      commands: [
        { id: "pxa.menu", title: "PXA", group: "PXA", palette: true, slash: { name: "pxa", arguments: true }, run: (input) => menu.open(input) },
        { id: "pxa.status", title: "PXA: status", group: "PXA", palette: true, run: () => menu.status() },
        { id: "pxa.models", title: "PXA: pick a model", group: "PXA", palette: true, run: () => menu.models() },
        { id: "pxa.remember", title: "PXA: remember this folder", group: "PXA", palette: true, run: () => menu.remember() },
        { id: "pxa.forget", title: "PXA: forget this folder", group: "PXA", palette: true, run: () => menu.forget() },
      ],
    }));
  } catch {
    /* an OpenCode without this keymap: stay quiet */
  }

  // Notices from the server part show as toasts. The event may be called "notice" or "pxa.notice" in the contract.
  try {
    const events = rpc && rpc.events;
    if (events && typeof events.on === "function") {
      const names = contract && contract.events ? Object.keys(contract.events) : [];
      const name = names.find((n) => n === "notice") || names.find((n) => /notice$/.test(n)) || "notice";
      events.on(name, (/** @type {any} */ ev) => menu.notice(ev));
    }
  } catch {
    /* no events, no toasts: the commands still work */
  }
}

export default { id: "pxa.cli", setup };
