// Builds the "PXA" provider for OpenCode: the running model with its real window, plus the other
// models Control can start. Plain objects only, so this file runs without OpenCode installed.
import { listModels, stem, runningFacts } from "./models.js";
import { clean } from "./text.js";

export const PROVIDER_ID = "pxa";
export const INTEGRATION_ID = "pxa";
const PKG = "@opencode/ai/providers/openai-compatible";

/** Same shape as Model.Info.default of @opencode/schema 2.6.7. */
export function defaultModel(providerID, id) {
  return {
    id,
    modelID: id,
    providerID,
    name: id,
    capabilities: { tools: true, input: ["text", "image"], output: ["text"] },
    variants: [],
    time: { released: 0 },
    cost: [],
    status: "active",
    enabled: true,
    limit: { context: 200000, output: 32000 },
  };
}

/** Same shape as Provider.Info.empty. */
export function emptyProvider(id) {
  return { id, name: id, activation: "auto", package: "" };
}

export function outputLimit(ctx) {
  return Math.max(256, Math.min(8192, Math.floor(ctx / 4)));
}

/** The running model, with what its server really reports. */
export function runningModel(facts, mk = defaultModel) {
  const ctx = facts.ctx || 32768;
  const m = mk(PROVIDER_ID, facts.id);
  m.name = stem(facts.id);
  m.limit = { context: ctx, output: outputLimit(ctx) };
  m.capabilities = { ...m.capabilities, tools: !!facts.tools, input: facts.vision ? ["text", "image"] : ["text"], output: ["text"] };
  m.variants = facts.thinking
    ? [
        { id: "thinking", body: { chat_template_kwargs: { enable_thinking: true } } },
        { id: "no-thinking", body: { chat_template_kwargs: { enable_thinking: false } } },
      ]
    : [];
  return m;
}

/** A model that is not running yet: a safe window (never above 32k) until it starts; the real one is read when it runs. */
export function listedModel(item, mk = defaultModel) {
  const ctx = Math.min(item.n_ctx_train || 32768, 32768);
  const m = mk(PROVIDER_ID, item.id);
  const tag = item.verdict === "no" ? " (does not fit)" : item.verdict === "tight" ? " (tight)" : "";
  m.name = stem(item.id) + tag;
  m.limit = { context: ctx, output: outputLimit(ctx) };
  m.capabilities = { ...m.capabilities, tools: true, input: item.vision ? ["text", "image"] : ["text"], output: ["text"] };
  m.variants = item.thinking
    ? [
        { id: "thinking", body: { chat_template_kwargs: { enable_thinking: true } } },
        { id: "no-thinking", body: { chat_template_kwargs: { enable_thinking: false } } },
      ]
    : [];
  return m;
}

/**
 * @param {any} client
 * @param {{ helpers?: { modelDefault?: Function, providerEmpty?: Function }, integrationID?: string|null }} [o]
 * @returns {Promise<{ info: any, models: any[], running: string|null, ok: boolean, code?: string }>}
 */
export async function buildProviderInfo(client, o = {}) {
  const mk = (o.helpers && o.helpers.modelDefault) || defaultModel;
  const pe = (o.helpers && o.helpers.providerEmpty) || emptyProvider;
  const info = {
    ...pe(PROVIDER_ID),
    name: "PXA",
    activation: "enabled",
    package: PKG,
    settings: { baseURL: `${client.url}/api/engine/v1`, apiKey: "pxa" },
  };
  if (o.integrationID) info.integrationID = o.integrationID;
  const r = await listModels(client);
  if (!r.ok) return { info, models: [], running: null, ok: false, code: r.code };
  const models = [];
  const seen = new Set();
  const facts = r.facts && r.facts.id ? r.facts : null;
  if (facts) {
    models.push(runningModel(facts, mk));
    seen.add(facts.id);
  }
  for (const it of r.items) {
    if (seen.has(it.id)) continue;
    seen.add(it.id);
    models.push(listedModel(it, mk));
  }
  return { info, models, running: facts ? facts.id : null, ok: true, items: r.items };
}

export { runningFacts, clean };
