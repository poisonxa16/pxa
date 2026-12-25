// Finds the PXA Control to talk to. First candidate that answers /api/health within 2 s wins.
// Order: plugin option or pxa.json url, newest live run record on this PC, then port 7777.
// The token of a run record is only ever used for the loopback address it belongs to.
import { readFileSync, readdirSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";

const CACHE_MS = 30000;
let cache = null; // { key, at, value }

export function clearDiscoverCache() {
  cache = null;
}

/** The folder where Control keeps its run records. @param {{env?:object, platform?:string, home?:string}} o */
export function configDir(o = {}) {
  const env = o.env || process.env;
  if (env.PXA_OC_CFG_DIR) return env.PXA_OC_CFG_DIR;
  if (env.PXA_CONTROL_CONFIG_DIR) return env.PXA_CONTROL_CONFIG_DIR;
  const home = o.home || homedir();
  if (env.XDG_CONFIG_HOME) return join(env.XDG_CONFIG_HOME, "pxa");
  return join(home, ".config", "pxa");
}

function pidAlive(pid) {
  if (!Number.isInteger(pid) || pid <= 0) return false;
  try {
    process.kill(pid, 0);
    return true;
  } catch (e) {
    return !!e && e.code === "EPERM";
  }
}

/** Live run records, newest first. A dead pid or a broken file is ignored. */
export function readRunRecords(cfg, isAlive = pidAlive) {
  const dir = join(cfg, "run");
  let names = [];
  try {
    names = readdirSync(dir).filter((n) => /^control-\d+\.json$/.test(n));
  } catch {
    return [];
  }
  const out = [];
  for (const n of names) {
    try {
      const p = join(dir, n);
      const rec = JSON.parse(readFileSync(p, "utf8"));
      const port = Number(rec.port);
      if (!Number.isInteger(port) || port < 1 || port > 65535) continue;
      if (!isAlive(Number(rec.pid))) continue;
      out.push({ port, token: typeof rec.token === "string" ? rec.token : null, lan: !!rec.lan, version: rec.version ?? null, mtime: statSync(p).mtimeMs });
    } catch {
      /* skip */
    }
  }
  return out.sort((a, b) => b.mtime - a.mtime);
}

/** pxa.json next to the plugin: {"url": "http://host:port"} */
export function readPxaJson(pluginDir) {
  if (!pluginDir) return null;
  try {
    const j = JSON.parse(readFileSync(join(pluginDir, "pxa.json"), "utf8"));
    return typeof j.url === "string" && j.url ? j.url : null;
  } catch {
    return null;
  }
}

export function normalizeUrl(u) {
  try {
    let s = String(u).trim();
    if (!/^[a-z]+:\/\//i.test(s)) s = "http://" + s;
    const x = new URL(s);
    if (x.protocol !== "http:" && x.protocol !== "https:") return null;
    return `${x.protocol}//${x.host}`;
  } catch {
    return null;
  }
}

export function isLoopback(url) {
  try {
    const h = new URL(url).hostname.replace(/^\[|\]$/g, "");
    if (h === "localhost" || h === "::1") return true;
    // only a literal 127.a.b.c (four numbers) is this computer; a name like 127.evil.example is not
    const m = /^127\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/.exec(h);
    return !!m && [m[1], m[2], m[3]].every((n) => Number(n) <= 255);
  } catch {
    return false;
  }
}

/**
 * Is this a PXA Control? Its /api/health holds control_version. A bare 401 or 403 (a Control that wants a token
 * on its health page) only counts for an address the member typed; any other program on a port does not pass.
 */
async function answers(url, fetchImpl, token, typed) {
  const ac = new AbortController();
  const t = setTimeout(() => ac.abort(), 2000);
  try {
    const headers = { accept: "application/json" };
    if (token) headers["X-PXA-Token"] = token;
    const r = await fetchImpl(url + "/api/health", { method: "GET", signal: ac.signal, redirect: "manual", headers });
    let body = "";
    try {
      body = Buffer.from(await r.arrayBuffer()).toString("utf8", 0, 65536);
    } catch {
      /* ignore */
    }
    if (r.status === 200) {
      try {
        const j = JSON.parse(body);
        return !!j && typeof j === "object" && "control_version" in j;
      } catch {
        return false;
      }
    }
    return !!typed && (r.status === 401 || r.status === 403);
  } catch {
    return false;
  } finally {
    clearTimeout(t);
  }
}

/**
 * @param {{ url?: string, pluginDir?: string, env?: object, fetchImpl?: typeof fetch, now?: () => number, fresh?: boolean, isAlive?: (pid:number)=>boolean, home?: string }} opts
 * @returns {Promise<{ up: boolean, url: string, token: string|null, where: "this-pc"|"other-pc", source: string, lan: boolean, version: string|null }>}
 */
export async function discover(opts = {}) {
  const env = opts.env || process.env;
  const fetchImpl = opts.fetchImpl || globalThis.fetch;
  const now = (opts.now || Date.now)();
  const cfg = configDir({ env, home: opts.home });
  const key = JSON.stringify([opts.url || "", opts.pluginDir || "", env.PXA_OC_URL || "", cfg]);
  if (!opts.fresh && cache && cache.key === key && now - cache.at < CACHE_MS && cache.value.up) return cache.value;

  const records = readRunRecords(cfg, opts.isAlive);
  /** @type {{url:string, token:string|null, source:string, lan:boolean, version:string|null}[]} */
  const cands = [];
  const explicit = normalizeUrl(opts.url || "") || normalizeUrl(env.PXA_OC_URL || "") || normalizeUrl(readPxaJson(opts.pluginDir) || "");
  const testToken = env.PXA_OC_TOKEN || null;
  if (explicit) {
    const port = Number(new URL(explicit).port || (explicit.startsWith("https") ? 443 : 80));
    const rec = isLoopback(explicit) ? records.find((r) => r.port === port) : null;
    cands.push({ url: explicit, token: testToken || (rec ? rec.token : null), source: opts.url ? "option" : env.PXA_OC_URL ? "env" : "file", lan: rec ? rec.lan : false, version: rec ? rec.version : null });
  } else {
    for (const r of records) cands.push({ url: `http://127.0.0.1:${r.port}`, token: testToken || r.token, source: "run-record", lan: r.lan, version: r.version });
    if (!records.some((r) => r.port === 7777)) cands.push({ url: "http://127.0.0.1:7777", token: testToken, source: "default", lan: false, version: null });
  }

  for (const c of cands) {
    if (await answers(c.url, fetchImpl, c.token, c.source === "option" || c.source === "env" || c.source === "file")) {
      const value = { up: true, url: c.url, token: c.token, where: isLoopback(c.url) ? "this-pc" : "other-pc", source: c.source, lan: c.lan, version: c.version };
      cache = { key, at: now, value };
      return value;
    }
  }
  const c0 = cands[0] || { url: "http://127.0.0.1:7777", token: null, source: "default", lan: false, version: null };
  // Not cached when down, so Control started a second later is found on the next try.
  return { up: false, url: c0.url, token: c0.token, where: isLoopback(c0.url) ? "this-pc" : "other-pc", source: c0.source, lan: c0.lan, version: c0.version };
}
