// One small HTTP client for PXA Control. It never throws, every call has a timeout,
// and it never adds an Origin header (Control's same-origin check relies on that).
// The only address it ever talks to is the one it was built with.

export const TIMEOUT = { health: 2000, status: 5000, start: 30000, upload: 120000, other: 10000 };
const MAX_BODY = 8 * 1024 * 1024;

/**
 * @typedef {{ ok: boolean, status: number, data: any, text: string, code: string|null, cookies: string[] }} Reply
 */

/** Plain code for an HTTP status that is not a success. */
export function codeFor(status, data) {
  if (data && typeof data === "object" && typeof data.code === "string" && /^[a-z0-9_.-]{1,40}$/i.test(data.code)) {
    if (status === 401 || status === 429) return status === 429 ? "rate_limited" : "unauthorized";
    return data.code;
  }
  if (status === 401) return "unauthorized";
  if (status === 429) return "rate_limited";
  if (status === 503) return "no_engine";
  if (status === 502) return "engine_unreachable";
  if (status === 409) return "conflict";
  if (status === 404) return "not_found";
  if (status === 403) return "forbidden";
  return `http_${status}`;
}

export class PxaClient {
  /**
   * @param {{ url: string, auth?: any, fetchImpl?: typeof fetch }} o
   */
  constructor(o) {
    this.url = String(o.url).replace(/\/+$/, "");
    this.auth = o.auth || null;
    this.fetchImpl = o.fetchImpl || globalThis.fetch;
  }

  /** One request, no auth logic. Never throws. */
  async raw(method, path, { body, headers, timeout = TIMEOUT.other } = {}) {
    const ac = new AbortController();
    const timer = setTimeout(() => ac.abort(), timeout);
    try {
      const h = { accept: "application/json", ...(headers || {}) };
      let payload;
      if (body !== undefined) {
        payload = JSON.stringify(body);
        h["content-type"] = "application/json";
      }
      const res = await this.fetchImpl(this.url + path, { method, headers: h, body: payload, signal: ac.signal, redirect: "manual" });
      let text = "";
      try {
        text = await res.text();
      } catch {
        text = "";
      }
      if (text.length > MAX_BODY) text = text.slice(0, MAX_BODY);
      let data = null;
      if (text) {
        try {
          data = JSON.parse(text);
        } catch {
          data = null;
        }
      }
      let cookies = [];
      try {
        cookies = typeof res.headers.getSetCookie === "function" ? res.headers.getSetCookie() : [];
      } catch {
        cookies = [];
      }
      const ok = res.status >= 200 && res.status < 300;
      return { ok, status: res.status, data, text, code: ok ? null : codeFor(res.status, data), cookies };
    } catch (e) {
      const aborted = e && (e.name === "AbortError" || ac.signal.aborted);
      return { ok: false, status: 0, data: null, text: "", code: aborted ? "timeout" : "unreachable", cookies: [] };
    } finally {
      clearTimeout(timer);
    }
  }

  /** Auth-aware request. At most one more try after a 401, and only when auth has a new kind to try. */
  async request(method, path, { body, timeout } = {}) {
    const a = this.auth;
    if (a) {
      const pre = await a.prepare(this);
      if (!pre.ok) return { ok: false, status: 0, data: null, text: "", code: pre.code, cookies: [] };
    }
    let stamp = a ? a.stamp() : undefined;
    let r = await this.raw(method, path, { body, timeout, headers: a ? a.headers() : undefined });
    if (r.status === 401 && a) {
      // Each 401 may move to the next stored credential (at most three, each once); the loop ends when none is left.
      for (let n = 0; n < 8 && r.status === 401; n++) {
        const again = await a.on401(this, stamp);
        if (!again.retry) {
          if (again.code) return { ok: false, status: 401, data: null, text: "", code: again.code, cookies: [] };
          break;
        }
        stamp = a.stamp();
        r = await this.raw(method, path, { body, timeout, headers: a.headers() });
      }
      if (r.status === 401) a.reject();
      else await a.confirm();
    } else if (a && r.status > 0) {
      await a.confirm();
    }
    return r;
  }

  get(path, opts = {}) {
    return this.request("GET", path, opts);
  }

  post(path, body = {}, opts = {}) {
    return this.request("POST", path, { ...opts, body });
  }

  /** Health only says if something answers. Any HTTP answer below 500 counts as "up". */
  async health() {
    const r = await this.raw("GET", "/api/health", { timeout: TIMEOUT.health });
    return { up: r.status > 0 && r.status < 500, status: r.status, code: r.code, data: r.data };
  }
}
