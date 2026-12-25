// How the plugin proves itself to PXA Control.
// Candidates, in order: the access token from the run record (same PC), then the secret the member
// typed with Connect (tried as a token when it looks like one, else as a password).
// One try per kind. After a no, it stops until the secret changes. No loops, no 401 storms.
// A password only lives in OpenCode's own key store; the cookie it earns lives in memory only.
import { createHash } from "node:crypto";

export const KIND_KEY = "auth.kind";
// The label (never the secret) of the stored credential that worked last: it is tried first next time.
export const LABEL_KEY = "auth.label";
// OpenCode may hold several stored credentials for PXA. At most this many are tried, each once.
export const MAX_SECRETS = 3;
const TOKEN_RE = /^[A-Za-z0-9_-]{16,}$/;

function fingerprint(parts) {
  const h = createHash("sha256");
  for (const p of parts) h.update(String(p ?? "") + "\u0000");
  return h.digest("hex");
}

export class Auth {
  /**
   * @param {{ getSecret?: () => Promise<string|undefined|null>, getSecrets?: () => Promise<Array<{label?:string,value:string}>>, storage?: { get(k:string):Promise<any>, set(k:string,v:any):Promise<any> }, runToken?: string|null, now?: () => number }} o
   */
  constructor(o = {}) {
    this.getSecret = o.getSecret || (async () => null);
    this.getSecrets = o.getSecrets || null;
    this.storage = o.storage || null;
    this.runToken = o.runToken || null;
    this.now = o.now || Date.now;
    this.chain = Promise.resolve();
    this.loginP = null;
    this.reset("");
  }

  reset(fp) {
    this.gen = (this.gen || 0) + 1; // a new plan: a 401 that belongs to an older plan must not move this one on
    this.fp = fp;
    this.list = [];
    this.idx = 0;
    this.cookie = null;
    this.rejected = false;
    this.lastCode = null;
    this.blockedUntil = 0;
    this.relogins = 0;
    this.kindSaved = false;
    this.labelSaved = null;
  }

  /** A member asked again (Connect): forget an earlier no, so a changed Control password is tried once more. */
  retry() {
    this.fp = null;
    this.rejected = false;
    this.blockedUntil = 0;
  }

  setRunToken(t) {
    this.runToken = t || null;
  }

  /** The stored secrets, in the order they were given: [{label, value}]. */
  async secrets() {
    let list = [];
    try {
      if (this.getSecrets) list = (await this.getSecrets()) || [];
      else {
        const one = (await this.getSecret()) || null;
        if (one) list = [{ label: "", value: one }];
      }
    } catch {
      list = [];
    }
    const seen = new Set();
    const out = [];
    for (const x of list) {
      const value = x && x.value ? String(x.value) : "";
      if (!value || seen.has(value)) continue;
      seen.add(value);
      out.push({ label: x.label ? String(x.label) : "", value });
    }
    return out;
  }

  /** One plan at a time: a second caller waits until the list is complete (an empty list would send a request without a login). */
  async plan() {
    const prev = this.planChain || Promise.resolve();
    let done = () => {};
    this.planChain = new Promise((r) => (done = r));
    try {
      await prev;
      await this.plan1();
    } finally {
      done();
    }
  }

  async plan1() {
    let secrets = await this.secrets();
    const fp = fingerprint([this.runToken, ...secrets.map((x) => x.label + "\u0001" + x.value)]);
    if (fp !== this.fp) {
      this.reset(fp);
      let kind = null;
      let label = null;
      try {
        kind = this.storage ? await this.storage.get(KIND_KEY) : null;
        label = this.storage ? await this.storage.get(LABEL_KEY) : null;
      } catch {
        kind = null;
        label = null;
      }
      // the one that worked last goes first; the others keep the order OpenCode gave them
      if (label) {
        const at = secrets.findIndex((x) => x.label === label);
        if (at > 0) secrets = [secrets[at], ...secrets.slice(0, at), ...secrets.slice(at + 1)];
      }
      const list = [];
      if (this.runToken) list.push({ kind: "token", value: this.runToken, src: "run" });
      for (const { label: lab, value: secret } of secrets.slice(0, MAX_SECRETS)) {
        // The saved kind only puts the likely one first. A new secret may be the other kind,
        // so the other is still tried once (never excluded, or a changed secret could not work).
        const tok = { kind: "token", value: secret, src: "secret", label: lab };
        const pw = { kind: "password", value: secret, src: "secret", label: lab };
        const looksToken = TOKEN_RE.test(secret);
        if (kind === "token") list.push(...(looksToken ? [tok, pw] : [pw]));
        else if (kind === "password") list.push(...(looksToken ? [pw, tok] : [pw]));
        else list.push(...(looksToken ? [tok, pw] : [pw]));
      }
      this.list = list;
    }
  }

  current() {
    return this.list[this.idx] || null;
  }

  /** Which credential a request used, so a late 401 of an older one does not move on twice. */
  stamp() {
    return `${this.gen}|${this.idx}|${this.cookie || ""}`;
  }

  headers() {
    const c = this.current();
    if (!c) return undefined;
    if (c.kind === "token") return { "x-pxa-token": c.value };
    if (this.cookie) return { cookie: this.cookie };
    return undefined;
  }

  reject(code = "unauthorized") {
    this.rejected = true;
    this.lastCode = code;
  }

  /** Login for a password candidate. Returns {ok} or {ok:false, code}. */
  async login(client) {
    const c = this.current();
    const r = await client.raw("POST", "/api/auth/login", { body: { password: c.value, remember: true }, timeout: 10000 });
    if (r.ok) {
      const jar = (r.cookies || []).map((s) => String(s).split(";")[0].trim()).filter(Boolean);
      this.cookie = jar.length ? jar.join("; ") : null;
      await this.saveKind("password", c);
      await this.saveLabel(c);
      return { ok: true };
    }
    if (r.status === 429) {
      this.blockedUntil = this.now() + 60000;
      return { ok: false, code: "rate_limited" };
    }
    if (r.status === 409) {
      // Control has no password set: nothing to log in to.
      this.idx = this.list.length;
      return { ok: true };
    }
    if (r.status === 401) return { ok: false, code: "unauthorized", wrong: true };
    return { ok: false, code: r.code || "unreachable" };
  }

  async saveKind(kind, c) {
    if (this.kindSaved || !c || c.src !== "secret" || !this.storage) return;
    this.kindSaved = true;
    try {
      await this.storage.set(KIND_KEY, kind);
    } catch {
      /* the kind is only a hint */
    }
  }

  async saveLabel(c) {
    if (!c || c.src !== "secret" || !c.label || !this.storage) return;
    if (this.labelSaved === c.label) return;
    this.labelSaved = c.label;
    try {
      await this.storage.set(LABEL_KEY, c.label);
    } catch {
      /* the label is only a hint */
    }
  }

  /** Called after any answer that was not a 401. */
  async confirm() {
    this.relogins = 0;
    const c = this.current();
    if (c && c.kind === "token") {
      await this.saveKind("token", c);
      await this.saveLabel(c);
    }
  }

  async prepare(client) {
    await this.plan();
    if (this.rejected) return { ok: false, code: this.lastCode || "unauthorized" };
    if (this.now() < this.blockedUntil) return { ok: false, code: "rate_limited" };
    return this.ensure(client);
  }

  /** Make sure the current candidate can send. Moves on after a wrong password. */
  async ensure(client) {
    for (;;) {
      const c = this.current();
      if (!c || c.kind === "token" || this.cookie) return { ok: true };
      if (this.loginP) {
        // another request is signing in: wait for it instead of signing in again
        await this.loginP.catch(() => {});
        continue;
      }
      const p = (this.loginP = this.login(client).finally(() => {
        this.loginP = null;
      }));
      const r = await p;
      if (r.ok) return { ok: true };
      if (r.wrong) {
        this.idx += 1;
        if (!this.current()) {
          this.reject("unauthorized");
          return { ok: false, code: "unauthorized" };
        }
        continue;
      }
      return { ok: false, code: r.code };
    }
  }

  /** A 401 came back. Decide whether one more try is fair. */
  async on401(client, stamp) {
    const prev = this.chain;
    let done = () => {};
    this.chain = new Promise((r) => (done = r));
    try {
      await prev;
      if (this.rejected) return { retry: false, code: this.lastCode || "unauthorized" };
      const cur = this.current();
      const sentNothing = stamp !== undefined && cur && cur.kind === "password" && String(stamp).endsWith("|");
      if (stamp !== undefined && (stamp !== this.stamp() || sentNothing)) {
        // (a request that went out without any sign-in says nothing about the password)
        // an older answer: the plan moved on meanwhile; make sure its sign-in is done, then try again
        const r = await this.ensure(client);
        return r.ok ? { retry: true } : { retry: false, code: r.code };
      }
      return await this.moveOn(client);
    } finally {
      done();
    }
  }

  async moveOn(client) {
    const c = this.current();
    if (!c) {
      this.reject("needs_secret");
      return { retry: false, code: "needs_secret" };
    }
    if (c.kind === "password" && this.cookie && this.relogins < 1) {
      // The password was changed: the old cookie is dead. Log in once more.
      this.relogins += 1;
      this.cookie = null;
    } else {
      this.idx += 1;
      this.cookie = null;
      if (!this.current()) {
        this.reject("unauthorized");
        return { retry: false, code: "unauthorized" };
      }
    }
    const r = await this.ensure(client);
    if (!r.ok) return { retry: false, code: r.code };
    return { retry: true };
  }
}
