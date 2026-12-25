// Walks a project folder and builds the text that becomes its long memory.
// It follows .gitignore (root and nested) and never reads keys, .env files, links, hidden files,
// binary files or big files. What it skips never leaves the disk.
import { open, readdir, lstat } from "node:fs/promises";
import { join } from "node:path";

export const MAX_FILE = 1024 * 1024;
export const MAX_TEXT = 24 * 1024 * 1024;
export const MAX_ENTRIES = 60000;

const SKIP_DIRS = new Set([".git", "node_modules", "dist", "build", "target", "venv", "__pycache__"]);
const SKIP_EXT = /\.(pem|key|p12|pfx|kdbx|jks|keystore|ppk|gpg|tfstate)$/i;
// Secret words are matched on whole name parts (split at . _ - and capital letters), so "tokenizer.py" stays readable.
const SECRET_PART = /secret|credential|passw|^env$|^dotenv$|^apikeys?$|tokens?$/;
const KEY_HEADER = /-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----/;
const AWS_KEY = /\b(?:AKIA|ASIA)[0-9A-Z]{16}\b/;
const TOKEN_KEYS = /\bgh[pousr]_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{30,}|\bsk-[A-Za-z0-9_-]{20,}|\bxox[bap]-[A-Za-z0-9-]{10,}/;

function secretName(name) {
  const parts = name.replace(/([a-z0-9])([A-Z])/g, "$1 $2").toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
  return parts.some((w) => SECRET_PART.test(w));
}

/** Name rules that apply to files and folders, whatever .gitignore says. */
export function skipName(name, isDir) {
  if (name.startsWith(".")) return true; // hidden, .env*, .git, .ssh ...
  if (isDir && SKIP_DIRS.has(name)) return true;
  if (secretName(name)) return true;
  if (!isDir && (SKIP_EXT.test(name) || /^id_/.test(name))) return true;
  return false;
}

const MAX_RULE = 200;
const MAX_NAME = 1024;

/** One path piece of a pattern, as tokens: literal, any one, class, star. */
function tokens(piece) {
  const out = [];
  for (let i = 0; i < piece.length; i++) {
    const c = piece[i];
    if (c === "*") {
      if (!out.length || out[out.length - 1].k !== "star") out.push({ k: "star" }); // a run of stars is one star
    } else if (c === "?") out.push({ k: "any" });
    else if (c === "[") {
      const j = piece.indexOf("]", i + 2);
      if (j < 0) out.push({ k: "lit", c });
      else {
        let body = piece.slice(i + 1, j);
        const neg = body[0] === "!" || body[0] === "^";
        if (neg) body = body.slice(1);
        const set = [];
        for (let x = 0; x < body.length; x++) {
          if (body[x + 1] === "-" && x + 2 < body.length) {
            set.push([body.charCodeAt(x), body.charCodeAt(x + 2)]);
            x += 2;
          } else set.push([body.charCodeAt(x), body.charCodeAt(x)]);
        }
        out.push({ k: "cls", neg, set });
        i = j;
      }
    } else if (c === "\\" && i + 1 < piece.length) {
      out.push({ k: "lit", c: piece[i + 1] });
      i += 1;
    } else out.push({ k: "lit", c });
  }
  return out;
}

function one(t, ch) {
  if (t.k === "lit") return t.c === ch;
  if (t.k === "any") return true;
  const code = ch.charCodeAt(0);
  const hit = t.set.some(([lo, hi]) => code >= lo && code <= hi);
  return t.neg ? !hit : hit;
}

/** Matches one name against the tokens of one piece. Steps grow with name length times pattern length, never faster. */
function pieceMatch(toks, name) {
  let p = 0;
  let s = 0;
  let star = -1;
  let mark = 0;
  while (s < name.length) {
    if (p < toks.length && toks[p].k === "star") {
      star = p++;
      mark = s;
    } else if (p < toks.length && one(toks[p], name[s])) {
      p++;
      s++;
    } else if (star >= 0) {
      p = star + 1;
      s = ++mark;
    } else return false;
  }
  while (p < toks.length && toks[p].k === "star") p++;
  return p === toks.length;
}

/**
 * Compiles one gitignore pattern into an object with test(path). A star never crosses a slash, "**" as a
 * whole piece covers any number of folders. The match is linear, so no .gitignore line can hang OpenCode.
 * Returns null for a pattern that is too long or has too many wildcards: such a rule is ignored.
 */
function compileGlob(glob) {
  if (glob.length > MAX_RULE) return null;
  if ((glob.match(/[*?[]/g) || []).length > 6) return null;
  const parts = glob.split("/").map((x) => (x === "**" ? { deep: true } : { toks: tokens(x) }));
  return {
    test(path) {
      if (path.length > MAX_NAME) return false;
      const segs = path.split("/");
      const memo = new Map();
      const go = (pi, si) => {
        const key = pi * 4096 + si;
        if (memo.has(key)) return memo.get(key);
        let r;
        if (pi === parts.length) r = si === segs.length;
        else if (parts[pi].deep) {
          const last = pi === parts.length - 1;
          r = last ? si < segs.length : false;
          for (let k = last ? si + 1 : si; !r && k <= segs.length && !last; k++) r = go(pi + 1, k);
        } else r = si < segs.length && pieceMatch(parts[pi].toks, segs[si]) && go(pi + 1, si + 1);
        memo.set(key, r);
        return r;
      };
      return go(0, 0);
    },
  };
}

/** @param {string} text @returns {{neg:boolean, dirOnly:boolean, anchored:boolean, re:RegExp}[]} */
export function parseGitignore(text) {
  const rules = [];
  for (let line of String(text).split(/\r?\n/)) {
    line = line.replace(/(?<!\\)\s+$/, "");
    if (!line || line.startsWith("#")) continue;
    let neg = false;
    if (line.startsWith("!")) {
      neg = true;
      line = line.slice(1);
    } else if (line.startsWith("\\!") || line.startsWith("\\#")) line = line.slice(1);
    let dirOnly = false;
    if (line.endsWith("/")) {
      dirOnly = true;
      line = line.replace(/\/+$/, "");
    }
    if (!line) continue;
    let anchored = line.includes("/");
    if (line.startsWith("/")) line = line.slice(1);
    const re = compileGlob(line);
    if (re) rules.push({ neg, dirOnly, anchored, re }); // a too long or too wild pattern is left out
  }
  return rules;
}

/** Last matching rule of the stack wins. `stack` = [{base, rules}], rel = path from the project root. */
export function ignored(stack, rel, isDir) {
  let result = false;
  for (const { base, rules } of stack) {
    if (base && !rel.startsWith(base + "/")) continue;
    const sub = base ? rel.slice(base.length + 1) : rel;
    const name = sub.slice(sub.lastIndexOf("/") + 1);
    for (const r of rules) {
      if (r.dirOnly && !isDir) continue;
      if (r.re.test(r.anchored ? sub : name)) result = !r.neg;
    }
  }
  return result;
}

async function readHead(path, n) {
  const fh = await open(path, "r");
  try {
    const buf = Buffer.alloc(n);
    const { bytesRead } = await fh.read(buf, 0, n, 0);
    return buf.subarray(0, bytesRead);
  } finally {
    await fh.close();
  }
}

/** Looks like a file we read: text, no key inside. Returns the text or null. */
export async function readTextFile(abs, size) {
  try {
    const head = await readHead(abs, 4096);
    if (head.includes(0)) return null; // binary
    const fh = await open(abs, "r");
    let buf;
    try {
      buf = Buffer.alloc(size);
      const { bytesRead } = await fh.read(buf, 0, size, 0);
      buf = buf.subarray(0, bytesRead);
    } finally {
      await fh.close();
    }
    if (buf.includes(0)) return null;
    const text = buf.toString("utf8");
    const bad = (text.match(/�/g) || []).length;
    if (bad > 8 && bad / Math.max(1, text.length) > 0.01) return null; // not text
    if (KEY_HEADER.test(text) || AWS_KEY.test(text) || TOKEN_KEYS.test(text)) return null;
    return text;
  } catch {
    return null;
  }
}

/**
 * Lists the files that may be read, sorted by path.
 * @param {string} root
 * @returns {Promise<{ files: { rel: string, abs: string, size: number }[], truncated: boolean }>}
 */
export async function walk(root) {
  const files = [];
  let seen = 0;
  let truncated = false;
  async function visit(dirAbs, rel, stack) {
    let entries;
    try {
      entries = await readdir(dirAbs, { withFileTypes: true });
    } catch {
      return;
    }
    let st = stack;
    if (entries.some((e) => e.name === ".gitignore" && e.isFile())) {
      try {
        const fh = await open(join(dirAbs, ".gitignore"), "r");
        try {
          const b = Buffer.alloc(256 * 1024);
          const { bytesRead } = await fh.read(b, 0, b.length, 0);
          st = [...stack, { base: rel, rules: parseGitignore(b.subarray(0, bytesRead).toString("utf8")) }];
        } finally {
          await fh.close();
        }
      } catch {
        /* unreadable .gitignore: no rules from it */
      }
    }
    entries.sort((a, b) => (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
    for (const e of entries) {
      if (++seen > MAX_ENTRIES) {
        truncated = true;
        return;
      }
      if (e.isSymbolicLink()) continue;
      const isDir = e.isDirectory();
      if (!isDir && !e.isFile()) continue;
      if (skipName(e.name, isDir)) continue;
      const childRel = rel ? `${rel}/${e.name}` : e.name;
      if (ignored(st, childRel, isDir)) continue;
      const abs = join(dirAbs, e.name);
      if (isDir) {
        await visit(abs, childRel, st);
        if (truncated) return;
      } else {
        let size = 0;
        try {
          size = (await lstat(abs)).size;
        } catch {
          continue;
        }
        if (size === 0 || size > MAX_FILE) continue;
        files.push({ rel: childRel, abs, size });
      }
    }
  }
  await visit(root, "", []);
  files.sort((a, b) => (a.rel < b.rel ? -1 : a.rel > b.rel ? 1 : 0));
  return { files, truncated };
}

/**
 * Builds the memory text. Whole files that do not fit are left out, last first.
 * @param {string} root @param {{ maxChars?: number }} [o]
 * @returns {Promise<{ text: string, included: string[], leftOut: string[], words: number, truncated: boolean }>}
 */
export async function buildCorpus(root, o = {}) {
  const cap = Math.max(1000, Math.min(MAX_TEXT, o.maxChars || MAX_TEXT));
  const { files, truncated } = await walk(root);
  const parts = [];
  const included = [];
  const leftOut = [];
  let total = 0;
  let full = false;
  for (const f of files) {
    // a file that could not be read at all (picture, key file) is never named as left out for the window
    const text = await readTextFile(f.abs, f.size);
    if (text == null) continue;
    if (full) {
      leftOut.push(f.rel);
      continue;
    }
    const piece = `=== ${f.rel} ===\n${text}\n`;
    if (total + piece.length > cap) {
      full = true;
      leftOut.push(f.rel);
      continue;
    }
    parts.push(piece);
    included.push(f.rel);
    total += piece.length;
  }
  return { text: parts.join(""), included, leftOut, words: 0, truncated };
}
