# Writing a PXA plugin: the author's guide

This guide covers what the plugin kit in this folder gives you: the wire a plugin speaks, the wire module to copy, and
the smallest working plugin. If this guide and the shipped plugin host ever disagree, the host wins.

The kit:

| file | what it is |
|---|---|
| `pxa_plugin_api/PROTOCOL.txt` | the `pxa-plugin/1` wire between PXA Control's plugin host and one plugin process |
| `pxa_plugin_api/child.py.txt` | the wire module, standard library only. Copy it into your plugin as `lib/child.py` |
| `examples/hello/plugin.json.txt`, `examples/hello/hello.py.txt` | the smallest plugin (drop the `.txt` from both) |

The files carry a `.txt` ending so that no program on your computer mistakes them for a plugin. Drop it when you copy
them.

## 1. What a plugin is

A plugin is a folder with a `plugin.json` manifest and your code. PXA Control starts your program as a separate
process and talks to it over one local connection. Your code needs nothing but the Python standard library.

```
hello/
  plugin.json
  hello.py
  lib/child.py      (a copy of child.py.txt)
```

Installed plugins live in the `plugins/` folder of PXA Control's settings folder (by default `~/.config/pxa/plugins/`,
or `$XDG_CONFIG_HOME/pxa/plugins/` when that variable is set).

## 2. The manifest

The example manifest is one JSON object:

```json
{"id": "hello", "name": "Hello", "version": "0.1.0", "entry": {"argv": ["hello.py"]}, "permissions": []}
```

- `id`, `name` and `version` name the plugin.
- `entry.argv` is the command Control runs, relative to the plugin folder.
- `permissions` lists what the plugin asks for. An empty list asks for nothing. The user grants or refuses;
  what is not granted is refused over the wire with status 403 and the code `permission_denied`.

Control checks the manifest when it loads the plugin; the host decides what it accepts.

## 3. What your process is given

Control starts your process with these environment variables:

| variable | meaning |
|---|---|
| `PXA_PLUGIN_SOCKET` | the address to connect to (a unix socket, or a named pipe on Windows) |
| `PXA_PLUGIN_KEY` | a one-time key, 32 bytes as hex; only the process Control started can use the connection |
| `PXA_PLUGIN_ID` | your plugin's id |
| `PXA_PLUGIN_PERMISSIONS` | the permissions the user granted |
| `PXA_CONTROL_TOOLS` | the folder that holds Control's program (the `tools` folder of the install) |
| `PXA_CONTROL_BIN` | the compiled `pxa-control` program |

`child.py` reads the first two for you. A plugin is never handed Control's own token or cookies.

## 4. The wire

Both sides send one JSON object per message. A request is `{"t": "req", "id": n, "op": ...}` and its answer is
`{"t": "res", "id": n, "status": <http-like number>, ...}`. Either side may ask. Bodies travel as base64 in `b64`.
`PROTOCOL.txt` is the full description.

Your plugin must:

1. connect, then send `hello` with the protocol name `pxa-plugin/1` as its first request, within 10 seconds. The
   answer carries your granted `permissions`;
2. answer `health` with status 200;
3. answer `stop` with status 200 and then exit;
4. answer `http` (a request to `/api/plugins/<id>/...` that already passed Control's checks) with a status, a content
   type and a body;
5. answer `hook` with a status, a content type and a body, or leave it out and Control gets 404 `no_hook`. A hook is an
   outside call that came through Control's hook door; the plugin checks the signature itself.

A plugin asks Control for things with the `call` op, `{"op": "call", "name": ..., "args": {...}}`. It gets
`{"status": 200, "result": ...}` or a 403 `permission_denied`. More than 8 requests at once get 503 `busy`.

## 5. child.py in a few lines

```python
import child

def handle(method, path, query, ctype, body):      # path is /api/plugins/<id>/...
    return 200, "application/json", {"ok": True}   # body: a dict or list (sent as JSON), a str or bytes

p = child.Plugin(handle)
raise SystemExit(p.run())      # returns when Control says stop or goes away
```

- `child.Plugin(handler, on_stop=None, on_hook=None)`. `on_stop()` runs when Control asks the plugin to stop.
  `on_hook(trigger, ts, sig, ctype, body)` returns `(status, ctype, body)` the same way `handler` does.
- `p.call(name, args)` asks Control for something and returns its answer. It may be called from any thread while
  `p.run()` is running.
- `child.PROTOCOL` is the protocol name, `child.Channel` the frame layer under it.

Never print to standard output in a plugin; keep your own logging on standard error.

## 6. Control's services

`$PXA_CONTROL_BIN` is the compiled `pxa-control` program. Its services run through it:

```
"$PXA_CONTROL_BIN" --pxa-plugin-child speech <args>     the speech service (setup, fetch, serve, say, transcribe, info)
```

Anything else a plugin needs from Control goes over the wire, in the `call` op, under the permissions the user granted.

## 7. The smallest plugin

`plugin.json` (from `examples/hello/plugin.json.txt`):

```json
{"id": "hello", "name": "Hello", "version": "0.1.0", "entry": {"argv": ["hello.py"]}, "permissions": []}
```

`hello.py` (from `examples/hello/hello.py.txt`), with `child.py.txt` copied to `lib/child.py` beside it:

```python
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
import child  # noqa: E402

print("plugin", os.environ.get("PXA_PLUGIN_ID"), "speaks", child.PROTOCOL)
```

That example only shows the module loads and the protocol name. To make a plugin that answers Control, build a
`child.Plugin` as in section 5.
