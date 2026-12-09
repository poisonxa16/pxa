PXA Control plugin kit (the public plugin API)

PXA Control's own code is compiled into one program, pxa-control (in the tools folder of the installed PXA package, by
default ~/.local/share/pxa/current/tools/pxa-control), and ships no Python source. This kit is what a
plugin author gets:

  PLUGIN-AUTHOR-GUIDE.md          how a plugin is laid out, started and talked to
  pxa_plugin_api/PROTOCOL.txt     the pxa-plugin/1 wire between Control's plugin host and a plugin process
  pxa_plugin_api/child.py.txt     the wire module (standard library only). Copy it into your plugin's lib/ as child.py.
  examples/hello/                 the smallest plugin: plugin.json.txt and hello.py.txt (drop the .txt)

A plugin process gets PXA_PLUGIN_SOCKET, PXA_PLUGIN_KEY, PXA_PLUGIN_ID, PXA_PLUGIN_PERMISSIONS and PXA_CONTROL_TOOLS (this
folder), and PXA_CONTROL_BIN, the compiled program. Control's services run through it:

  "$PXA_CONTROL_BIN" --pxa-plugin-child speech <args>     the speech service (setup, fetch, serve, say, transcribe, info)

Anything else a plugin needs from Control goes over the wire (the "call" op), under the permissions the user granted.
