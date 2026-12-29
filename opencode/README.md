# PXA for OpenCode

Use the models on your own PXA from OpenCode, and let OpenCode remember your project on your own PXA.

Works with PXA 6.0.0 or newer. Checked with OpenCode 2.6.7 and the Qwen4 35B model.

## What it does

- Shows your PXA models in OpenCode. Pick one and PXA starts it for you, if it is not running yet.
- Remembers a project folder as memory on your own PXA, and loads it again when you open that folder, so a new chat already knows the project.
- Answers stay on your own computers. Your files go to your own PXA and nowhere else. Files named in `.gitignore`, key files and `.env` files are left out. A password written inside an ordinary file is not noticed. There is no tracking and nothing is sent to us.
- Adds commands you type in OpenCode, like `/pxa-status` and `/pxa-models`. They answer with a small note in the chat and cost nothing, since no model is asked.

## Install (one line)

You need OpenCode and PXA Control. PXA can run on the same computer, or on another one at home that you started with Allow other computers.

Linux:

```
curl -fsSL https://raw.githubusercontent.com/poisonxa16/pxa/main/opencode/install.sh | sh
```

Windows (PowerShell):

```
irm https://raw.githubusercontent.com/poisonxa16/pxa/main/opencode/install.ps1 | iex
```

What the line does: it downloads one small archive from this folder, checks it against the sha256 next to it, and stops if they do not match. Then it adds one folder, `plugins/pxa`, to your OpenCode settings and tells you where. It changes nothing else: not `opencode.json`, not your logins, not other plugins. Running it again is fine; the old copy is moved aside, never deleted.

PXA on another computer (for example 192.168.1.20):

```
curl -fsSL https://raw.githubusercontent.com/poisonxa16/pxa/main/opencode/install.sh | sh -s -- --url http://192.168.1.20:7777
```

Windows:

```
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/poisonxa16/pxa/main/opencode/install.ps1))) -Url http://192.168.1.20:7777
```

If you would rather read it first, the plugin files are in the `pxa-opencode` folder here, and `pxa-opencode.tar.gz` holds exactly those files.

## Try it in five minutes

1. Start PXA Control. Start OpenCode.
2. Type `/pxa-status`. It says if PXA is on and which model runs.
3. If Control has a password, choose Connect, PXA, in OpenCode and type that password. OpenCode keeps it.
4. Type `/pxa-models`, then `/pxa-model NAME` to pick one. A model that is not running starts, and the plugin waits for it (up to four minutes). List still empty? Type `/pxa-status`.
5. Open your project folder in OpenCode, type `/pxa-remember`, then ask a question about your code. Type `/pxa-memory` to see what is loaded.

## Commands

- `/pxa` opens a menu: status, models, remember, forget.
- `/pxa-status`, `/pxa-models`, `/pxa-model NAME`
- `/pxa-remember` keeps this folder as project memory. `/pxa-memory` shows what is loaded. `/pxa-forget` drops it.
- `/pxa-connect` checks the connection. `/pxa-help` lists the commands.

## What it can not do

- It does not install or download PXA, or models. PXA Control does that.
- It does not stop a model that you started by hand in Control, or switch it.
- Project memory needs Save States switched on in PXA Control.
- A very big folder may not fit the model's window. The plugin names the files it left out. Pick a smaller folder, or start the model with a larger window in Control.
- It is checked with OpenCode 2.6.7 on Linux. Other versions may behave differently.
- There is no PXA for Mac. On a Mac the Linux line should work with a PXA on another computer, but we have not tried it.
- The Windows installer is new. If it stops, tell us on Discord which line you saw.
- If PXA is off when OpenCode starts, OpenCode may show its own hosted model as the default. Pick a PXA model once PXA is on.
- OpenCode itself asks models.opencode.ai for its model list each time it starts. That is OpenCode, not PXA. To stop it, set `OPENCODE_DISABLE_MODELS_FETCH=1` before you start OpenCode.

## If something does not work

- "PXA is not running on this computer": start PXA Control, then try again.
- "PXA asks for its password": choose Connect, PXA, and enter the PXA Control password.
- "PXA at ... does not answer": check that PXA Control runs on that computer with Allow other computers, and that the address is right. Run the install line again with the right address.
- "No model is running" although you started one in a terminal: the plugin sees models started in PXA Control or with `/pxa-model`. A model started with the `pxa` command in a terminal is not seen yet. Start it from Control, or pick it with `/pxa-model`.
- Connect right after OpenCode starts can say "not found": wait two seconds and try again.
- Still stuck? Write to us on Discord and say which line you saw.

## Take it out again

Linux:

```
curl -fsSL https://raw.githubusercontent.com/poisonxa16/pxa/main/opencode/install.sh | sh -s -- --remove
```

Windows:

```
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/poisonxa16/pxa/main/opencode/install.ps1))) -Remove
```

This moves the `plugins/pxa` folder aside, to `pxa-plugin.old` in your OpenCode settings folder. Nothing else is touched, and you can delete the moved folder yourself. You can also just move `plugins/pxa` away by hand.

Licence: LICENSE.md in this folder.
