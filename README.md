# PXA

Local AI on the NVIDIA cards the industry moved past. PXA is an inference engine, a browser control room (PXA Control), a quant encoder (PXQN) and card tools, built and measured on Tesla P100 and Tesla V100 cards in our own machines.

**PXA 6.0.0.** Everyday speeds at default settings are on the [release page](https://github.com/poisonxa16/pxa/releases/latest) and in [measurements/6.0.0.md](measurements/6.0.0.md), with the method.

PXA 6.0.0 · for everybody · Linux x86_64, Windows and Docker · [Download](https://github.com/poisonxa16/pxa/releases) · [Install](docs/INSTALL.md) · [How we measure](docs/HOW-WE-MEASURE.md)

**Guides:** [Getting started](https://pxa.pxanetwork.com/getting-started/) · [Setup guide](https://pxa.pxanetwork.com/setup/) · [Troubleshooting](https://pxa.pxanetwork.com/troubleshooting/) · [How to use every feature](docs/FEATURES.md) ([on the site](https://pxa.pxanetwork.com/features/))

Find your card: [Tesla P100](#tesla-p100) · [Tesla V100](#tesla-v100) · [GTX 10-series and RTX 30-series](#gtx-10-series-and-rtx-30-series) · [Add-ons](#add-ons) · [How we differ](#how-we-differ)

## Why PXA

- **PXA Control on Linux, Docker and Windows.** One app for chat, models, benchmarks, Repair and plugins. No command line needed.
- **One-click models.** Home > Get a model downloads a model and starts it.
- **The best settings for your card, picked for you.** PXA Enhance picks tested settings for your card and model when the server starts.
- **Save States.** What the model has read, a chat, a book or a whole project, stays on your PC and opens again in one click, without being read a second time. Plug a saved state into any program you have connected.
- **Long memory (Horizon).** Chats and documents far beyond the model's usual limit. It is on by itself with Qwen4 35B on one 16 GB P100 or V100, in a start without the picture part. A short chat runs as before, a long one simply goes on. In other starts you switch it on in Control, where the model supports it (Qwen4 35B: on a 16 GB card).
- **Labs.** Things you can try, each with its own switch and an honest line about where it falls short: From your files, Watch it think, Talk hands free, Pictures, Smart stop.
- **Speed updates over the air.** On by default. New speed settings for your card arrive by themselves; the settings we tuned for your card also come with the download. Speed packs are offered in the Update window of Control.
- **Mem Boost** (supporter reward). Faster memory-heavy runs on P100 and V100, with the card watched for errors the whole time.
- **Chat in Control and on your phone.**
- **An OpenAI-compatible port** for the apps and tools you already use.
- **Runs on older cards.** Tesla P100, Tesla V100, the GTX 10-series, and newer cards up to the RTX 40 series.

Run the benchmark in PXA Control (Benchmarks > Run benchmark), open Share your rig's speed, and post the image or the copied text in our benchmarks channel on [Discord](https://discord.pxanetwork.com), from the Discord account you linked in Control (Store > Link Discord). You get the Benchmarker role and our supporter models, once per Discord account and once per computer.

### Tesla P100
16 GB Pascal, built and tested here. Runs current model families through an OpenAI-style API. Add-ons that apply: PXA Control, PXA Enhance, Repair, PXQN quants, memory boost (supporter reward).

### Tesla V100
16 GB and 32 GB cards. Same engine and Control.

### GTX 10-series and RTX 30-series
These cards run PXA and Control. On GeForce cards a level the card already has keeps working. Looking for a new level is switched off in 6.0 and comes back with an update.

## What is in the box

- **Engine.** Serves models through an OpenAI-style API on your own machine.
- **PXA Control.** One app for chat, launching models, benchmarks, Repair, memory boost and plugins. No command line needed. Engine updates arrive in Control: accept the offer and restart.
- **Server web UI.** Chat with a running engine from a browser.
- **PXQN encoder.** Make your own quants in Control (supporter reward); classic PXQ quants stay free.
- **Repair.** Finds and helps fix an unstable card. Free.
- **Slipstream drafting.** PXA guesses ahead and checks every word, which makes writing faster. On by default. Turn it off in Launch, Advanced settings, or with `--spec-type none`. [How to](docs/FEATURES.md#slipstream-drafting-mtp).
- **Horizon, long memory.** Keeps the useful parts of a very long chat when the context would not fit on the card. On by itself with Qwen4 35B on one 16 GB P100 or V100, in a start without the picture part; in other starts you switch it on in PXA Control, where the model supports it (Qwen4 35B: on a 16 GB card). [How to](docs/FEATURES.md#horizon-long-memory).
- **Automatic settings updates.** Newer speed settings arrive as a signed table over the network, with no new version needed. `PXA_TUNE_CALLHOME=0` stops the check. [How to](docs/FEATURES.md#automatic-settings-updates).

## Add-ons

**Memory boost** (supporter reward). Faster memory-heavy runs on P100, V100 and GV100. It watches for errors the whole time, goes back to safe settings on one, and returns the card to stock on exit. On GeForce cards a level the card already has keeps working. Looking for a new level is switched off in 6.0 and comes back with an update.

**PXA Enhance.** Picks tested settings for your card and model at server start.

**PXQN quants.** Smaller files at the same quality class, made with the encoder in Control.

**PXA for OpenCode** (free). A plugin for the coding tool OpenCode: your PXA models show up there, and it remembers your project folder on your own PXA (with Save States switched on). It sees models started in PXA Control or with `/pxa-model`, not one started with the `pxa` command in a terminal. [How to install](opencode/README.md).

**Plugins.** New capability arrives as plugins. The spec and manifest schema are in [plugin-api/](plugin-api/).

## How we differ

1. **Old datacenter cards are built and tested here.** P100 and V100 are the cards we build and test on, not an afterthought.
2. **Numbers with their method.** Card, model, quant, version and prompts are in [measurements/6.0.0.md](measurements/6.0.0.md), which compares PXA 5.1.0 with PXA 6.0.0 on the same machine. A row comes off if a newer build no longer reproduces it.
3. **A free core with supporter rewards.** Nobody has to donate and the engine is for everyone. Donations fund the testing and the releases, and come back as coins you use for supporter rewards.

## Install

**Linux, one line:** `curl -fsSL https://raw.githubusercontent.com/poisonxa16/pxa/main/install.sh | bash`

**Windows:** download `install-pxa.ps1` from the release page and, in the download folder, run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1`.

**Linux x86_64 tarball:** from [Releases](https://github.com/poisonxa16/pxa/releases), pick `pxa-v6.0.0-linux-x86_64-cuda12.8-sm60_61_70_75_80_86_89.tar.gz` (needs glibc 2.35 or newer, Ubuntu 22.04 and newer). Check it against its `.sha256`, unpack (one folder, `pxa-v6.0.0/`), run. See [docs/INSTALL.md](docs/INSTALL.md#linux-by-hand-tarball).

**Docker:** with no model under `/models`, the start line needs the word `gui` at its end; with a model, add `-e PXA_CONTROL=1` instead.
```
docker run -d --name pxa-6 --cap-add SYS_NICE --gpus '"device=0"' --shm-size=1g -p 127.0.0.1:7777:7777 -p 8080:8080 \
    -v /path/to/models:/models -v pxa-data:/pxa-data -v pxa-encode:/work/.local/share/pxa \
    ghcr.io/poisonxa16/pxa:v6.0.0 gui
```
Then open `http://localhost:7777`. To open Control from another PC, write `-p 7777:7777` instead and add `-e PXA_CONTROL_PASSWORD=<8 or more characters>`. `-v pxa-data:/pxa-data` keeps your models, settings and chats across image updates. If `--gpus` fails with an `ldcache` error (some hosts, Unraid among them), use `--runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=GPU-<uuid>` instead. Updating a container you already have: first copy your settings over, then pull the new image. See [docs/INSTALL.md](docs/INSTALL.md#docker-linux-nvidia-runtime).

**Docker Compose:** `docker/docker-compose.yml` starts the container through the PXA launcher: set `MODELS_DIR` and `MODEL_FILE` in `.env` (the file becomes `PXA_MODEL=/models/<file>.gguf` inside the container) and keep any draft-head `*mtp*.gguf` in the same folder. Context and extra launcher options go in `CTX` and `PXA_EXTRA_FLAGS`; raw engine arguments via `command:` skip the launcher. The `pxa-config` volume keeps PXA Control's settings (model picked, access token) across recreates.

**PXA Control in Docker:** the `gui` command starts Control only; with a model and `-e PXA_CONTROL=1` it starts next to the server. It opens on this PC only (`-p 127.0.0.1:7777:7777`). The API answers on port 8080, and other computers in your network can reach it; write `-p 127.0.0.1:8080:8080` to keep it on this PC.

**PXA Control:** part of the Linux build on the release page. Control ships as a compiled app.

**Updating.** In Control, click the version text at the bottom of any page, or the Update button on Home, and install 6.0.0. Or run `~/.local/share/pxa/current/bin/pxa-update apply`. If the update in Control 5.1.0 stops after 40 minutes, use the terminal command; it has no time limit. **Windows:** PXA Control 5.1.0 says "Up to date" even when it is not. Close Control, download `install-pxa.ps1` fresh from the release page and, in the download folder, run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1`.

**Going back to 5.1.0** (your settings, chats and models stay). **Linux**, if you updated from 5.1.0: Control, Update, **Go back to 5.1.0**, or `~/.local/share/pxa/current/bin/pxa-update rollback`. **Windows:** close Control and run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1 -Version v5.1.0`. **Docker:** stop the new container and start your old one again.

**Updating Docker.** In Docker, ignore the slider and the `sudo` line in the Update window of 5.1.0. Pull the new image instead. Coming from 5.1.0 with only `/pxa-data` mounted? Your settings and chats are still inside the old container. Copy them once, while the old container is still running (`pxa` is the name of your container):
```
docker exec -u 0 pxa sh -c 'mkdir -p /pxa-data/config && cp -a /work/.config/pxa/. /pxa-data/config/'
```
Then stop it, but keep it until 6.0.0 works for you: it is your way back. Start v6.0.0 with the same `-v ...:/pxa-data`, as `pxa-6` as in the start line above (it also has `-v pxa-encode:/work/.local/share/pxa`, which holds the encoder and its jobs). If you already mount `-v pxa-config:/work/.config`, there is nothing to copy: keep that line. Forgot it? The old container still has them: `docker stop pxa-6`, then `docker cp -a pxa:/work/.config/pxa/. - | docker cp -a - pxa-6:/pxa-data/config/`, then `docker start pxa-6`. From 6.0.0 on, your settings stay in `/pxa-data` by themselves. If you update an existing container, keep the `-p` line you have. 

**Compose:** look into your `docker-compose.yml` first. Is there a line `pxa-config:/work/.config`? Then your settings and chats are safe in that volume and there is nothing to copy: set `PXA_VERSION=v6.0.0` in your `.env`, then `docker compose pull && docker compose up -d`. No such line? Copy your settings first with the `docker exec` line above, while 5.1.0 still runs, because `up -d` removes the old container. That copy needs the line `pxa-data:/pxa-data` in your file. Neither of the two lines there? Ask us on Discord before you update. To go back, set `PXA_VERSION` back to the version you had before and run the same two commands; if your compose file has `pxa-data:/pxa-data` instead of the `pxa-config` line, two more lines fetch your settings: see [docs/INSTALL.md](docs/INSTALL.md).

**Joined an earlier beta with coins?** 6.0.0 is for everybody and needs no coins. Choose the public channel once in the Update window.

Releases contain: the Linux tarball, the Docker image reference and digest, the Control package, the .sha256 files and release notes. GitHub's automatic "Source code" downloads contain the docs only.

## Repository

| Path | What |
|---|---|
| `docs/` | install, Mem Boost, FAQ, troubleshooting, how we measure, release notes |
| [`docs/FEATURES.md`](docs/FEATURES.md) | How to use every feature: what it does, the clicks in PXA Control, the command line, and how to turn it off. Also at https://pxa.pxanetwork.com/features/. |
| [`opencode/`](opencode/README.md) | PXA for OpenCode, our free plugin, with its own licence in `opencode/LICENSE.md` |
| `docker/` | the Compose file and its `.env` example |
| `plugin-api/` | plugin spec and manifest schema |
| `measurements/` | `5.0.0.md`, `5.0.1.md`, `6.0.0.md`: the published numbers, with their method |
| `LICENSE` | MIT, for the docs and plugin API |
| `LICENSE-PXA-BINARY.md` | terms for the PXA binaries |
| `NOTICE.md` | third-party licence notices |

The PXA programs in the release packages, PXA Control included, are compiled binaries under LICENSE-PXA-BINARY.md; third-party licence notices are in NOTICE.md.

## Community

[Discord](https://discord.pxanetwork.com) · [Leaderboard](https://benchmarks.pxanetwork.com) · [Reddit](https://www.reddit.com/r/PXANetwork/). Bug reports: Discord support desk or an issue here (card, driver, version, log).

## Good to know in 6.0.0
- Windows: Save States and Long memory start switched off. The fast engine for two cards is for Linux and Docker. Windows was tried on Windows 11.
- Anibal in the Store for Linux, Docker and Windows, PXA Hive Lite for Linux and Windows.
- If something is worse than in 5.1.0, go back. Linux: Control, Update, **Go back to 5.1.0**. Windows: close Control and run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1 -Version v5.1.0`. Docker: stop the new container and start your old one.
- More: [docs/FEATURES.md](docs/FEATURES.md). Known issues are listed in `docs/KNOWN-ISSUES.md` in the package and on the support desk.
