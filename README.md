# PXA

Local AI on the NVIDIA cards the industry moved past. PXA is an inference engine, a browser control room (PXA Control), a quant encoder (PXQN) and card tools, built and measured on Tesla P100 and Tesla V100 cards in our own machines.

**PXA 6.0.1.** Everyday speeds at default settings are on the [release page](https://github.com/poisonxa16/pxa/releases/latest) and in [measurements/6.0.0.md](measurements/6.0.0.md), with the method. The tables of PXA Zoom Mini are in [measurements/6.0.1.md](measurements/6.0.1.md).

PXA 6.0.1 · for everybody · Linux x86_64, Windows and Docker · [Download](https://github.com/poisonxa16/pxa/releases) · [Install](docs/INSTALL.md) · [How we measure](docs/HOW-WE-MEASURE.md)

**Guides:** [Getting started](https://pxa.pxanetwork.com/getting-started/) · [Setup guide](https://pxa.pxanetwork.com/setup/) · [Troubleshooting](https://pxa.pxanetwork.com/troubleshooting/) · [How to use every feature](docs/FEATURES.md) ([on the site](https://pxa.pxanetwork.com/features/))

Find your card: [Tesla P100](#tesla-p100) · [Tesla V100](#tesla-v100) · [GTX 10-series and RTX 30-series](#gtx-10-series-and-rtx-30-series) · [RTX engine](docs/RTX.md) · [Add-ons](#add-ons) · [How we differ](#how-we-differ)

## New in 6.0.1

- **PXA Zoom Mini.** A small model by PXA Labs, made for code in English: code, tool calls and jobs with several steps. It runs on one card with 11 GB or more, it is a 22.2 GB download, and it needs 6.0.1. Get it on the Models page in PXA Control, or at [PXA-Zoom-Mini-PXQS](https://huggingface.co/poisonxa/PXA-Zoom-Mini-PXQS). Its tables are in [measurements/6.0.1.md](measurements/6.0.1.md).
- Answers start about a tenth of a second sooner with Qwen4 35B and models of its kind.
- Muse Glimmer 1.5 with Meta's drafting file beside it: on one V100, everyday texts went from 47 to 68 tokens a second and code from 47 to 99. The setting comes with the download, so it works without internet too.
- Long memory set to On or Auto, with Context on automatic: chats now start at full speed with drafting.
- A model download that breaks off goes on where it stopped.
- Saved chats with Muse Glimmer 1.5 and Gemma 4 go on where they were.
- Repairs for what you reported since Friday are on the [release page](https://github.com/poisonxa16/pxa/releases/latest).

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
- **RTX engine.** One RTX card with 8 GB or more can run a usual GGUF of Qwen4 35B on the RTX engine. PXA fetches a small add-on (about 350 MB) by itself at the first start, once. On one RTX 3080 Ti (12 GB), Windows 11, 64 GB of PC memory, an NVMe SSD, Unsloth's Qwen4-35B-A3B-UD-IQ2_XS writes about 200 tokens a second. It reads 1,340 tokens a second at a text of 3,000 tokens, about 2,800 at 10,000, 3,200 at 22,000 and 3,600 at 32,000. It is ready 32 to 45 seconds after the start. The download is 24.5 GB, and about 13 GB of it is the model. For this file the PC needs about 16 GB of free memory. With less, the usual engine runs and the start says why. PXQS and PXQN files (PXA Zoom Mini too), other models, pictures, two cards and long memory switched On stay on the usual engine. Our own files are fast there too: on the same PC our normal 10 GB file of Qwen4 35B writes about 170 tokens a second, PXA Zoom Mini about 150. In PXA Control the switch is **Launch**, **Advanced settings**, **RTX engine**: Automatic or Off. If the RTX engine stops, the usual engine takes over and the start says why. **The RTX engine is for the Linux and Windows programs; in Docker the usual engine runs.** We did not try: any other RTX card, a Linux PC of its own with an RTX card, or a PC with little memory (16 or 24 GB). RTX 50 cards are not supported yet. More in [docs/RTX.md](docs/RTX.md).

Run the benchmark in PXA Control (Benchmarks > Run benchmark), open Share your rig's speed, and post the image or the copied text in our benchmarks channel on [Discord](https://discord.pxanetwork.com), from the Discord account you linked in Control (Store > Link Discord). You get the Benchmarker role and our supporter models, once per Discord account and once per computer.

### Tesla P100
16 GB Pascal, built and tested here. Runs current model families through an OpenAI-style API. Add-ons that apply: PXA Control, PXA Enhance, Repair, PXQN quants, memory boost (supporter reward).

### Tesla V100
16 GB and 32 GB cards. Same engine and Control.

### GTX 10-series and RTX 30-series
These cards run PXA and Control. On GeForce cards a level the card already has keeps working. Looking for a new level is switched off in 6.0 and comes back with an update. An RTX 20, 30 or 40 card can use the RTX engine for a usual GGUF of Qwen4 35B. See [docs/RTX.md](docs/RTX.md).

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

**PXA Zoom Mini.** A small model by PXA Labs for code, tool calls and jobs with several steps, made for code in English. One card with 11 GB or more, 22.2 GB to download, needs PXA 6.0.1. Get it on the Models page in PXA Control, or at [PXA-Zoom-Mini-PXQS](https://huggingface.co/poisonxa/PXA-Zoom-Mini-PXQS). It is a PXQS file of Swift-Qwen4-35B-A3B by UkisAI (Apache-2.0). Thank you, UkisAI.

**PXA for OpenCode** (free). A plugin for the coding tool OpenCode: your PXA models show up there, and it remembers your project folder on your own PXA (with Save States switched on). It sees models started in PXA Control or with `/pxa-model`, not one started with the `pxa` command in a terminal. [How to install](opencode/README.md).

**Plugins.** New capability arrives as plugins. The spec and manifest schema are in [plugin-api/](plugin-api/).

## How we differ

1. **Old datacenter cards are built and tested here.** P100 and V100 are the cards we build and test on, not an afterthought.
2. **Numbers with their method.** Card, model, quant, version and prompts are in [measurements/6.0.0.md](measurements/6.0.0.md), which compares PXA 5.1.0 with PXA 6.0.0 on the same machine. A row comes off if a newer build no longer reproduces it.
3. **A free core with supporter rewards.** Nobody has to donate and the engine is for everyone. Donations fund the testing and the releases, and come back as coins you use for supporter rewards.

## Install

**Linux, one line:** `curl -fsSL https://raw.githubusercontent.com/poisonxa16/pxa/main/install.sh | bash`

**Windows:** download `install-pxa.ps1` from the release page and, in the download folder, run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1`.

**Linux x86_64 tarball:** from [Releases](https://github.com/poisonxa16/pxa/releases), pick `pxa-v6.0.1-linux-x86_64-cuda12.8-sm60_61_70_75_80_86_89.tar.gz` (needs glibc 2.35 or newer, Ubuntu 22.04 and newer). Check it against its `.sha256`, unpack (one folder, `pxa-v6.0.1/`), run. See [docs/INSTALL.md](docs/INSTALL.md#linux-by-hand-tarball).

**Docker:** with no model under `/models`, end the start line with the word `gui` (PXA Control only). To start a model with the container, leave `gui` out and add `-e PXA_CONTROL=1`.
```
docker run -d --name pxa-6 --cap-add SYS_NICE --gpus '"device=0"' --shm-size=1g -p 127.0.0.1:7777:7777 -p 8080:8080 \
    -v /path/to/models:/models -v pxa-data:/pxa-data -v pxa-encode:/work/.local/share/pxa \
    ghcr.io/poisonxa16/pxa:v6.0.1 gui
```
Then open `http://localhost:7777` and set a password within 15 minutes (after that the page asks for the token that `docker logs pxa-6` shows). To open Control from another PC, write `-p 7777:7777` instead and add `-e PXA_CONTROL_PASSWORD=<8 or more characters>`. `-v pxa-data:/pxa-data` keeps your models, settings and chats across image updates. If `--gpus` fails with an `ldcache` error (some hosts, Unraid among them), use `--runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=GPU-<uuid>` instead. Updating a container you already have: first copy your settings over, then pull the new image. See [docs/INSTALL.md](docs/INSTALL.md#docker-linux-nvidia-runtime). Two cards: the container must see both, so write `--gpus '"device=0,1"'` (with Compose `GPUS=0,1` in `.env`).

**Docker Compose:** `docker/docker-compose.yml` starts the container through the PXA launcher: set `MODELS_DIR` and `MODEL_FILE` in `.env` (the file becomes `PXA_MODEL=/models/<file>.gguf` inside the container) and keep any draft-head `*mtp*.gguf` in the same folder. Context and extra launcher options go in `CTX` and `PXA_EXTRA_FLAGS`; raw engine arguments via `command:` skip the launcher. The `pxa-config` volume keeps PXA Control's settings (model picked, access token) across recreates.

**PXA Control in Docker:** the `gui` command starts Control only; with a model and `-e PXA_CONTROL=1` it starts next to the server. It opens on this PC only (`-p 127.0.0.1:7777:7777`). The API answers on port 8080, and other computers in your network can reach it; write `-p 127.0.0.1:8080:8080` to keep it on this PC.

**PXA Control:** part of the Linux build on the release page. Control ships as a compiled app.

**Updating from 6.0.0**
- **Linux:** press Update in PXA Control, or run `~/.local/share/pxa/current/bin/pxa-update apply` in a terminal.
- **Windows:** close PXA Control, download `install-pxa.ps1` from the release page and run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1` in the download folder.
- **Docker:** `docker pull ghcr.io/poisonxa16/pxa:v6.0.1`, then `docker stop pxa-6` and `docker rename pxa-6 pxa-6-old` (use the name of your container). Now start the new one with the start line from this page (`docker run ... --name pxa-6 ...`) and the same `-p` and `-v` lines as before. Your settings and chats are in `pxa-data`. Never run both at the same time. With Compose, set `PXA_VERSION=v6.0.1` in your `.env` and run `docker compose pull && docker compose up -d`.
- **Mem Boost (Linux and Windows):** it has to be linked once after an update. Home shows a line with the **Re-link** button for it. Press it, confirm, and start your model again. Nothing you unlocked is lost. On a Linux PC without a desktop, run this once on the PC with the cards: `sudo ~/.local/share/pxa/current/bin/pxa-memboostd install --uid $(id -u)`

**Updating from 5.1.0 or older.** In Control, click the version text at the bottom of any page, or the Update button on Home, and install 6.0.1. Or run `~/.local/share/pxa/current/bin/pxa-update apply`. If the update in Control 5.1.0 stops after 40 minutes, use the terminal command; it has no time limit. **Windows:** PXA Control 5.1.0 says "Up to date" even when it is not. Close Control, download `install-pxa.ps1` fresh from the release page and, in the download folder, run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1`.

**How to go back.** On Linux: in Control, open the Update window and press **Go back to 6.0.0**. Your settings, chats and models stay. `~/.local/share/pxa/current/bin/pxa-update rollback` does the same in a terminal and needs no internet. On Windows, close Control and run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1 -Version v6.0.0`. In Docker: `docker stop pxa-6`, then `docker start pxa-6-old` (never both at the same time). Compose users: set `PXA_VERSION=v6.0.0` in `.env` and run `docker compose up -d` (the container is named `pxa`, not `pxa-6`). PXA Zoom Mini stays on your disk; it waits until you have 6.0.1 again.

**Going back to 5.1.0** if you came from it (your settings, chats and models stay). **Linux**, if you updated from 5.1.0: Control, Update, **Go back to 5.1.0**, or `~/.local/share/pxa/current/bin/pxa-update rollback`. **Windows:** close Control and run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1 -Version v5.1.0`. **Docker:** stop the new container and start your old one again.

**Updating Docker.** In Docker, ignore the slider and the `sudo` line in the Update window of 5.1.0. Pull the new image instead. Coming from 5.1.0 with only `/pxa-data` mounted? Your settings and chats are still inside the old container. Copy them once, while the old container is still running (`pxa` is the name of your container):
```
docker exec -u 0 pxa sh -c 'mkdir -p /pxa-data/config && cp -a /work/.config/pxa/. /pxa-data/config/'
```
Then stop it, but keep it until 6.0.1 works for you: it is your way back. Start v6.0.1 with the same `-v ...:/pxa-data`, as `pxa-6` as in the start line above (it also has `-v pxa-encode:/work/.local/share/pxa`, which holds the encoder and its jobs). If you already mount `-v pxa-config:/work/.config`, there is nothing to copy: keep that line. Forgot it? The old container still has them: `docker stop pxa-6`, then `docker cp -a pxa:/work/.config/pxa/. - | docker cp -a - pxa-6:/pxa-data/config/`, then `docker start pxa-6`. From 6.0.0 on, your settings stay in `/pxa-data` by themselves. If you update an existing container, keep the `-p` line you have. 

**Compose:** look into your `docker-compose.yml` first. Is there a line `pxa-config:/work/.config`? Then your settings and chats are safe in that volume and there is nothing to copy: set `PXA_VERSION=v6.0.1` in your `.env`, then `docker compose pull && docker compose up -d`. No such line? Copy your settings first with the `docker exec` line above, while 5.1.0 still runs, because `up -d` removes the old container. That copy needs the line `pxa-data:/pxa-data` in your file. Neither of the two lines there? Ask us on Discord before you update. To go back, set `PXA_VERSION` back to the version you had before and run the same two commands; if your compose file has `pxa-data:/pxa-data` instead of the `pxa-config` line, two more lines fetch your settings: see [docs/INSTALL.md](docs/INSTALL.md).

**Joined an earlier beta with coins?** 6.0.1 is for everybody and needs no coins. Choose the public channel once in the Update window.

Releases contain: the Linux tarball, the Docker image reference and digest, the Control package, the .sha256 files and release notes. GitHub's automatic "Source code" downloads contain the docs only.

## Repository

| Path | What |
|---|---|
| `docs/` | install, Mem Boost, FAQ, troubleshooting, how we measure, release notes, the RTX engine |
| [`docs/RTX.md`](docs/RTX.md) | The RTX engine: the card we measured, the file, the PC memory, the switch and what we did not try |
| [`docs/FEATURES.md`](docs/FEATURES.md) | How to use every feature: what it does, the clicks in PXA Control, the command line, and how to turn it off. Also at https://pxa.pxanetwork.com/features/. |
| [`opencode/`](opencode/README.md) | PXA for OpenCode, our free plugin, with its own licence in `opencode/LICENSE.md` |
| `docker/` | the Compose file and its `.env` example |
| `plugin-api/` | plugin spec and manifest schema |
| `measurements/` | `5.0.0.md`, `5.0.1.md`, `6.0.0.md`, `6.0.1.md` (PXA Zoom Mini): the published numbers, with their method |
| `LICENSE` | MIT, for the docs and plugin API |
| `LICENSE-PXA-BINARY.md` | terms for the PXA binaries |
| `NOTICE.md` | third-party licence notices |

The PXA programs in the release packages, PXA Control included, are compiled binaries under LICENSE-PXA-BINARY.md; third-party licence notices are in NOTICE.md.

## Community

[Discord](https://discord.pxanetwork.com) · [Leaderboard](https://benchmarks.pxanetwork.com) · [Reddit](https://www.reddit.com/r/PXANetwork/). Bug reports: Discord support desk or an issue here (card, driver, version, log).

## Good to know in 6.0.1
- Windows: Save States and Long memory start switched off. The fast engine for two cards is for Linux and Docker. Windows was tried on Windows 11. The RTX engine measurement on one RTX 3080 Ti is in [docs/RTX.md](docs/RTX.md).
- Anibal in the Store for Linux, Docker and Windows, PXA Hive Lite for Linux and Windows.
- If something is worse than in 6.0.0, go back. Linux: Control, Update, **Go back to 6.0.0**. Windows: close Control and run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1 -Version v6.0.0`. Docker: `docker stop pxa-6`, then `docker start pxa-6-old`. Compose users: set `PXA_VERSION=v6.0.0` in `.env` and run `docker compose up -d`.
- Pictures and very long chats: with the picture part loaded, a chat with Qwen4 35B holds up to 65,536 tokens on a 16 GB card. For longer chats start without the picture part.
- More: [docs/FEATURES.md](docs/FEATURES.md). Known issues are listed in `docs/KNOWN-ISSUES.md` in the package and on the support desk.
