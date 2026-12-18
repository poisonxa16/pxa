# PXA

Local AI on the NVIDIA cards the industry moved past. PXA is an inference engine, a browser control room (PXA Control), a quant encoder (PXQN) and card tools, built and measured on Tesla P100 and Tesla V100 cards in our own machines.

<p align="center"><img src="docs/img/pxa-501-speed.gif" alt="PXA 5.0.1 generation speed per card, default settings unless marked" width="900"></p>
<p align="center"><b>Let our numbers speak for themselves.</b><br>PXA 5.0.1, default settings unless marked · steady-state generation speed, Qwen4 35B-A3B PXA quant · <a href="measurements/5.0.1.md">numbers and method</a></p>

PXA 5.1 · Linux x86_64, Windows and Docker · On Windows? Download PXA Control and the engine zip from the release page · [Download](https://github.com/poisonxa16/pxa/releases) · [Install](docs/INSTALL.md) · [How we measure](docs/HOW-WE-MEASURE.md)

**Guides:** [Getting started](https://pxa.pxanetwork.com/getting-started/) · [Setup guide](https://pxa.pxanetwork.com/setup/) · [Troubleshooting](https://pxa.pxanetwork.com/troubleshooting/) · [How to use every feature](docs/FEATURES.md) ([on the site](https://pxa.pxanetwork.com/features/))

Find your card: [Tesla P100](#tesla-p100) · [Tesla V100](#tesla-v100) · [GTX 10-series and RTX 30-series](#gtx-10-series-and-rtx-30-series) · [Add-ons](#add-ons) · [How we differ](#how-we-differ)

## Why PXA

- **PXA Control on Linux and Windows.** One app for chat, models, benchmarks, Repair and plugins. No command line needed.
- **One-click models.** Home > Get a model downloads a model and starts it.
- **The best settings for your card, picked for you.** PXA Enhance picks tested settings for your card and model when the server starts.
- **Speed updates over the air.** On by default: new speed packs install by themselves the next time the engine starts. Windows gets this in its next update.
- **Mem Boost** (supporter reward). Faster memory-heavy runs, with the card watched for errors the whole time.
- **Chat in Control and on your phone.**
- **An OpenAI-compatible port** for the apps and tools you already use.
- **Runs on older cards.** Tesla P100, Tesla V100, GTX 1080 Ti and newer.

Run the benchmark in PXA Control (Benchmarks > Run benchmark), open Share your rig's speed, and post the image or the copied text in our benchmarks channel on [Discord](https://discord.pxanetwork.com), from the Discord account you linked in Control (Store > Link Discord). You get the Benchmarker role and our supporter models, once per Discord account and once per computer.

### Tesla P100
16 GB Pascal, first-class here. Runs current model families through an OpenAI-style API. Add-ons that apply: PXA Control, PXA Enhance, Repair, PXQN quants, memory boost (supporter reward).

### Tesla V100
16 GB and 32 GB cards. Same engine and Control.

### GTX 10-series and RTX 30-series
These cards run PXA and Control. Memory boost works on GeForce cards on Linux.

## What is in the box

- **Engine.** Serves models through an OpenAI-style API on your own machine.
- **PXA Control.** One app for chat, launching models, benchmarks, Repair, memory boost and plugins. No command line needed. Engine updates arrive in Control: accept the offer and restart.
- **Server web UI.** Chat with a running engine from a browser.
- **PXQN encoder.** Make your own quants in Control (supporter reward); classic PXQ quants stay free.
- **Repair.** Finds and helps fix an unstable card. Free.
- **Slipstream drafting.** The model's own MTP head and n-gram guessing run together, on by default. Turn it off in Launch, Advanced settings, or with `--spec-type none`. [How to](docs/FEATURES.md#slipstream-drafting-mtp).
- **Horizon, long memory.** Keeps the useful parts of a very long chat when the context would not fit on the card. In testing and off until you turn it on in PXA Control, Horizon. [How to](docs/FEATURES.md#horizon-long-memory).
- **Automatic settings updates.** Newer speed settings arrive as a signed table over the network, with no new version needed. `PXA_TUNE_CALLHOME=0` stops the check. [How to](docs/FEATURES.md#automatic-settings-updates).

## Add-ons

**Memory boost** (supporter reward). Faster memory-heavy runs on P100, V100 and GV100; it also works on GeForce and Quadro cards. It tests each card on its own, watches for errors the whole time, goes back to safe settings on one, and returns the card to stock on exit.

**PXA Enhance.** Picks tested settings for your card and model at server start.

**PXQN quants.** Smaller files at the same quality class, made with the encoder in Control.

**Plugins.** New capability arrives as plugins. The spec and manifest schema are in [plugin-api/](plugin-api/).

## How we differ

1. **Old datacenter cards are first-class.** P100 and V100 are the cards we build and test on, not an afterthought.
2. **Every number has a run id.** Card, model, quant, version, prompt set and run count for each run are in [measurements/5.0.1.md](measurements/5.0.1.md). Other engines are not named; a row is removed when a newer build no longer reproduces it.
3. **A free core with supporter rewards.** Nobody has to donate and the engine is for everyone. Donations fund the testing and the releases, and come back as coins you use for supporter rewards.

## Install

**Linux x86_64 tarball:** from [Releases](https://github.com/poisonxa16/pxa/releases), pick `pxa-v5.1.0-linux-x86_64-cuda12.8-sm60_61_70_75_80_86_89.tar.gz` (needs glibc 2.35 or newer, Ubuntu 22.04 and newer). Check it against its `.sha256`, unpack (one folder, `pxa-v5.1.0/`), run. See [docs/INSTALL.md](docs/INSTALL.md#linux-tarball).

**Docker:**
```
docker run --runtime=nvidia --shm-size=1g -e NVIDIA_VISIBLE_DEVICES=GPU-<uuid> -v <your folder>:/pxa-data -p 7777:7777 -p 8080:8080 ghcr.io/poisonxa16/pxa:v5.1.0
```
`-v <your folder>:/pxa-data` keeps models and settings across image updates. With `--privileged` a container sees every card, so also set `NVIDIA_VISIBLE_DEVICES=GPU-<uuid>` for the card you want. See [docs/INSTALL.md](docs/INSTALL.md#docker-linux-nvidia-runtime).

**Docker Compose:** `docker/docker-compose.yml` starts the container through the PXA launcher: set `MODELS_DIR` and `MODEL_FILE` in `.env` (the file becomes `PXA_MODEL=/models/<file>.gguf` inside the container) and keep any draft-head `*mtp*.gguf` in the same folder. Context and extra launcher options go in `CTX` and `PXA_EXTRA_FLAGS`; raw engine arguments via `command:` skip the launcher. The `pxa-config` volume keeps PXA Control's settings (model picked, access token) across recreates.

**PXA Control in Docker:** Control starts with the container. Open `http://<server-ip>:7777`. The access token is printed once in the container log (`docker logs <container>`). `PXA_CONTROL=0` turns Control off. The API answers on port 8080. The `gui` command starts Control only.

**PXA Control:** part of the Linux build on the release page. Control ships as a compiled app.

**Updating.** Engine updates arrive in Control: accept the offer and restart. From 4.0.3 run `pxa-update apply-file <tarball>` or use the one-line installer from the release page.

Releases contain: the Linux tarball, the Docker image reference and digest, the Control package, the .sha256 files and release notes. GitHub's automatic "Source code" downloads contain the docs only.

## Repository

| Path | What |
|---|---|
| `docs/` | install, Mem Boost, FAQ, troubleshooting, how we measure, release notes |
| [`docs/FEATURES.md`](docs/FEATURES.md) | How to use every feature: what it does, the clicks in PXA Control, the command line, and how to turn it off. Also at https://pxa.pxanetwork.com/features/. |
| `plugin-api/` | plugin spec and manifest schema |
| `measurements/` | `5.0.0.md`, `5.0.1.md`: every published run, by run number |
| `LICENSE` | MIT, for the docs and plugin API |
| `LICENSE-PXA-BINARY.md` | terms for the PXA binaries |
| `NOTICE.md` | third-party licence notices |

The PXA programs in the release packages, PXA Control included, are compiled binaries under LICENSE-PXA-BINARY.md; third-party licence notices are in NOTICE.md.

## Community

[Discord](https://discord.pxanetwork.com) · [Leaderboard](https://benchmarks.pxanetwork.com) · [Reddit](https://www.reddit.com/r/PXANetwork/). Bug reports: Discord support desk or an issue here (card, driver, version, log).

## Notes for 5.0
- Mem Boost in 5.0 runs on Linux: GeForce and Quadro cards on standard installs (systemd), plus P100, V100 and GV100. Windows follows.
- Windows: download PXA Control (pxa-control-win64.exe) and the engine zip (pxa-engine-win64-cuda12.zip) from the release page. The zip unpacks to a folder named pxa-engine-win64-cuda12. Rename it to engine, next to pxa-control-win64.exe (so llama-server.exe is in engine\bin).
