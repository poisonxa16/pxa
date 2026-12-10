# Installing PXA 5.0

## What you need
- An NVIDIA card, Pascal or newer (GTX 10-series, RTX, TITAN RTX, pro RTX, P100, V100 family). Older cards are not supported.
- A current NVIDIA driver. Minimum: 570.
- Free disk for the model file you pick, and enough system RAM for any model parts that stay on the host.

## Linux (tarball)
1. Download the tarball from https://github.com/poisonxa16/pxa/releases. It is named `pxa-v5.0.1-linux-x86_64-cuda12.8-sm60_61_70_75_80_86_89.tar.gz`. Needs glibc 2.35 or newer (Ubuntu 22.04 and newer). Check with `ldd --version`.
2. Check it before unpacking: `sha256sum -c <file>.sha256`. Every package is scanned before it is published.
3. Unpack into a new folder, never over an older version: `tar xzf <file>`, then `cd pxa-v5.0.1`. `./pxa --doctor` checks your cards and driver and starts nothing.
4. Start PXA Control: `./pxa`. It opens in your browser. Add `--lan` only if you want to open it from another computer on your network.
5. Control opens on the Home page, which guides the first run.

## Docker (Linux, NVIDIA runtime)
- Use the NVIDIA runtime and name your card by uuid: `--runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=GPU-<uuid>` (not `--gpus`).
- Mount your data folder: `-v <dir>:/pxa-data`. Your supporter key goes in `/pxa-data/config`.
- Mem Boost needs the container to run privileged (Unraid: Privileged ON). See MEMBOOST.md. Everything else runs without it.
- Publish the ports: `-p 7777:7777 -p 8080:8080`. 7777 is PXA Control, 8080 is the API.
- Image: `ghcr.io/poisonxa16/pxa:v5.0.2`.

## PXA Control
- Part of the Linux tarball and the Docker image.
- Docker: Control starts with the container. Open `http://<server-ip>:7777`. The access token is printed once in the container log (`docker logs <container>`). `PXA_CONTROL=0` turns it off. The `gui` command starts Control only.
- Windows: download PXA Control (pxa-control-win64.exe) and the engine zip (pxa-engine-win64-cuda12.zip) from the release page. The zip unpacks to a folder named pxa-engine-win64-cuda12. Rename it to engine, next to pxa-control-win64.exe (so llama-server.exe is in engine\bin).

## Mem Boost and your system
- Mem Boost in 5.0 runs on Linux: GeForce and Quadro cards on standard installs (systemd), plus P100, V100 and GV100. Windows follows.

## First run
1. Open Control. On Home it checks your cards and names what it found. If a card is missing or unsupported it says why.
2. Pick a model (next section) and press Start. Start tells you why if it refuses; the plan lists every decision it made for your cards.
3. A big model shows load progress (data read, rate, time left). A busy first load is not stuck.
4. With no flags, PXA applies defaults already proven for your card and model. The output does not change.

## Picking a model
- Models tab in Control: one-click downloads and the list of PXA models. Files in any case (`.GGUF`) are found.
- PXA files (PXQ, PXQN) are our own quant files for the cards we support. Making your own PXQN files is a supporter reward, with Store coins (see FAQ.md).
- Standard GGUF files also load. The models we publish are listed in MODELS.md in the package.
- The model file plus the context cache must fit in card memory, or the rest stays in system RAM (slower).
- Vision models: pass a projector with `--mmproj`, or place a matching projector file next to the model.

## Updating
- From 4.0.3: run `pxa-update apply-file <tarball>` (or the one-line installer from the release page). Both stage in the install folder and roll back on failure.
- From 4.x: Control checks for a new build when it opens. Accept the update and restart Control. If the Mem Boost card then shows Re-link, press it once.
- Engine updates arrive in Control.

## Turn off sharing (optional)
PXA shares anonymous card stats by default (see FAQ.md). Switch it off with the anonymous run-stats sharing switch in the Control footer, or "Share anonymous card stats" in the memory boost panel.

## Problems
Post in the support desk on Discord. See TROUBLESHOOTING.md.

