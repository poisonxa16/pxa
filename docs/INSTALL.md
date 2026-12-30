# Installing PXA 6.2

PXA 6.2 is for everybody. It needs no coins.

## What you need
- An NVIDIA card from Pascal up to the RTX 40 series (GTX 10 and 16, RTX 20, 30 and 40, TITAN RTX, the pro cards of those generations, P100 and V100). Cards older than Pascal are not supported. RTX 50 cards are not supported yet. One RTX card with 8 GB or more can run a usual GGUF of Qwen4 35B on the RTX engine; see [RTX.md](RTX.md).
- A current NVIDIA driver. Minimum: 570.
- Free disk for the model file you pick, and enough system RAM for any model parts that stay on the host. Qwen4 35B also runs in a PC with 16 GB of memory when its file is on an NVMe SSD. That is the usual engine. For the RTX engine, the file we measured needs about 16 GB of free PC memory, and the bigger 4 bit file about 25 GB. With less, the usual engine runs and the start says why. See [RTX.md](RTX.md).

## Linux, one line
```bash
curl -fsSL https://raw.githubusercontent.com/poisonxa16/pxa/main/install.sh | bash
```
It needs glibc 2.35 or newer (Ubuntu 22.04 and newer). Check with `ldd --version`. Every package is scanned before it is published.

## Linux, by hand (tarball)
1. Download the tarball from https://github.com/poisonxa16/pxa/releases. Its name starts with `pxa-v6.2.0-linux-x86_64`.
2. Check it before unpacking: `sha256sum -c <file>.sha256`.
3. Unpack into a new folder, never over an older version: `tar xzf <file>`, then `cd pxa-v6.2.0`. `./pxa --doctor` checks your cards and driver and starts nothing.
4. Start PXA Control: `./pxa`. It opens in your browser. Add `--lan` only if you want to open it from another computer on your network.
5. Control opens on the Home page, which guides the first run.

## Windows
Download `install-pxa.ps1` from the release page. Open PowerShell in the download folder and run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1`. It installs PXA Control and the engine. Windows was tried on Windows 11. The RTX engine measurement on one RTX 3080 Ti is in [RTX.md](RTX.md). Our files have no Microsoft certificate, so Windows can show "Windows protected your PC" when you start one: choose **More info**, then **Run anyway**, but only with files from the release page. On Windows, Save States and Long memory start switched off. Anibal in the Store for Linux, Docker and Windows, PXA Hive Lite for Linux and Windows.

## RTX engine
One RTX card with 8 GB or more can run a usual GGUF of Qwen4 35B on the RTX engine. PXA fetches a small add-on (about 350 MB) by itself at the first start on an RTX card, once, so the PC needs internet then. PXQS and PXQN files (PXA Zoom Mini too), other models, pictures, two cards and long memory switched On stay on the usual engine. In PXA Control the switch is **Launch**, **Advanced settings**, **RTX engine**: Automatic or Off. If the RTX engine stops, the usual engine takes over and the start says why. **The RTX engine is for the Linux and Windows programs; in Docker the usual engine runs.** The measured PC, the speeds and what we did not try are in [RTX.md](RTX.md).

## Docker (Linux, NVIDIA runtime)
This starts PXA Control. The page shows every model in the folder you mount at `/models`:

Docker needs the NVIDIA Container Toolkit: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html

```bash
docker run -d --name pxa-6 --cap-add SYS_NICE --gpus '"device=0"' --shm-size=1g -p 127.0.0.1:7777:7777 -p 8080:8080 \
    -v /path/to/models:/models -v pxa-data:/pxa-data -v pxa-encode:/work/.local/share/pxa \
    ghcr.io/poisonxa16/pxa:v6.2.0 gui
```

- Open http://localhost:7777 and set a password within 15 minutes of the start. After that the page asks for the token that `docker logs pxa-6` shows.
- To open Control from another PC, write `-p 7777:7777` instead and add `-e PXA_CONTROL_PASSWORD=<8 or more characters>`.
- Port 7777 is the page. Port 8080 is the model you start from it, and other computers in your network can reach it. To keep it on this PC, write `-p 127.0.0.1:8080:8080`.
- With no model under `/models`, the start line needs `gui` at its end (PXA Control only). To start a model with the container, add `-e PXA_CONTROL=1` and put a model under `/models`.
- More cards: `--gpus '"device=0,1"'`. More than one card needs `--shm-size=1g`.
- If `--gpus` fails with `nvidia-container-cli: ldcache error` (some hosts, Unraid among them), use `--runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=GPU-<uuid>` instead (`nvidia-smi -L` shows the names; two cards with a comma between them).
- Your settings, chats, saved states and wallet stay in `/pxa-data` from 6.0.0 on. `pxa-encode` holds the encoder and its jobs.
- Mem Boost needs the container to run privileged (Unraid: Privileged ON). See MEMBOOST.md. Everything else runs without it.

**Docker Compose.** `docker/docker-compose.yml` in this repository starts the container with the PXA launcher; copy it and `.env.example` (as `.env`) into one folder and set `MODELS_DIR` and `MODEL_FILE`. To update an existing Compose setup, see "Updating to 6.2" below.

## Updating to 6.2

### From 6.0.0, 6.0.1 or 6.1.0
- **Linux:** press Update in PXA Control, or run `~/.local/share/pxa/current/bin/pxa-update apply` in a terminal.
- **Windows:** close PXA Control, download `install-pxa.ps1` from the release page and run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1` in the download folder.
- **Docker:** `docker pull ghcr.io/poisonxa16/pxa:v6.2.0`, then `docker stop pxa-6` and `docker rename pxa-6 pxa-6-old` (use the name of your container). Now start the new one with the start line from this page (`docker run ... --name pxa-6 ...`) and the same `-p` and `-v` lines as before. Your settings and chats are in `pxa-data`. Never run both at the same time. With Compose, set `PXA_VERSION=v6.2.0` in your `.env` and run `docker compose pull && docker compose up -d`.
- **Mem Boost (Linux and Windows):** it has to be linked once after an update. Home shows a line with the **Re-link** button for it. Press it, confirm, and start your model again. Nothing you unlocked is lost. On a Linux PC without a desktop, run this once on the PC with the cards: `sudo ~/.local/share/pxa/current/bin/pxa-memboostd install --uid $(id -u)`

### From 5.1.0 or older
**Linux.** Update in PXA Control, or in a terminal: `~/.local/share/pxa/current/bin/pxa-update apply`. If the update in Control 5.1.0 stops after 40 minutes (slow line), use the terminal command. It has no time limit. A download that breaks off goes on where it stopped. An update needs about 5 GB of free disk.

**Windows.** PXA Control 5.1.0 on Windows says "Up to date" even when it is not. Close PXA Control, download the new `install-pxa.ps1` from the 6.2 release page (the copy from 5.1.0 does not start) and run it in the download folder: `powershell -ExecutionPolicy Bypass -File install-pxa.ps1`.

**Mem Boost after the update (Linux and Windows).** 6.2 lives in a new folder, and Mem Boost has to be linked to it once. The password window (on Windows the permission window) for that comes by itself one time. If you missed it, open **Mem Boost** in Control, press **Re-link**, confirm, and start your model again. Nothing you unlocked is lost. A Linux PC without a desktop, or Control opened from another computer? Run this once on the PC with the cards: `sudo ~/.local/share/pxa/current/bin/pxa-memboostd install --uid $(id -u)`

**Docker.** In Docker, ignore the slider and the `sudo` line in the Update window of 5.1.0. Pull the new image instead.

**Docker run.** Coming from 5.1.0 with only `/pxa-data` mounted? Your settings and chats are still inside the old container. Copy them once, while the old container is still running:

```bash
docker exec -u 0 pxa sh -c 'mkdir -p /pxa-data/config && cp -a /work/.config/pxa/. /pxa-data/config/'
```

(`pxa` is the name of your container.) Then stop it, but keep it until 6.2 works for you: it is your way back. Start v6.2.0 with the same `-v ...:/pxa-data`, as `pxa-6` as in the start line above (it also has `-v pxa-encode:/work/.local/share/pxa`, which holds the encoder and its jobs). If you already mount `-v pxa-config:/work/.config`, there is nothing to copy: keep that line. Forgot it? The old container still has them: `docker stop pxa-6`, then `docker cp -a pxa:/work/.config/pxa/. - | docker cp -a - pxa-6:/pxa-data/config/`, then `docker start pxa-6`. If you update an existing container, keep the `-p` line you have.

**Docker Compose.** Look into your `docker-compose.yml` first. Is there a line `pxa-config:/work/.config`? Then your settings and chats are safe in that volume and there is nothing to copy. Set `PXA_VERSION=v6.2.0` in your `.env`, then:
```bash
docker compose pull && docker compose up -d
```
No such line? Copy your settings first, while 5.1.0 still runs, because `up -d` removes the old container:
```bash
docker exec -u 0 pxa sh -c 'mkdir -p /pxa-data/config && cp -a /work/.config/pxa/. /pxa-data/config/'
```
This works only when your compose file has the line `pxa-data:/pxa-data`. Neither of the two lines in your file? Do not update yet, ask us on Discord first. (The compose file on this page has the `pxa-config` line.)

**Joined an earlier beta with coins?** 6.2 is for everybody and needs no coins. Choose the public channel once in the Update window. You do not need to unlock a beta for 6.2.

## Going back
Your settings, chats and models stay. PXA Zoom Mini and PXA Kraken stay on your disk and open in 6.1.0. PXA Hydra stays on your disk too: PXA 6.1.0 opens it, but on a single 16 GB card it is very slow there.

**From 6.2 to 6.1.0**
- **Linux:** in Control, open the Update window and press **Go back to 6.1.0**, or run `~/.local/share/pxa/current/bin/pxa-update rollback` in a terminal (no internet needed; it goes back to the version you had before).
- **Windows:** close Control and run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1 -Version v6.1.0` in the download folder.
- **Docker run:** `docker stop pxa-6`, then `docker start pxa-6-old`. Never run both at the same time.
- **Docker Compose:** to go back, set `PXA_VERSION=v6.1.0` in `.env` and run `docker compose pull && docker compose up -d`.

**If you came from 5.1.0 and want it back**
- **Linux**, if you updated from 5.1.0: in PXA Control press **Go back to 5.1.0** in the Update window, or run `~/.local/share/pxa/current/bin/pxa-update rollback` in a terminal (no internet needed).
- **Windows:** close Control and run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1 -Version v5.1.0` in the download folder.
- **Docker run:** stop the new container (`pxa-6`) and start your old one (`pxa`) again.
- **Docker Compose:** set `PXA_VERSION` in your `.env` back to the version you had before and run `docker compose pull && docker compose up -d`. If your compose file has the line `pxa-data:/pxa-data` instead of the `pxa-config` line, the old version starts empty. Nothing is lost, these two lines fetch your settings and chats: `docker exec -u 0 pxa sh -c 'mkdir -p /work/.config/pxa && cp -a /pxa-data/config/. /work/.config/pxa/'`, then `docker restart pxa`.

## First run
1. Open Control. On Home it checks your cards and names what it found. If a card is missing or unsupported it says why.
2. Pick a model (next section) and press Start. If Start refuses, the line under the button says why.
3. A big model shows load progress (data read, rate, time left). A busy first load is not stuck.
4. With no flags, PXA applies defaults already proven for your card and model.

## Picking a model
- Models tab in Control: one-click downloads and the list of PXA models. Files in any case (`.GGUF`) are found.
- PXA files (PXQ, PXQN) are our own quant files for the cards we support. Making your own PXQ and PXQN files is free (see FAQ.md, question 13). PXQS is the new format of 6.0 and is free to download; files in it need 6.0. PXA Zoom Mini, a small model for code in English (one card with 11 GB or more, 22.2 GB to download), is a PXQS file and needs 6.0.1: [PXA-Zoom-Mini-PXQS](https://huggingface.co/poisonxa/PXA-Zoom-Mini-PXQS).
- Standard GGUF files also load. The models we publish are listed in MODELS.md. On an RTX card, a usual GGUF of Qwen4 35B can use the RTX engine. PXQS, PXQN and PXA Zoom Mini stay on the usual engine. See [RTX.md](RTX.md).
- The model file plus the context cache must fit in card memory, or the rest stays in system RAM (slower).
- Vision models: pass a projector with `--mmproj`, or place a matching projector file next to the model.

## Horizon
Horizon, the long memory, is on by itself with Qwen4 35B on one 16 GB P100 or V100, in a start without the picture part. A short chat runs as before, a long one simply goes on. In other starts you switch it on in Control, where the model supports it (Qwen4 35B: on a 16 GB card).

## Turn off sharing (optional)
PXA shares anonymous card stats by default (see FAQ.md). Switch it off with the anonymous run-stats sharing switch in the Control footer.

## Problems
Post in the support desk on Discord: https://discord.pxanetwork.com. See TROUBLESHOOTING.md.
