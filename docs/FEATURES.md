# How to use every feature

This page covers each PXA 6.3 feature in the same four parts: what it does, how to use it in PXA Control, how to use it from the command line, and how to turn it off. Command lines run from the folder you unpacked, for example `./pxa`.

Other guides: Getting Started (first model to first chat), Setup Guide (install, drivers, cards, models, updates), Troubleshooting (symptom to fix).

## Contents

- Quick start and install
- PXA Control pages
- Horizon (long memory)
- Slipstream drafting (MTP)
- Automatic settings updates
- Mem Boost (Lite, Auto, and the earlier-errors warning)
- Enhance and Overdrive
- GPU profiles
- Models and files
- Encode
- Connect, API and Home Assistant
- Plugins and coins
- Benchmarks
- Chats that come back at once
- Start sentence and self test
- Hot model swap
- Multi-card split
- RTX engine

## Quick start and install

**What it does.** Gets PXA running on Linux, Windows or Docker. Windows was tried on Windows 11.

**In Control.** Run `./pxa`. PXA Control opens in your browser at http://127.0.0.1:7777 (the next free port if that one is taken). Pick your cards and a model on Home, then press **Start**. Nothing starts until you press Start.

**Command line.**

```
tar xzf pxa-v6.3.0-linux-x86_64-cuda12.8-sm60_61_70_75_80_86_89.tar.gz
cd pxa-v6.3.0
./pxa --doctor
./pxa
```

- `./pxa --doctor` checks your cards, driver and CPU and starts nothing.
- `./pxa --gpus 0 --model your-model.gguf --yes` starts a server and opens Control next to it.
- `./run-server.sh -m /path/to/model.gguf` starts a plain server on http://127.0.0.1:8080. Add `--host 0.0.0.0` to reach it from another machine.
- One-line installer: `curl -fsSL https://raw.githubusercontent.com/poisonxa16/pxa/main/install.sh | bash`. Add `-s -- --docker` after `bash` for the container image.
- Windows: download `install-pxa.ps1` from the release page and, in the download folder, run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1`. The Windows steps are in the install guide.

**Turn it off.** Stop the server with **Stop** on the Servers page, or end the `./pxa` process. Control listens on this computer only unless you pass `--lan`.

## PXA Control pages

**What it does.** One local web app for everything below.

| Page | Use it to |
|---|---|
| Home | Follow the first-run guide, pick a model, press Start. |
| Chat | Talk to a running server and read the speed of each reply. |
| Launch | Pick cards and a model. **Show plan** prints the exact command and the reason for each setting. |
| Servers | Start, stop, restart and read the log of every server. |
| Models | Point Control at your model folders and download published files. |
| Encode | Turn a Hugging Face model into a PXQ or PXQN file. |
| Benchmarks | See speed history and benchmark your rig. |
| GPU profiles | Quieter, cooler or faster cards, each change shown first. |
| Live | Charts of speed, acceptance, memory, load, temperature and power. |
| Rig | Cards, driver, PCIe link and a doctor for launch problems. |
| Plugins and Store | Plugins and the coin wallet. |
| Connect | Copy a config block into another app. |
| Mem Boost | Per-card memory boost (see below). |
| Horizon | Long memory settings (see below). |

**Command line.** `./pxa` opens Control. `./pxa --lan` lets other computers on your network open it; it adds an access token.

**Turn it off.** Close the `./pxa` process. Control starts no server on its own.

## Horizon (long memory)

**What it does.** Horizon keeps the useful parts of a very long chat when the context would not otherwise fit on the card. When the whole context fits, the normal cache runs. Horizon, the long memory, is on by itself with Qwen4 35B on one 16 GB P100 or V100, in a start without the picture part, and with PXA Kraken there for a chat longer than 262,144 tokens. A short chat runs as before, a long one simply goes on. In other starts you switch it on in Control, where the model supports it (Qwen4 35B: on a 16 GB card).

With Long memory set to On or Auto and Context on automatic, a chat starts at full speed with drafting. A chat that gets longer than the card holds goes on in long memory, and it no longer ends with an error where the card's memory ends. Since 6.3 the long memory takes the chat over as it stands; before, PXA read the whole chat again. If you switch thinking on or off in a very long chat, PXA reads the whole chat once more. On Windows, long memory starts switched off. Long chats that go on in Horizon keep drafting. The same holds when you switch the long memory on yourself, as long as one chat writes at a time. On one GTX 1080 Ti drafting still rests while a chat is longer than the card holds: writing runs at the plain speed of the model there, and drafting is back when the chat fits the card again.

On one GTX card with 11 or 12 GB you switch it on yourself: Control, Horizon, On. The plain start keeps the whole card for speed there. With long memory on, a small part of the model moves into the PC's memory, so short chats write slower (one GTX 1080 Ti, Qwen4 35B: the card itself holds 32,768 tokens; after that it writes about 30 tokens a second and reads about 115). Drafting rests in the long memory there.

**Pictures and very long chats.** With the picture part loaded, a chat with Qwen4 35B holds up to 65,536 tokens on a 16 GB card. For longer chats start without the picture part. If you switch the long memory on by hand and load the picture part too, keep pictures out of the very long chat: after a picture, older text can no longer be looked up there.

**In Control.** Open **Horizon** in the sidebar. There you switch it on or off.

1. Turn **Long memory** on. The choice is Auto, On or Off.
2. To treat one model differently, use **Long memory for one model** and pick a choice for that model. Models left on "Same as above" follow the main setting.
3. Settings are in three groups: **Main settings**, **More settings**, and **Expert settings (leave alone unless you know why)**. Leave Expert alone.
4. **Reset to defaults** puts every setting back.
5. A setting marked "set outside Control" is read-only here, because a value from your shell or service wins.
6. Start (or restart) the server. The setting is read when the model loads.

**Command line.** The settings are read once when the model loads.

| Name | Default | Meaning |
|---|---|---|
| `PXA_KVP_ENABLE` | 2 | 0 off, 1 on, 2 auto (on only where the model passed its checks and the context is above the minimum). |
| `PXA_KVP_MIN_CTX` | 8192 | Below this context the normal cache runs (4096 to 65536). |
| `PXA_KVP_MAX_CTX` | 2097152 | The largest context the policy accepts. |
| `PXA_KVP_STORE_DIR` or `--kv-memory-dir` | the app data folder | Where the long-memory archive is kept between sessions. |
| `PXA_KVP_STORE_CAP_GB` | 64 | Disk cap of that archive, in GB (4 to 2000). |

An out-of-range value is ignored and the default stays. Horizon is not used with a tensor split.

**Up to 10 million tokens (Linux and Docker).** Set Long memory to 2, 4 or 10 million when you start the model in Control, or start with `--long-memory 10M`. Our test: Qwen4 35B on one V100 16 GB. On a P100 we have not tried that size with 6.0. Have about 35 GB of free PC memory. It runs without drafting and without pictures. The model was trained for 1 million tokens; past that it is good at finding facts and weaker at an overview of everything.

**Two long chats at the same time (Linux and Docker).** Set Parallel slots to 2 in Control, or start with `--np 2`. For Qwen4 35B on one 16 GB P100 or V100, up to 1 million tokens for each chat. It takes about 38 GB of free PC memory and the whole card. From 6.2 on both chats keep drafting: together 133 tokens a second on one V100 and 115 on one P100, measured with Qwen4 35B, 10.00 GB file. It runs without pictures.

**Turn it off.** In Control, set Long memory to Off (or Reset to defaults while it is off). From the command line, `PXA_KVP_ENABLE=0`.

## Slipstream drafting (MTP)

**What it does.** Slipstream makes writing faster: PXA guesses ahead, with the model's own draft head if the file has one and by guessing from the chat, so each step can accept more than one token. It is on by default. A model file without a draft head uses guessing from the chat only. The model checks every guessed token.

**In Control.** Open **Launch**, then **Advanced settings (optional)**.

1. Tick **MTP speculation (--spec mtp, needs MTP tensors in the file)**. The note under it says whether the file has the tensors. For Muse Glimmer, the Launch page names the drafting file that PXA uses.
2. **N-gram drafting** has three choices: **auto** (the engine's default), **on**, and **off** (MTP alone).
3. Press **Show plan** to see which drafting the launch will use, then **Start**.

The Benchmarks page and its history have an **MTP** column, so you can see which runs used it.

**Command line.**

```
./pxa --gpus 0,1 --model model.gguf --spec mtp --yes
./run-server.sh -m model.gguf --spec-type mtp:n_max=3,p_min=0.75
./run-server.sh -m model.gguf --spec-type none
```

- With no `--spec-type`, the server picks the chain that was measured best for your cards and prints the chain it chose in the boot log. A `--spec-type` you type always wins and replaces the automatic choice.
- `PXA_SPEC_AUTO_CHAIN=cascade` or `ngram` picks the automatic chain by name.

**Turn it off.**

- Control: untick **MTP speculation**, and set **N-gram drafting** to **off**.
- Command line: `--spec-type none` turns drafting off for one run. `PXA_AUTO_SPEC=0` stops the server arming drafting by itself. `PXA_ENHANCE=0` returns to the older defaults.

## Automatic settings updates

**What it does.** PXA picks speed settings per model and card. Newer settings arrive as a signed table over the network, so a speed fix does not need a new version. The table is checked against a signature before use. If the check fails the old settings stay.

**In Control.** There is no switch for this yet. What you see: the Launch page and **Show plan** list the settings that were picked and why. New speed settings for your card arrive by themselves. The Update window (Help menu, **Update**) is where speed packs are offered and where the Mem Boost package updates, and only when you start the update.

**Command line.**

| Name | Effect |
|---|---|
| `PXA_TUNE_CALLHOME=0` | No check for a newer settings table. |
| `PXA_TUNE_TABLE_FILE` | Use a table file you name. |
| `PXA_CTL_OTA=0` | No check for a newer PXA Control. |
| `PXA_ANALYTICS=0` | No usage stats. Same as switching them off in Control. |

Set these in the shell or service that starts PXA, for example `PXA_TUNE_CALLHOME=0 ./pxa`.

**Turn it off.** `PXA_TUNE_CALLHOME=0`. A flag you type always wins over a settings table.

## Mem Boost (Lite, Auto, and the earlier-errors warning)

**What it does.** Mem Boost gets more out of a card that has proven it is safe, and it keeps each card's proven limit. Lite is the simple boost. Auto Boost keeps the card at the levels it has proven, and every step is checked. Your cards stay at stock until you select Mem Boost. On GeForce cards a level the card already has keeps working. Looking for a new level is switched off for now and comes back with an update.

**What you need.** On Linux with systemd the installer sets up the Mem Boost service once. In Docker the container runs with `--privileged`, the cards named by UUID (`GPU-...` from `nvidia-smi -L`), and the `pxa-data` volume. Without the volume Mem Boost keeps nothing and every card stays at stock.

**In Control.**

1. Open **Mem Boost**.
2. Pick a card and choose Lite or Auto.
3. If the card shows earlier errors, Control shows a warning first, for example: "Earlier errors were found on this card at step N. Mem Boost is off for this card." Read it. Mem Boost stays off for that card until you press **I understand, turn it on**. That is the Accept step. Auto does not apply, and a permanent setting is not saved, until you press it.
4. If a new error shows up while a card is boosted, the card goes back to stock at once and the warning returns. A new error needs a new Accept. An earlier Accept does not cover it.
5. If the page says a memory page is waiting to be retired, restart the computer first. That card stays at stock until you do.
6. On P100 and V100, **Calibrate again** on a card checks it again from the start.
7. When any card is waiting for an Accept, Control shows a bar on whatever page is open, once each time Control starts.

**Command line.**

| Flag or name | Effect |
|---|---|
| `--mem-boost` | Lite for this run. |
| `--mem-boost-auto` | Auto Boost for this run. |
| `--mem-boost-max` | The highest level the card has proven. |
| `--mem-boost-recalibrate` | Check the card again from the start (P100 and V100). |
| `--no-mem-boost` | Mem Boost off. It wins over every other Mem Boost flag. |

The Accept step is a button in Control. There is no command-line Accept.

**Turn it off.** `--no-mem-boost`, or set the card to stock on the Mem Boost page. Declining the warning leaves the card at stock.

## Enhance and Overdrive

**What it does.** Enhance is the engine's default level. With a plain command such as `llama-server -m model.gguf`, it reads your cards and the file header and fills every setting you left out (offload, split, context, batch sizes, flash attention, drafting). At boot it prints each decision with the reason. Overdrive is a set of switches for one measured setup that you turn on with a preset file in the package. It is not general.

**In Control.** **Launch**, **Show plan** prints the exact command and the reason for each setting. **PXA levers** in Advanced settings lists the switches you may name.

**Command line.**

```
PXA_EXPLAIN=1 llama-server -m model.gguf
./pxa-launch --explain -m /models/model.gguf --gpus 0,1
```

- `PXA_EXPLAIN=1` prints the plan and loads nothing.
- A flag you type always wins. If it was measured slower than the pick, the engine uses your value and prints one line saying what it costs.
- Overdrive: the preset is a file in the `presets/` folder of the package. Load it as a whole; do not retype the switches by hand.

**Turn it off.** `PXA_ENHANCE=0` goes back to the older default level.

## GPU profiles

**What it does.** Makes cards quieter, cooler or faster. Every change is shown first and can be undone.

**In Control.** Open **GPU profiles**. **Benchmark mode** keeps the cards you are measuring free. **New profile**, **Export** and **Import** manage profiles. Schedules and auto-start are on the same page. **Changes** lists every change, who made it and when.

**Command line.** Use the page.

**Turn it off.** Undo the change on the page, or open **Changes** and revert it.

## Models and files

**What it does.** Control reads each model file header and tells you what fits on one card, a pair, or neither. Published PXA files (PXQ and PXQN) download from the Models page. Any other GGUF the engine can read also runs. On one RTX card with 8 GB or more, a usual GGUF of Qwen4 35B can use the RTX engine; see [RTX.md](RTX.md).

**In Control.** Open **Models**, point it at your folders, and pick a file. The fit line shows where it will run. Published files download from the same page. A download that breaks off goes on where it stopped.

**Command line.**

```
./pxa --gpus 0 --model /models/your-model.gguf --yes
./pxa-launch --explain -m /models/your-model.gguf --gpus 0,1
```

Files are at https://huggingface.co/poisonxa. The README Models table lists which model family runs where.

**Turn it off.** Not a switch. Remove the folder from Models.

## Encode

**What it does.** Turns a Hugging Face model, or a folder or GGUF on this computer, into a PXQ or PXQN file for your cards.

**In Control.** Open **Encode**. Five steps: Source, Target, Checks, Run, Done.

1. **Get the encoder** if none is installed. **Free** makes the classic PXQ tiers and needs no key. **Pro** adds the PXQN tiers and is free for everybody too: type `/encoder` in the PXA Network Discord, paste the key the bot sends you, and press **Download Pro**.
2. Pick the model, press **Look it up**, choose the cards and a tier, run the checks, and start.
3. A running job can be resumed after you free disk space.
4. In Pro you choose who can load the file: **Only me**, **Any PXA supporter**, or **Anyone**.

**Command line.** Install the converter packages once, then start Control with the Python path:

```
python3 -m venv ~/pxa-convert && ~/pxa-convert/bin/pip install -r tools/requirements-convert.txt
PXA_CONVERT_PYTHON=~/pxa-convert/bin/python ./pxa
```

**Turn it off.** Cancel the job on the Encode page. A cancelled job can be resumed or removed.

## Connect, API and Home Assistant

**What it does.** The server speaks the usual chat API at `/v1`. The Connect page copies a ready config block for Home Assistant, Frigate, Paperless, Open WebUI, SillyTavern and Continue. Home Assistant can also read the server directly.

**In Control.** Open **Connect**. Type the **Host**, **Port** and **Model** at the top, then copy the block for your app. Use `127.0.0.1` when the app runs on the same computer. Every block is marked untested here: confirm it against your version of the app. For Home Assistant over MQTT, turn it on in **Launch, Advanced settings**. It is off until you do. It publishes the numbers Control already shows to a broker on your network.

**Command line.**

```
./run-server.sh -m model.gguf
curl -s http://127.0.0.1:8080/health
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"hello"}]}'
```

- The server's own status endpoints are `/health`, `/props`, `/slots` and `/metrics`.
- `--api-key KEY` adds a password to the port. With no key, anyone who can reach the port can use it.
- `--host 0.0.0.0` listens beyond this computer. Use it only on a network you trust.

**Turn it off.** Stop the server. Remove the app's config block. Turn off Home Assistant in Settings.

## Plugins and coins

**What it does.** The Store is donation-based. Nobody has to donate to use PXA. Control and the free model files stay free. A donation on Ko-fi becomes supporter coins. Coins unlock supporter rewards and plugins. Plugins are made by the PXA team from what people ask for on Discord.

**In Control.**

1. Open **Store**. The top panel is **PXA Coins**. Press **Get a wallet** (free; our site, Discord or e-mail give you a code), then **Connect this computer**. Put the wallet ID in the Ko-fi message, and the donation becomes coins. If you got a code for a donation, enter it with **Ko-fi code**.
2. **Redeem** lists supporter rewards. Press the button on a locked one, confirm, and it is unlocked.
3. Open **Plugins**. A free plugin says **Get it free**. A locked one you can unlock says **Unlock for** and the coin amount.
4. **Download & install** fetches the package. It stays off until you press **Turn on**. **Turn off** stops it.
5. Every plugin says what it can reach before you turn it on. **Request a plugin** opens the PXA Network Discord.

**Command line.** None. Plugins and coins are managed in Control.

**Turn it off.** **Turn off** on the plugin card. Unlocked rewards keep working.

## Benchmarks

**What it does.** Shows decode and prefill speed history per server and runs a benchmark of your rig. It sends nothing unless you press the button and read the text first.

**In Control.** Open **Benchmarks**.

1. Pick the server and a range (1 h, 24 h or 7 d).
2. To measure: set warm-up seconds and reps, then press **Run benchmark**. Prose, edit and long prompts are used. The result also shows the speed of a long answer (512 tokens).
3. History lists runs with the model, cards, MTP, split and KV choices.
4. After a run, **Share this result** asks the public board about your setup. The button stays until the result is sent, and it takes every result, a record or not. Nothing is sent until you press **Submit to the board**. **Not now** skips it.

**Command line.** A command-line bench tool is in the package (it takes the same `-sm`, `-ngl`, `-fa`, `-b`, `-ub` flags). A no-drafting run: `./run-server.sh -m model.gguf -ngl 99 -c 8192 -fa on --spec-type none`.

**Turn it off.** Do not press **Submit to the board**. Usage stats off: `PXA_ANALYTICS=0` or the switch in Control.

## Chats that come back at once

**What it does.** When another chat took the place of a long one, PXA used to read the long one again. Now a finished chat waits in PC memory and goes on within a second or two. If you change an older message in a long chat with Muse or Gemma 4, PXA goes on from that place and does not read the whole chat again. On one P100 with a chat of 52,000 tokens this took about four minutes before and takes under two minutes now. When a program leaves the model's last long thought out of a chat of 52,000 tokens, one P100 took over four minutes to go on; now it takes about two seconds.

**In Control.** Nothing to switch on. Open a chat and write.

**Command line.** Nothing to set.

**Turn it off.** Start with `--cache-ram 0` (in Control: **Launch**, **Advanced settings**). Then nothing waits in PC memory, and a chat that lost its place is read again.

## Start sentence and self test

**What it does.** Before the model answers, the start says in one plain sentence whether the whole model lies on your card. A new model gets a short self test, once: a few questions with known answers and a look at the speed. The result tells you whether all is well on your PC.

**In Control.** Read the sentence under **Start**. The result of the self test shows when a new model has started.

**Command line.** The same sentence stands in the log.

**Turn it off.** In PXA Control: **Settings**, switch off **Check a new model once**. For a single start, put `PXA_PROVE=0` in front of the command.

## Hot model swap

**What it does.** One server holds several models. The first is on the cards. The others are kept ready, and the `model` field of a request switches between them.

**In Control.** **Launch**, **Advanced settings**, **Also keep loaded**. It shows only when every selected card reports CUDA virtual memory (V100 and newer). The Servers page shows which model is on the cards and which are parked.

**Command line.**

```
./pxa --gpus 0 --model first.gguf --hot-model second=/models/second.gguf --hot-model third=/models/third.gguf --yes
```

Repeat `--hot-model NAME=PATH` for each extra file. Qwen-family models are supported. Sliding-window models (including Gemma 4) and Pascal cards are refused.

**Turn it off.** Leave **Also keep loaded** empty, or leave out `--hot-model`. For a card that cannot swap, run one server per model through a proxy; `./pxa-launch --explain` prints the exact command for each model.

## Multi-card split

**What it does.** Spreads one model over several cards. Layer split is the default for most sets. Two Tesla P100 get the fast engine for two cards, and with PXA Hydra two Tesla V100 too.

**In Control.** **Launch**, tick the cards, pick the model. **Advanced settings** has **Split mode**: **auto**, **layer** or **tensor**. Auto uses the measured pick.

| Cards | What the engine does |
|---|---|
| 1 card | Everything runs. Large mixture-of-experts models use the expert cache and system RAM. PXA Hydra (95B, 25.2 GB) on one 16 GB card: the parts your text needs most move onto the card while you chat. It needs about 24 GB of free PC memory and holds chats of 65,536 tokens. |
| 2 Tesla P100 (Linux and Docker) | Qwen4 35B, PXA Hydra and Mistral 5 Nano 95B run on both cards together by themselves. Qwen4 35B, 12.95 GB file, writes everyday text at about 240 tokens a second. This is the 12.95 GB file called `16GB-card-best-quality-needs-6.0`, the fastest one on two P100; the 18.59 GB file for two cards and the one-card files with `needs-6.0.1` in the name use both cards together too. PXA Hydra writes about 130 tokens a second, about 137 when it changes a file that stands in the chat, and reads about 910; it needs a PC with 32 GB of memory or more, is for one chat at a time, up to 65,536 tokens. A chat that outgrows that window goes on by itself with 262,144 tokens, on one of the two cards. That change is one wait of about two and a half minutes and needs about 24 GB of free PC memory. Behind it PXA Hydra keeps drafting, but writes slower than on both cards. On two P100, PXA 6.1 writes about 100 tokens a second with Mistral 5 Nano 95B (code about 126) and reads about 1,160. Mistral 5 Nano files by other makers need a PC with 48 GB of memory or more for that, and get the setting from our server at the start; without internet set **Two cards, fast engine** to **On** (**Launch**, **Advanced settings**), or put `PXA_SW_PAIR_ENGINE=1` in front of the start command. |
| 3 Tesla P100 | Mistral 5 Nano 95B, tried, layer split. |
| 2 Tesla V100 (Linux and Docker) | PXA Hydra runs on both cards together by itself. It writes about 144 tokens a second and reads about 1,840, with the same limits as on two P100: both cards free and able to read each other's memory, a PC with 32 GB of memory or more, one chat at a time, up to 65,536 tokens. A longer chat goes on by itself on one card, as with two P100. With `--np 2` or `PXA_SW_PAIR_ENGINE=0` it takes layer split with a window of 131,072 tokens. Qwen4 35B (our files of 10.00, 12.95 and 18.59 GB) and PXA Zoom Mini run on both cards together by themselves too: everyday text at about 265 tokens a second. Other files bigger than one card: layer split. |
| 2 V100 (Windows) | Layer split for files bigger than one card, PXA Hydra too. |
| Other sets (a P100 with a V100, four or more cards, a PCIe link narrower than x4) | Layer split. Not measured. |

**Command line.**

```
./pxa --gpus 0,1 --model model.gguf --yes
./run-server.sh -m model.gguf -sm layer
./run-server.sh -m model.gguf -sm tensor
```

Name the cards by number, or by UUID (`GPU-...`) in a container. A flag you type wins, and the log tells you if your pick was measured slower.

**Turn it off.** Use one card with `--gpus 0`, or force `-sm layer`.

## RTX engine

**What it does.** One RTX card with 8 GB or more can run a usual GGUF of Qwen4 35B on the RTX engine. PXA fetches a small add-on (about 350 MB) by itself at the first start on an RTX card, once. On one RTX 3080 Ti (12 GB), Windows 11, 64 GB of PC memory, an NVMe SSD, Unsloth's Qwen4-35B-A3B-UD-IQ2_XS writes about 200 tokens a second (measured with 6.0.1). It reads 1,340 tokens a second at a text of 3,000 tokens, about 2,800 at 10,000, 3,200 at 22,000 and 3,600 at 32,000. It is ready 32 to 45 seconds after the start. The download is 24.5 GB, and about 13 GB of it is the model. For this file the PC needs about 16 GB of free memory. With less, the usual engine runs and the start says why. PXQS and PXQN files (PXA Zoom Mini too), other models, pictures, two cards and long memory switched On stay on the usual engine. **The RTX engine is for the Linux and Windows programs; in Docker the usual engine runs.**

**In Control.** Open **Launch**, then **Advanced settings**. The switch is **RTX engine**. It can be **Automatic** or **Off**. If the RTX engine stops, the usual engine takes over and the start says why.

**What we did not try.** Any other RTX card, a Linux PC of its own with an RTX card, or a PC with little memory (16 or 24 GB). RTX 50 cards are not supported yet.

**Turn it off.** **Launch**, **Advanced settings**, **RTX engine**: **Off**. The page for it is [RTX.md](RTX.md).
