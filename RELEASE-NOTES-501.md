# PXA 5.0.1

PXA 5.0.1 is the first update to PXA 5.0: faster replies on more cards, and fixes for what members reported after 5.0. Linux, Windows and Docker update together.

![Let our numbers speak for themselves. PXA 5.0.1, default settings unless marked](https://raw.githubusercontent.com/poisonxa16/pxa/v5.0.1/docs/img/pxa-501-speed.png)

Let our numbers speak for themselves. PXA 5.0.1, default settings unless marked: steady-state generation speed, Qwen4 35B-A3B PXA quant, Mem Boost off. Numbers and method: [measurements/5.0.1.md](https://github.com/poisonxa16/pxa/blob/v5.0.1/measurements/5.0.1.md).

## What's new
- **Tesla V100.** Faster replies by default on V100 16 GB and 32 GB cards.
- **RTX 3080 Ti.** Faster replies by default.
- **Long chats.** On Tesla P100 and V100, replies stay fast as a conversation grows.
- **Tested settings arrive by themselves.** The model launcher in PXA Control picks tested settings for each card from PXA's settings updates, so new tested settings reach you without a new app.

## Fixed
- Windows: unzip the engine zip next to pxa-control-win64.exe and Control finds it by itself. No renaming.
- Windows: uninstalling no longer leaves an empty PXA folder in Program Files.
- Linux: speed packs install when you run PXA straight from the unpacked tarball.
- If the update settings file is damaged, speed updates no longer switch to automatic on their own.
- The GPU self-check tests the card PXA is using.
- The web chat page opens in dark mode. A theme you pick is kept.

## Downloads
- Linux x86_64: `pxa-v5.0.1-linux-x86_64-cuda12.8-sm60_61_70_75_80_86_89.tar.gz`. Needs glibc 2.35 or newer (Ubuntu 22.04 and newer).
- Windows: download PXA Control (pxa-control-win64.exe) and the engine zip (pxa-engine-win64-cuda12.zip). Unzip the engine zip next to pxa-control-win64.exe and Control finds it by itself.
- Docker: `ghcr.io/poisonxa16/pxa:v5.0.1`. Pick the card with `NVIDIA_VISIBLE_DEVICES=GPU-<uuid>`.
- Each file has a checksum next to it. NVIDIA driver 570 or newer.
- Install guide: https://pxa.pxanetwork.com/docs/install/

## Updating
- Linux, from 5.0.0 or 4.x: Control offers the update; accept it and restart.
- Linux, without Control: run `pxa-update apply-file <tarball>`, or use the one-line installer from the release page.
- Windows, from 5.0.0: close Control, download both files again and unzip the engine zip next to the new pxa-control-win64.exe. Your models and settings stay. You can delete the old engine folder afterwards.
- Docker: pull `ghcr.io/poisonxa16/pxa:v5.0.1`.

## Notes
- Mem Boost runs on Linux: GeForce and Quadro cards on standard installs, plus P100, V100 and GV100.
- Tesla P100: the P100 number in the graph uses a 12K context and batch 512. To run the same, start the model with `pxa-launch --model <model.gguf> --gpus 0 -c 12288 --ub 512`.
  - `--ub 512` gives faster replies, but long prompts are read more slowly with it.

## Known issues
- Mem Boost on a bare-metal Unraid install stays at stock in 5.0.1; the fix comes in the next update. The Docker image is not affected.

## Licence
The PXA programs in the release packages are compiled binaries under the PXA binary licence (LICENSE-PXA-BINARY.md). Third-party licence notices are in NOTICE.md.

## Help
Questions and bug reports: the support desk on Discord, https://discord.pxanetwork.com
