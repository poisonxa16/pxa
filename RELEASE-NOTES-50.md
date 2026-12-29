# PXA 5.0

PXA 5.0 is a new start: a new engine build, PXA Control for three systems, memory boost on more cards, and a new website and GitHub page.

PXA Control runs on Linux and Windows, downloads a model in one click, and picks the best settings for your card. Speed updates arrive over the air, on by default: new speed packs install by themselves the next time the engine starts. Windows gets this in its next update. Chat in Control and on your phone, or use the OpenAI-compatible port. It runs on older cards: Tesla P100, Tesla V100, GTX 1080 Ti and newer.

Let our numbers speak for themselves. Run the benchmark in PXA Control (Benchmarks > Run benchmark), open Share your rig's speed, and post the image or the copied text in our benchmarks channel on [Discord](https://discord.pxanetwork.com), from the Discord account you linked in Control (Store > Link Discord). You get the Benchmarker role and our supporter models, once per Discord account and once per computer.

## What's new
- **Engine.** The newest engine build, tuned for Tesla P100 and Tesla V100, and also built for GTX 10-series and RTX 30-series cards. Serves models through an OpenAI-style API on your own machine.
- **PXA Control.** One app for chat, launching models, benchmarks, Repair, memory boost and plugins. For Linux and Windows. Engine updates arrive in Control.
- **Memory boost** (supporter reward). Faster memory-heavy runs on P100, V100 and GV100, and it also works on GeForce and Quadro cards. It tests each card on its own, watches for errors the whole time, goes back to safe settings on one, and returns the card to stock on exit. Off until you turn it on in Control.
- **PXA Enhance.** Picks tested settings for your card and model when the server starts.
- **PXQN quants.** Smaller model files at the same quality class, made with the encoder in Control (supporter reward). Classic PXQ quants stay free.
- **Repair.** Finds and helps fix an unstable card. Free.

## Fixed since the 5.0 test builds
- Mem Boost works on GeForce and Quadro cards on normal Linux installs.
- Mem Boost results sync again, and it re-links itself after an update.
- Heat limits follow each card's own limits.
- Loop models on two cards pick a working card split on their own, in the engine and in Control's model launcher.
- 16 GB cards: some large models no longer spill into system RAM.

## Downloads
- Linux x86_64: `pxa-v5.0.0-linux-x86_64-cuda12.8-sm60_61_70_75_80_86_89.tar.gz`. Needs glibc 2.35 or newer (Ubuntu 22.04 and newer).
- Windows: download PXA Control (pxa-control-win64.exe) and the engine zip (pxa-engine-win64-cuda12.zip) from the release page. The zip unpacks to a folder named pxa-engine-win64-cuda12. Rename it to engine, next to pxa-control-win64.exe (so llama-server.exe is in engine\bin).
- Docker: `ghcr.io/poisonxa16/pxa:v5.0.0`. Pick the card with `NVIDIA_VISIBLE_DEVICES=GPU-<uuid>`.
- Each file has a checksum next to it. NVIDIA driver 570 or newer.

## Updating
- From 4.x: Control offers the update; accept it and restart. If the Mem Boost card then shows Re-link, press it once.
- From 4.0.3: its built-in updater cannot download from GitHub. Run `pxa-update apply-file <tarball>`, or use the one-line installer from the release page.

## Notes
- Mem Boost in 5.0 runs on Linux: GeForce and Quadro cards on standard installs (systemd), plus P100, V100 and GV100. Windows follows.

## Supporter rewards
The store is donation-based: nobody has to donate to use PXA. Donations come back as coins, and you use coins for supporter rewards such as memory boost and the PXQN encoder.

## Licence
The PXA programs in the release packages are compiled binaries under the PXA binary licence (LICENSE-PXA-BINARY.md). Third-party licence notices are in NOTICE.md inside every download.

## Help
Questions and bug reports: the support desk on Discord.

