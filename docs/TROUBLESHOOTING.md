# PXA 6.3 troubleshooting

## Start here
1. Control's Start button says why it refuses, and the plan names every decision it made. Read that line first.
2. Run `nvidia-smi`. If it does not list your card, fix the driver before anything else. Minimum driver: 570.
3. Still stuck: post in the support desk on Discord. Say the version, card, model file and command.

## Out of memory
- The model file plus the context cache must fit in card memory. Lower the context size, or use a smaller file or a smaller quant.
- Models with many experts can keep part of the model in system RAM; that is slower but fits. Check you have free system RAM.
- A smaller `-ub` lowers peak card memory on long prompts and vision models.
- On a smaller card with a large model, let PXA place the experts itself: pass no manual tensor overrides.
- Two cards of different sizes: the launcher splits by each card's free room. Loop models on two cards pick a working split on their own.
- If you still see an out-of-memory crash, report it with the command.

## The model will not load
- "Unknown quant type": the file uses a type this build does not know. The message names the tensor and the type. Q2_0, TQ1_0 and TQ2_0 load; NVFP4 is refused. Use another quant of the same model, or convert from the original weights.
- Wrong or too-new model version: the bundled converter says plainly if a version is not supported yet.
- Asked for MTP on a file with no draft head: the message says what to do. Use a file that has the draft head, or run without MTP.
- Model not listed in Control: names in capitals (`.GGUF`) are found; check the model folder setting.
- Vision model starts with no images: pass `--mmproj <projector file>` or place the projector next to the model.
- Card older than Pascal: refused with a clear message.

## A long chat ends at 65,536 tokens
- In 6.0.1 a long chat started from PXA Control on one 16 GB card goes on in long memory. Before, it ended at 65,536 tokens on a P100, and on a V100 the model forgot the beginning.
- With the picture part loaded, a chat with Qwen4 35B still holds up to 65,536 tokens on a 16 GB card. For longer chats start without the picture part.

## Slow first run
- A big model loading from a slow disk can take a while. Control shows data read, rate and time left; a busy first load is not stuck.
- A model download that breaks off goes on where it stopped, in Control and in the encoder.
- On P100 and V100 the first Mem Boost start on a card checks it, which takes a while. That is expected, and in Docker the health check shows unhealthy until it finishes. You can cancel and the card keeps the last safe result.
- Other heavy work on the CPU can slow some multi-card setups.

With the model on a slow disk the first minutes after a start can be much slower: the program already answers while the word table is still being read into PC memory. Give it a few minutes, or put the model on an SSD.

## Mem Boost says it cannot run
Control names the reason:
- Service not installed: install the Mem Boost helper from the Mem Boost tab in Control.
- Re-link shown on the Mem Boost card after an update: press it once. If it says the build is not registered, follow the line it shows.
- Card not supported yet: it can run as Experimental (Tune tab).
- Running in a container: needs privileged mode (Unraid: Privileged ON) and the card named by uuid.
- A card that goes back to safe settings: normal. Tell us the card and how often.
- Turn it off and the card is at stock.
- On GeForce cards a level the card already has keeps working. Looking for a new level is switched off for now and comes back with an update.

## Linux specifics
- Check the package: `sha256sum -c <file>.sha256`. Unpack into a new folder.
- `version GLIBC_x.y not found` at start: the system is older than glibc 2.35. Ubuntu 22.04 and newer, Debian 12, Fedora 36 and RHEL, Rocky or Alma Linux 10 are fine. RHEL, Rocky and Alma Linux 9 have 2.34: use the Docker image there.
- Updates: `~/.local/share/pxa/current/bin/pxa-update apply`, or accept the update in Control. Both stage in the install folder and roll back if it fails. Going back on Linux: **Go back to 6.2.0** (or 5.1.0, if you updated from it) in the Update window, or `~/.local/share/pxa/current/bin/pxa-update rollback`.
- Containers or LXC that pass the driver through without the `nvidia-smi` program: `pxa-launch` finds the GPUs without it.
- Settings you set in your own shell or service win over the launcher's choice, and the log says which of yours was kept. If an old guide told you to set an environment variable for speed, unset it.
- Docker: use `--runtime=nvidia` and `NVIDIA_VISIBLE_DEVICES=GPU-<uuid>`. The API answers on port 8080.

## Output looks different between runs
- Several requests in flight at once can give slightly different text for the same prompt. One request at a time repeats exactly.
- From 6.1 on, an answer that begins to repeat itself is now often led out of the circle, so it still comes to an end. If a file still repeats, a repeat penalty or DRY sampling helps.

## The RTX engine does not start
The page for it is [RTX.md](RTX.md).
- It needs one RTX card with 8 GB or more and a usual GGUF of Qwen4 35B, and about 16 GB of free PC memory for the file we measured. PXQS, PXQN, PXA Zoom Mini, pictures, two cards and long memory switched On stay on the usual engine, and that is fine.
- A PC with 16 GB of memory often has too little free memory. The usual engine runs then, and the start says why.
- If it still will not start, open **Launch**, **Advanced settings**, set **RTX engine** to **Off**, and start again.

## Windows: the start says a port is taken
- From 6.1 on, a port that is already in use is named before the start. Close the program that uses it, or pick another port in Launch.
- **Restart does nothing (6.0.1 and 6.1.0):** Settings > Restart and `pxa restart` say "No PXA Control program was found". Nothing is lost. Close PXA Control and start `pxa` again. 6.2 repairs it.

## Sharing and privacy
Turn it off with the anonymous run-stats sharing switch in the Control footer, or "Share anonymous card stats" in the memory boost panel. If you saved "off" earlier it stays off.

## Still stuck
Post in the support desk on Discord. Include: version, card(s) and count, driver version, model file, command, and the log lines around the error. Never paste your supporter key or tokens.

