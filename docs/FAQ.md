# PXA 6.3 FAQ

**1. Which cards does PXA run on?**
NVIDIA cards from Pascal up to the RTX 40 series: Tesla P100 and V100, GTX 10 and 16 series, RTX 20, 30 and 40 series, and the pro cards of those generations. Cards older than Pascal are not supported. RTX 50 cards are not supported yet. We test on P100, V100, GTX 1080 Ti and RTX 3080 Ti. One RTX card with 8 GB or more can run a usual GGUF of Qwen4 35B on the RTX engine. Speeds and what we did not try are in [RTX.md](RTX.md).

**2. Do I need a certain driver?**
A current NVIDIA driver. Minimum: 570.

**3. Does it run on Windows?**
PXA 6.3 runs on Linux, Windows and Docker, and PXA Control comes with it. On Windows, download `install-pxa.ps1` from the release page and run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1` in the download folder. It installs PXA Control and the engine. By hand it works too: put pxa-control-win64.exe and the unpacked pxa-engine-win64-cuda12.zip side by side and rename the unpacked folder to engine (so llama-server.exe is in engine\bin). Windows was tried on Windows 11. The RTX engine was measured on one RTX 3080 Ti there; the numbers are in [RTX.md](RTX.md).

**4. Which models can I run?**
The models we publish are listed in MODELS.md in the package. Standard GGUF files also load. On an RTX card, a usual GGUF of Qwen4 35B can use the RTX engine; PXQS, PXQN and PXA Zoom Mini stay on the usual engine (see [RTX.md](RTX.md)). PXA Hydra, a 95B model for agents and code, runs on one card with 24 GB or more, on two 16 GB cards, or on one 16 GB card with about 24 GB of free PC memory, and wants 6.2 (25.2 GB to download): https://huggingface.co/poisonxa/PXA-Hydra-95B-PXQS. PXA Kraken, a Muse model for code and agent work, runs on one card with 11 GB or more and needs 6.1 (10.95 GB to download): https://huggingface.co/poisonxa/PXA-Kraken-30B-PXQS. PXA Zoom Mini, a small model by PXA Labs made for code in English, runs on one card with 11 GB or more and needs 6.0.1 (22.2 GB to download): [PXA-Zoom-Mini-PXQS](https://huggingface.co/poisonxa/PXA-Zoom-Mini-PXQS).

**5. What are PXQ, PXQN and PXQS files?**
Our own quant files, made for the cards we support. The files we publish on Hugging Face are free to download. You can also make PXQ and PXQN files yourself, free (question 13); PXQN files keep working in 6.0. PXQS is the new format of 6.0. It is free to download, for Qwen4 35B for now, and needs 6.0. PXA Zoom Mini is a PXQS file and needs 6.0.1.

**6. Which quant types load?**
Standard types plus the newer Q2_0, TQ1_0 and TQ2_0. NVFP4 is refused with a clear message. A file with a type this build does not know is refused at load, with one plain sentence naming the tensor and the type.

**7. How does it compare with mainline llama.cpp?**
Mainline cannot load PXQ, PXQN or PXQS files, so comparisons use a standard file of the same model on its side. Measured runs and how we make them are on the Measurements page of the site and in the repo (docs/HOW-WE-MEASURE.md).

**8. Do I have to donate?**
No. The engine is free and runs the same without donating. The store is donation-based: a donation becomes coins, and coins are used for supporter rewards and extras.

**9. How do donations and coins work?**
Donate from the Support page of the website. Get your free wallet first: in PXA Control open **Store** and press **Get a wallet** (our site, Discord or e-mail give you a code), then **Connect this computer**. Put the wallet ID in the Ko-fi message, and the donation becomes coins. If you got a code for a donation, enter it in **Store**, **Ko-fi code**. Coins go toward supporter rewards such as Mem Boost and supporter plugins.

**10. What is Mem Boost? Is it safe?**
Faster memory-heavy runs on P100/V100/GV100. It watches for errors the whole time, goes back to safe settings on one, and returns the card to stock on exit. It is off until you turn it on. Memory boost is a supporter reward. On GeForce cards a level the card already has keeps working. Looking for a new level is switched off for now and comes back with an update. See MEMBOOST.md.

**11. Where does Mem Boost run?**
On Linux it works on standard installs (systemd). On Windows you switch it on in PXA Control, and Windows asks once for permission. In Docker the container must run privileged. On GeForce cards a level the card already has keeps working. Looking for a new level is switched off for now and comes back with an update.

**12. Does PXA collect my data? How do I opt out?**
PXA shares anonymous card stats by default, with one notice the first time, to tune defaults: a random install id, card type and count, rounded memory size, the model, the settings used and the speeds measured. No serial numbers, no IP addresses, no personal data, and never your prompts or answers. To opt out, use the anonymous run-stats sharing switch in the Control footer, or "Share anonymous card stats" in the memory boost panel. With them off, nothing is sent.

**13. Can I make my own PXQN files?**
Yes, and it is free, PXQ files too. Type `/encoder` in the PXA Network Discord: the bot sends you a key. Paste it on the **Encode** page in PXA Control, pick a model and a size, and press start. It runs on Linux, and on Windows inside WSL2, one job at a time. LFM2, LFM3 and Nemotron-H can be made in the PXQ sizes only, for now. The converter checks first whether a model version can be converted, and tells you if it cannot.

**14. Does the output change with Mem Boost on?**
No. Output should be the same with it on or off. If it is not, tell us.

**15. Can I use vision models?**
Yes, on the models that support it. Pass the projector with `--mmproj`, or let the launcher find a matching file next to the model.

**16. Can I run more than one card?**
Yes. With two Tesla P100 on Linux or Docker, Qwen4 35B, PXA Hydra and Mistral 5 Nano 95B run on both cards together by themselves when the container can see both cards (`GPUS=0,1` in `.env`, or `--gpus '"device=0,1"'`). PXA Hydra does the same on two Tesla V100, Qwen4 35B and PXA Zoom Mini too. Qwen4 35B on two P100: Both cards work together with the 12.95 GB file called `16GB-card-best-quality-needs-6.0` (the fastest), with the 18.59 GB file for two cards, and now also with the one-card files that have `needs-6.0.1` in the name. In PXA 6.2 those still start the usual, slower way. PXA Hydra needs both cards free and able to read each other's memory and a PC with 32 GB of memory or more, and it is for one chat at a time, up to 65,536 tokens. A chat that outgrows that window goes on by itself with 262,144 tokens, on one of the two cards. That change is one wait of about two and a half minutes and needs about 24 GB of free PC memory. Behind it PXA Hydra keeps drafting, but writes slower than on both cards. Mistral 5 Nano files by other makers need 48 GB or more, and get the setting from our server at the start; without internet set **Two cards, fast engine** to **On** (**Launch**, **Advanced settings**). With other card sets the split is chosen for your cards by default. Name cards by uuid in Docker (`NVIDIA_VISIBLE_DEVICES=GPU-<uuid>`). On two P100, PXA 6.1 writes about 100 tokens a second with Mistral 5 Nano 95B (code about 126) and reads about 1,160. PXA Hydra writes about 130 on two P100 and reads about 910; on two V100 it writes about 144 and reads about 1,840. With two chats at once (`--np 2`) it runs in layer split.

**17. Can I free the card when the server is idle?**
Yes. One button in Control clears the model off the card. It works for one card; with two cards working together the button is not offered. Your chats are kept, and the next message brings the model back. A saved chat with Muse Glimmer 1.5 or Gemma 4 opens and goes on where it was.

**18. How do I update, and can I go back?**
Control checks for new builds when it opens. A model download that breaks off goes on where it stopped, in Control and in the encoder.

- **Linux:** the Update window in Control, or `~/.local/share/pxa/current/bin/pxa-update apply`.
- **Windows:** close Control, download `install-pxa.ps1` fresh from the release page and run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1` in the download folder.
- **Docker:** see docs/INSTALL.md. Copy your settings first.

Going back to 6.2.0 (settings, chats and models stay): on Linux, **Go back to 6.2.0** in the Update window or `~/.local/share/pxa/current/bin/pxa-update rollback`. On Windows, close Control and run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1 -Version v6.2.0`. In Docker: `docker stop pxa-6`, then `docker start pxa-6-old` (never both at the same time). Compose users: set `PXA_VERSION=v6.2.0` in `.env` and run `docker compose up -d` (the container is named `pxa`, not `pxa-6`). All your models stay on your disk and open in 6.2.0. If you came from 5.1.0 and want it back, use 5.1.0 in the same steps (on Linux, **Go back to 5.1.0**). Mem Boost is off after an update? Open **Mem Boost**, press **Re-link** once and start your model again.

**19. Does Kraken read pictures?**
Yes. Put the picture file (`mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`, 2.06 GB) into the same folder as the model, or let the launcher find it. It takes about 2 GB on the card while pictures are in use.

**20. Which file for which card?**
PXA Kraken has one file for every card with 11 GB or more: `PXA-Kraken-30B-PXQS.gguf`, 10.95 GB. The drafting part is inside it, and PXA switches it on by itself when it fits. For Qwen4 35B, the table in the README ("Which model for me") says which file fits your card.

**21. Do I need to do anything after the update?**
No. Update as always and start your model. Your settings, chats and models stay. The new speeds and the self test come by themselves. If you use Mem Boost, press **Re-link** once, as after every update.

**22. Where do I report a bug?**
Post in the support desk on Discord. Say the version, the card, the model file and the command. For a Mem Boost problem, say which card and how many.

**23. Where do I see how other rigs do?**
The live leaderboard: https://benchmarks.pxanetwork.com. Control's Benchmarks tab can turn one of your runs into a shareable image.

**24. Can I run it on a cluster?**
Yes: load the module from the package's modulefiles folder; it sets the paths and leaves the GPU choice to the scheduler. Module name: `pxa/6.3.0`.

**25. I stop PXA on a Linux server, and nvidia-smi gets very slow or shows ERR!. What is that?**
On a headless server the NVIDIA driver switches the cards off when the last program that uses them ends, and wakes them again for every single `nvidia-smi`. Some servers with older Tesla cards get stuck there. Turn on the driver's persistence mode and the cards stay awake: `nvidia-smi -pm 1` until the next restart of the PC, `systemctl enable --now nvidia-persistenced` for good. With Proxmox, LXC or Docker do it on the host, not inside the container. If it still happens, send us the lines of `dmesg` with "Xid" or "NVRM" from the host.

**26. Why is the model slow right after the start?**
With the model on a slow disk the first minutes after a start can be much slower: the program already answers while the word table is still being read into PC memory. Give it a few minutes, or put the model on an SSD.
