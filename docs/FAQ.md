# PXA 6.0.0 FAQ

**1. Which cards does PXA run on?**
NVIDIA cards from Pascal up to the RTX 40 series: Tesla P100 and V100, GTX 10 and 16 series, RTX 20, 30 and 40 series, and the pro cards of those generations. Cards older than Pascal and the RTX 50 series are not supported in 6.0. We test on P100, V100, GTX 1080 Ti and RTX 3080 Ti.

**2. Do I need a certain driver?**
A current NVIDIA driver. Minimum: 570.

**3. Does it run on Windows?**
PXA 6.0.0 runs on Linux, Windows and Docker, and PXA Control comes with it. On Windows, download PXA Control (pxa-control-win64.exe) and the engine zip (pxa-engine-win64-cuda12.zip) from the release page. The zip unpacks to a folder named pxa-engine-win64-cuda12. Rename it to engine, next to pxa-control-win64.exe (so llama-server.exe is in engine\bin). Windows was tried on Windows 11.

**4. Which models can I run?**
The models we publish are listed in MODELS.md in the package. Standard GGUF files also load.

**5. What are PXQ, PXQN and PXQS files?**
Our own quant files, made for the cards we support. The free PXQ4 files are free for everyone. PXQN files are the supporter-made kind (question 13); PXQN files keep working in 6.0. PXQS is the new format of 6.0. It is free to download, for Qwen4 35B for now, and needs 6.0.

**6. Which quant types load?**
Standard types plus the newer Q2_0, TQ1_0 and TQ2_0. NVFP4 is refused with a clear message. A file with a type this build does not know is refused at load, with one plain sentence naming the tensor and the type.

**7. How does it compare with mainline llama.cpp?**
Mainline cannot load PXQ or PXQN files, so comparisons use a standard file of the same model on its side. Measured runs and how we make them are on the Measurements page of the site and in the repo (docs/HOW-WE-MEASURE.md).

**8. Do I have to donate?**
No. The engine is free and runs the same without donating. The store is donation-based: a donation becomes coins, and coins are used for supporter rewards and extras.

**9. How do donations and coins work?**
Donate from the Support page of the website. Get your free wallet first: in PXA Control open **Store** and press **Get a wallet** (our site, Discord or e-mail give you a code), then **Connect this computer**. Put the wallet ID in the Ko-fi message, and the donation becomes coins. If you got a code for a donation, enter it in **Store**, **Ko-fi code**. Coins go toward supporter rewards such as Mem Boost, making your own PXQN files and supporter plugins. A PXQN encode takes its coins only when it completes.

**10. What is Mem Boost? Is it safe?**
Faster memory-heavy runs on P100/V100/GV100. It watches for errors the whole time, goes back to safe settings on one, and returns the card to stock on exit. It is off until you turn it on. Memory boost is a supporter reward. On GeForce cards a level the card already has keeps working. Looking for a new level is switched off in 6.0 and comes back with an update. See MEMBOOST.md.

**11. Where does Mem Boost run?**
On Linux it works on standard installs (systemd). In Docker the container must run privileged. On GeForce cards a level the card already has keeps working. Looking for a new level is switched off in 6.0 and comes back with an update.

**12. Does PXA collect my data? How do I opt out?**
PXA shares anonymous card stats by default, with one notice the first time, to tune defaults: a random install id, card type and count, rounded memory size, the model, the settings used and the speeds measured. No serial numbers, no IP addresses, no personal data, and never your prompts or answers. To opt out, use the anonymous run-stats sharing switch in the Control footer, or "Share anonymous card stats" in the memory boost panel. With them off, nothing is sent.

**13. Can I make my own PXQN files?**
Yes, as a supporter reward, with Store coins (question 9). The converter checks first whether a model version can be converted, and tells us if it cannot.

**14. Does the output change with Mem Boost on?**
No. Output should be the same with it on or off. If it is not, tell us.

**15. Can I use vision models?**
Yes, on the models that support it. Pass the projector with `--mmproj`, or let the launcher find a matching file next to the model.

**16. Can I run more than one card?**
Yes. With two Tesla P100 on Linux or Docker, Qwen4 35B and Mistral 5 Nano 95B run on both cards together by themselves. Mistral needs a PC with 48 GB of memory or more for that, and it gets the setting from our server at the start; without internet set **Two cards, fast engine** to **On** (**Launch**, **Advanced settings**). With other card sets the split is chosen for your cards by default. Name cards by uuid in Docker (`NVIDIA_VISIBLE_DEVICES=GPU-<uuid>`).

**17. Can I free the card when the server is idle?**
Yes. One button in Control clears the model off the card. It works for one card; with two P100 working together the button is not offered. Your chats are kept, and the next message brings the model back.

**18. How do I update, and can I go back?**
Control checks for new builds when it opens. Downloads resume after a dropped connection.

- **Linux:** the Update window in Control, or `~/.local/share/pxa/current/bin/pxa-update apply`.
- **Windows:** close Control, download `install-pxa.ps1` fresh from the release page and run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1` in the download folder.
- **Docker:** see docs/INSTALL.md. Copy your settings first.

Going back to 5.1.0 (settings, chats and models stay): on Linux, if you updated from 5.1.0, **Go back to 5.1.0** in the Update window or `~/.local/share/pxa/current/bin/pxa-update rollback`. On Windows, close Control and run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1 -Version v5.1.0`. In Docker, stop the new container and start your old one. Mem Boost is off after an update? Open **Mem Boost**, press **Re-link** once and start your model again.

**19. Where do I report a bug?**
Post in the support desk on Discord. Say the version, the card, the model file and the command. For a Mem Boost problem, say which card and how many.

**20. Where do I see how other rigs do?**
The live leaderboard: https://benchmarks.pxanetwork.com. Control's Benchmarks tab can turn one of your runs into a shareable image.

**21. Can I run it on a cluster?**
Yes: load the module from the package's modulefiles folder; it sets the paths and leaves the GPU choice to the scheduler. Module name: `pxa/6.0.0`.

