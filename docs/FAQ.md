# PXA 5.0 FAQ

**1. Which cards does PXA run on?**
Pascal and newer NVIDIA cards: P100, V100, GTX 10-series, RTX cards and the pro cards. Cards older than Pascal are not supported.

**2. Do I need a certain driver?**
A current NVIDIA driver. Minimum: 570.

**3. Does it run on Windows or Mac?**
PXA 5.0 runs on Linux, Windows and Docker, and PXA Control comes with it. On Windows, download PXA Control (pxa-control-win64.exe) and the engine zip (pxa-engine-win64-cuda12.zip) from the release page. The zip unpacks to a folder named pxa-engine-win64-cuda12. Rename it to engine, next to pxa-control-win64.exe (so llama-server.exe is in engine\bin). There is no Mac build.

**4. Which models can I run?**
The models we publish are listed in MODELS.md in the package. Standard GGUF files also load.

**5. What are PXQ and PXQN files?**
Our own quant files, made for the cards we support. The free PXQ4 files are free for everyone. PXQN files are the supporter-made kind (question 13).

**6. Which quant types load?**
Standard types plus the newer Q2_0, TQ1_0 and TQ2_0. NVFP4 is refused with a clear message. A file with a type this build does not know is refused at load, with one plain sentence naming the tensor and the type.

**7. How does it compare with mainline llama.cpp?**
Mainline cannot load PXQ or PXQN files, so comparisons use a standard file of the same model on its side. Measured runs and how we make them are on the Measurements page of the site and in the repo (docs/HOW-WE-MEASURE.md).

**8. Do I have to donate?**
No. The engine is free and runs the same without donating. The store is donation-based: a donation becomes coins, and coins are used for supporter rewards and extras.

**9. How do donations and coins work?**
Donate from the Support page of the website. Paste the code from the donation email into Store, Wallet in Control, and it becomes Store coins. Coins go toward supporter rewards such as Mem Boost, making your own PXQN files and supporter plugins. A PXQN encode takes its coins only when it completes.

**10. What is Mem Boost? Is it safe?**
Faster memory-heavy runs on P100/V100/GV100, and it also works on GeForce and Quadro cards. It tests each card on its own, watches for errors the whole time, goes back to safe settings on one, and returns the card to stock on exit. It is off until you turn it on. Memory boost is a Valued supporter reward. See MEMBOOST.md.

**11. Where does Mem Boost run?**
On Linux it works on standard installs (systemd), GeForce and Quadro cards included.

**12. Does PXA collect my data? How do I opt out?**
PXA shares anonymous card stats by default, with one notice the first time, to tune defaults: a random install id, card type and count, rounded memory size, the model, the settings used and the speeds measured. No serial numbers, no IP addresses, no personal data, and never your prompts or answers. To opt out, use the anonymous run-stats sharing switch in the Control footer, or "Share anonymous card stats" in the memory boost panel. With them off, nothing is sent.

**13. Can I make my own PXQN files?**
Yes, as a supporter reward, with Store coins (question 9). The converter checks first whether a model version can be converted, and tells us if it cannot.

**14. Does the output change with Mem Boost on?**
No. Output should be the same with it on or off. If it is not, tell us.

**15. Can I use vision models?**
Yes, on the models that support it. Pass the projector with `--mmproj`, or let the launcher find a matching file next to the model.

**16. Can I run more than one card?**
Yes. The split is chosen for your cards by default, including loop models on two cards. Name cards by uuid in Docker (`NVIDIA_VISIBLE_DEVICES=GPU-<uuid>`).

**17. Can I free the card when the server is idle?**
Only with hot swap (`--hot-model`), on cards that support it. It is not available on Pascal cards (P100, GTX 10-series).

**18. How do I update, and can I go back?**
Control checks for new builds when it opens. Downloads resume after a dropped connection. On 4.0.3 you update with `pxa-update apply-file <tarball>`. On 4.x, accept the update in Control and restart it. If the Mem Boost card shows Re-link after an update, press it once.

**19. Where do I report a bug?**
Post in the support desk on Discord. Say the version, the card, the model file and the command. For a Mem Boost problem, say which card and how many.

**20. Where do I see how other rigs do?**
The live leaderboard: https://benchmarks.pxanetwork.com. Control's Benchmarks tab can turn one of your runs into a shareable image.

**21. Can I run it on a cluster?**
Yes: load the module from the package's modulefiles folder; it sets the paths and leaves the GPU choice to the scheduler. Module name: `pxa/5.0.1`.

