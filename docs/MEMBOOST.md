# Mem Boost

Mem Boost gives faster memory-heavy runs on P100/V100/GV100. It watches for errors the whole time, goes back to safe settings on one, and returns the card to stock on exit. Memory boost is a supporter reward, and it is off until you turn it on. On GeForce cards a level the card already has keeps working. Looking for a new level is switched off in 6.0 and comes back with an update.

## Where it runs
- Linux: standard installs (systemd). On GeForce cards a level the card already has keeps working; looking for a new level is switched off in 6.0 and comes back with an update.
- Windows: GeForce and Quadro cards. P100, V100 and GV100 need Linux for it.
- In a container it needs extra permissions (below).
- Cards that are not proven yet show as Experimental in the Tune tab, and you start them yourself with one click.

## What it does for you
- Faster memory-heavy runs on the cards above.
- Output is the same with it on or off. If you see anything odd, turn it off and tell us.
- You do not pick a number. It works out what your own card can do.

## How it stays safe, in plain words
- On P100 and V100 it checks each card on its own, under real load.
- It watches the card for errors the whole time, long after it has settled.
- On an error it goes back to safe settings.
- If the program exits for any reason, the card returns to stock.
- If PXA cannot read the card's error status, it treats that as a problem and leaves the card at stock.
- Turn it off and the card is back at stock.
- If Mem Boost cannot run, Control tells you why right away and how to fix it.
- Heat limits follow each card's own limits.

## Turn it on and off
- Control: the Mem Boost tab.
- On P100 and V100 the first start on a card checks it, which can take a while. Control shows progress, and you can cancel at any time; the card keeps the last safe result.
- What it finds is kept across restarts, reboots and updates. On P100 and V100, "Calibrate again" in the Mem Boost tab checks again.

## After an update
- A new version lives in its own folder, and Mem Boost has to be linked to it once. The password window (on Windows the permission window) for that comes by itself one time.
- If you missed it, open **Mem Boost** in Control on that PC, press **Re-link**, confirm, and start your model again. Nothing you unlocked is lost, and your card choice stays.
- A Linux PC without a desktop, or Control opened from another computer? Run this once on the PC with the cards: `sudo ~/.local/share/pxa/current/bin/pxa-memboostd install --uid $(id -u)`
- In Docker nothing has to be linked. Update the way INSTALL.md says, so that your settings come along.

## Docker
Mem Boost needs the container to run privileged (Unraid: Privileged ON). Name the card by uuid: `--runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=GPU-<uuid>`. Supporter key in `/pxa-data/config`.

## Supporter reward wording
Memory boost is a supporter reward. The store is donation-based: nobody has to donate to use PXA, and without Mem Boost your card runs as normal. A donation becomes Store coins, and coins are used for supporter rewards.

## Sharing
Mem Boost shares anonymous results by default, with one notice the first time: a random install id, card type and count, rounded memory size, model name, the settings used and the speeds measured. No serial numbers, no personal data, never prompts or answers. Turn it off with "Share anonymous card stats" in the memory boost panel, or the anonymous run-stats sharing switch in the Control footer. With it off, nothing is sent.

## What we ask of testers
Run it on your own card with a normal workload for a few hours. Tell us the card, how many cards, whether a card reported errors or went back to safe settings and how often, and anything odd in output. Post it in the support desk on Discord.

## Known quirks
- Control shows the real state of a boosted card; other tools may not.
- If you saved sharing "off" earlier, it stays off. Turn it on in Control if you want to share.

