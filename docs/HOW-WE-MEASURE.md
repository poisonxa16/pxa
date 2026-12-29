# How we measure

Every speed in the tables on the release page is a mean. The runs behind it are in the `measurements/` folder, one file per version. The 6.0.0 file compares PXA 5.1.0 with PXA 6.0.0. The 6.0.1 file holds the tables of PXA Zoom Mini.

## What a measurement file holds
Date, card (model and memory size), model name, quant, PXA version, the prompts, the sampling settings, the number of starts, the mean in tokens per second and whether drafting was on. The PXQS table lists means of 48 texts and three starts.

## Rules
1. **Same machine, same prompts.** The 6.0.0 table is PXA 5.1.0 against PXA 6.0.0, one after the other on the same machine with the same model and prompts.
2. **Plain and with drafting.** Plain means no drafting. With drafting PXA guesses ahead and checks every word, which makes writing faster. Both are listed.
3. **Mean of N runs.** The run count is in the file. We report the mean, not a single peak run.
4. **Everyday settings.** From 6.0.0 or 6.0.1 on, replies are written with normal chat sampling (temperature 0.7), because that is how people chat. Older files used greedy decoding, so do not compare them with the 6.0.0 file.
5. **A row comes off if it stops holding.** A row a newer build no longer reproduces is removed, not reworded.
6. **Other engines are not named.** Only llama.cpp mainline is named; other engines we measure appear as "the fastest other engine we measured".
7. **Your numbers differ.** Speed depends on card, model file, quant, driver and settings. Post yours on the leaderboard.

## What we do not publish
Internal build identifiers, machine names and paths stay private.

## Reproduce a row
Download the release, load the model and quant named in the file, ask the prompts named there with the same sampling settings, and compare the mean. Differences of a few percent come from driver, thermals and settings.
