# How we measure

Every speed on this page and on the website has a run number ("run 23354"). Every run is listed in the `measurements/` folder, one file per version.

## What a measurement file holds
Run id, date, card (model and memory size), driver version, model name, quant, PXA version, prompt set, decoding settings (greedy), number of runs, the mean in tokens per second, whether drafting was on, and the llama.cpp mainline figure from the same machine and prompts where we hold one.

## Rules
1. **Same machine, same prompts.** PXA and llama.cpp mainline run back to back on one machine with the same model and prompts.
2. **Plain and with drafting.** Plain means a single model; drafting means a draft model speeds up generation. Both are listed.
3. **Mean of N runs.** The run count is in the file. We report the mean, not a single peak run.
4. **Greedy decoding** for repeatable output.
5. **A row comes off if it stops holding.** Every release re-checks each row; a row that no longer leads is removed, not reworded.
6. **Other engines are not named.** Only llama.cpp mainline is named; other engines we measure appear as "the fastest other engine we measured".
7. **Your numbers differ.** Speed depends on card, model file, quant, driver and settings. Post yours on the leaderboard.

## What we do not publish
Internal build identifiers, machine names and paths stay private. A run id maps to them in our own records, so a number can always be traced by us without exposing our setup.

## Reproduce a row
Download the release, load the model and quant named in the file, run the stated prompt set with greedy decoding, and compare the mean. Differences of a few percent come from driver, thermals and settings.
