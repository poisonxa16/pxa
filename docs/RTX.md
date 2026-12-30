# The RTX engine

PXA 6.2 can run a usual GGUF file of Qwen4 35B on one RTX card with the RTX engine. This page says which PC we measured, which file, how much PC memory it needs, what stays on the usual engine and what we did not try.

**The RTX engine is for the Linux and Windows programs; in Docker the usual engine runs.**

## What it is

The RTX engine is a small add-on of about 350 MB. PXA fetches it by itself at the first start on an RTX card, once, so the PC needs internet then. You do not install anything by hand. The first start also prepares the model once, which takes a little longer. Later starts are faster.

## Which cards

One RTX card with 8 GB or more: RTX 20, 30 and 40 series. It must be the only card in the start. GTX 10 and 16, Tesla P100 and Tesla V100 stay on the usual engine, as before. RTX 50 cards are not supported yet.

## Which model files

A usual GGUF file of Qwen4 35B. The file we measured is Unsloth's Qwen4-35B-A3B-UD-IQ2_XS. It is 24.5 GB to download; about 13 GB of it is the model.

These stay on the usual engine, as before:

- PXQS and PXQN files, and PXA Zoom Mini
- other models
- pictures
- two cards
- long memory switched On

Our own files are fast on the usual engine too. On the same PC our normal 10 GB file of Qwen4 35B writes about 170 tokens a second and reads up to 1,900, and PXA Zoom Mini writes about 150 and reads about 900. In the first minutes after a start reading is slower, until the word table has come from the SSD into PC memory. For these files PXA picks a chat length of 32,768 tokens on this card.

## How much PC memory

It is free PC memory that counts, not the size of the card. For the file we measured, the PC needs about 16 GB of free memory. The bigger 4 bit file from Unsloth (about 25 GB) needs about 25 GB free. With less free memory, the usual engine runs and the start says why.

A PC with 16 GB of memory often has less than 16 GB free, because the system and other programs use some. On such a PC the usual engine may run instead.

## The switch

In PXA Control, open **Launch**, then **Advanced settings**. The switch is **RTX engine**. It can be **Automatic** or **Off**. Off uses the usual engine. If the RTX engine stops, the usual engine takes over, and the start says why.

## Numbers

One RTX 3080 Ti with 12 GB, Windows 11, 64 GB of PC memory, an NVMe SSD, Unsloth's Qwen4-35B-A3B-UD-IQ2_XS, PXA's plain start.

- Writing: about 200 tokens a second (RTX 3080 Ti, Windows, measured with 6.0.1).
- Reading, in tokens a second: 1,340 at a text of 3,000 tokens, about 2,800 at 10,000, 3,200 at 22,000 and 3,600 at 32,000.
- The model is ready 32 to 45 seconds after the start.
- A run of 90 minutes without a stop: 2,030 answers, and the engine did not stop once.
- A chat on the RTX engine holds up to 262,144 tokens. The longest we measured was about 32,000.
- Unsloth's bigger 4 bit file, UD-Q4_K_XL (36.2 GB to download): writing about 100 tokens a second, reading 1,300 to 3,300, ready 45 to 55 seconds after the start. It takes about 23 GB of PC memory while it runs.

These are the numbers of that one PC. Yours will differ.

## What we did not try

- any other RTX card
- a Linux PC of its own with an RTX card
- a PC with little memory (16 or 24 GB)

RTX 50 cards are not supported yet.

## When it does not start

1. Read the line under Start. It says why. The usual engine takes over.
2. Run `nvidia-smi`. If it does not list your card, fix the driver first.
3. The RTX engine needs one RTX card with 8 GB or more and a usual GGUF of Qwen4 35B. For anything else the usual engine runs, and that is fine.
4. Not enough free PC memory: close other programs and start again, or let the usual engine run.
5. The fetch of the add-on needs internet and about 350 MB of disk. Connect the PC, free the space, start again. Or set **RTX engine** to **Off**; the usual engine does not need the fetch.
6. The RTX engine stopped at the last start? The next start says so and runs the usual engine. To try the RTX engine again, start once more.
7. Still stuck: post in the support desk on Discord. Say the version, the card, the file name and the line Control showed. Never paste a key or a token.

## Licence

The RTX engine is a separate program. Licence notices of the open source parts are in the file NOTICE.md inside every download. Your model file keeps its own licence. One notice does not replace the other.
