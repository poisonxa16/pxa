<p align="center"><a href="https://github.com/poisonxa16/pxa/releases/latest"><img src="docs/img/pxa-63.webp" width="100%" alt="PXA Engine 6.3, with PXA Hydra. Big models. Old cards. Full speed. Free for your own NVIDIA card, on Linux, Windows and Docker. Tokens a second, everyday text: Qwen4 35B on two Tesla V100 265 (175 with 6.2) and 574 for short tasks (299 with 6.2), PXA Hydra on one Tesla V100 106 (62 with 6.2), on two Tesla V100 144 (130 with 6.2), Qwen4 35B on two Tesla P100 240 (169 with 6.2) and 502 for short tasks (368 with 6.2), PXA Hydra on one Tesla P100 102 (49 with 6.2), on two Tesla P100 130 (103 with 6.2), all on Linux and Docker. It solved 166 of 192 hard coding tasks and 71 of 72 agent jobs."></a></p>

# PXA

**One free program for almost everything you want to run on your own NVIDIA card.** Pick a model, press Start. It runs on your own PC, and your chats stay there.

- **Models:** Qwen4 35B, Muse Glimmer 1.5, Mistral 5 Nano 95B, Gemma 4, Inkling 2, the usual GGUF files, and our own PXA Hydra, PXA Kraken and PXA Zoom Mini. A model may be bigger than your card: the rest waits in PC memory.
- **Cards:** Tesla P100 and V100, GTX 10 series, RTX 20 to 40, one card or several. PXA finds the settings for your cards by itself and shows you why.
- **Long chats:** with Qwen4 35B on one 16 GB P100 or V100 a chat simply goes on when the card is full, up to a million tokens (Linux and Docker). Save a book or a project and open it again in seconds.
- **In one window:** chat in your browser, pictures, your own files, model downloads, ready settings for coding tools, an address in the OpenAI and the Anthropic form, and the encoder to make your own small files.
- **Linux, Windows and Docker.** New settings arrive without a new version, and one press takes you back.
- **Help** on [Discord](https://discord.pxanetwork.com) at any hour. A part of the help desk is automatic, and we read along.

**We're not always the fastest, but we're faster than most.** We measured that on our own cards with Qwen4 35B, on one P100, on two P100 and on one V100, every engine with its own file and its best settings. For one card and one model there can be an engine made for just that pair; with PXA you do not have to change the program for the next model.

**Your old card runs a 35B model at 81 to 190 tokens a second.** You read about 5 a second.

| **190** tokens a second | **Nearly 2 times** llama.cpp | **9.76 million** tokens in one chat |
|:--:|:--:|:--:|
| Qwen4 35B on one Tesla V100 (131 on a P100, 81 on a GTX 1080 Ti) | writing, same card, same size of file ([table](#pxa-against-the-others)) | read on one V100 in 90 minutes, 39 of 40 hidden codes found |

<p align="center"><a href="#start-in-5-minutes"><img src="docs/img/first-answer.webp" width="82%" alt="A film of 15 seconds: install in one line, open PXA Control, pick a model, press Start, the answer appears."></a></p>

<p>
<a href="https://github.com/poisonxa16/pxa/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/poisonxa16/pxa?label=release&color=ffb52e&style=for-the-badge"></a>
<a href="docs/INSTALL.md"><img alt="Linux, Windows, Docker" src="https://img.shields.io/badge/Linux%20%C2%B7%20Windows%20%C2%B7%20Docker-0b1430?style=for-the-badge"></a>
<a href="https://huggingface.co/poisonxa"><img alt="Models on Hugging Face" src="https://img.shields.io/badge/models-Hugging%20Face-ff9d00?style=for-the-badge"></a>
<a href="https://discord.pxanetwork.com"><img alt="Discord" src="https://img.shields.io/badge/Discord-join%20us-5865F2?style=for-the-badge"></a>
</p>

**[Download](https://github.com/poisonxa16/pxa/releases/latest)** · **[Start in 5 minutes](#start-in-5-minutes)** · [Films: getting started](https://pxa.pxanetwork.com/getting-started/) · [Every feature](docs/FEATURES.md) · [Troubleshooting](https://pxa.pxanetwork.com/troubleshooting/) · [How we measure](docs/HOW-WE-MEASURE.md)

## What your card can do

Pick your card, take the file in the row. PXA picks the settings by itself.

| Your card | File to take | Writes | Reads a text of 3,000 tokens | Longest chat |
|:--|:--|--:|--:|:--|
| Tesla V100 16 GB | Qwen4 35B, 10.0 GB on the card | **190** | 5,800 | 1 million tokens by itself, 10 million by hand (Linux, Docker) |
| Tesla P100 16 GB | Qwen4 35B, 10.0 GB on the card | **131** | 1,480 | 1 million tokens by itself, 10 million by hand (Linux, Docker) |
| Two Tesla V100 (Linux and Docker) | Qwen4 35B, 12.95 GB file called `16GB-card-best-quality-needs-6.0` | **265** | 5,040 | 1 million tokens by itself (Linux, Docker) |
| Two Tesla P100 (Linux and Docker) | Qwen4 35B, 12.95 GB file | **240** | 2,100 | 1 million tokens by itself, 10 million by hand (Linux, Docker) |
| GTX 1080 Ti 11 GB | Qwen4 35B, 10.0 GB on the card | **81** | 872 | Switch Horizon on in Control: up to 1 million tokens. The card itself holds 32,768; after that it writes about 30 and reads about 115 |
| RTX 3080 Ti 12 GB, Windows | PXA Zoom Mini, or Qwen4 35B 10.0 GB on the card | **about 185** (word table in PC memory, `--no-mmap`) | 870 | 32,768 tokens |
| Tesla V100, for code | [PXA Kraken](https://huggingface.co/poisonxa/PXA-Kraken-30B-PXQS) (file PXA-Kraken-30B-PXQS.gguf, 10.95 GB, 7.62 GB on the card; pictures with mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf) | **102** everyday, **134** code | about 1,200 | 262,144 tokens (65,536 with pictures) |
| Tesla P100, for code | PXA Kraken | **62** everyday, **73** code | 226 | 262,144 tokens (65,536 with pictures) |
| GTX 1080 Ti, for code | PXA Kraken | **60** everyday, **71** code | 290 | 32,768 tokens |
| One Tesla V100 32 GB, for agents and code | [PXA Hydra](https://huggingface.co/poisonxa/PXA-Hydra-95B-PXQS), 95B, one file of 25.2 GB | **75** | 2,630 | 65,536 tokens |
| One card with 24 GB (tested with 24 GB of a V100 32 GB), for agents and code | PXA Hydra | **75** | 2,622 | 65,536 tokens |
| Two Tesla V100 16 GB, for agents and code | PXA Hydra | **about 144** | about 1,840 | 65,536 tokens, then up to 262,144 by itself on one card (Linux, Docker) |
| Two Tesla P100 16 GB, for agents and code (Linux and Docker) | PXA Hydra | **130** | 910 | 65,536 tokens, then up to 262,144 by itself on one card |
| **One** Tesla V100 16 GB, for agents and code | PXA Hydra, the new file with the drafter inside, the rest of it in PC memory (about 24 GB free) | **106**, code about 136 (Linux and Docker) | about 1,850 | 65,536 tokens, then up to 262,144 by itself (Linux, Docker) |
| **One** Tesla P100 16 GB, for agents and code | PXA Hydra, the new file with the drafter inside, the rest of it in PC memory (about 24 GB free) | **about 102**, code about 122 (Linux and Docker) | about 841 | 65,536 tokens, then up to 262,144 by itself (Linux, Docker) |
| any card with 11 GB or more, for code | [PXA Zoom Mini](https://huggingface.co/poisonxa/PXA-Zoom-Mini-PXQS) | **178** V100, **141** P100, **81** GTX 1080 Ti | | |

<sub>**Two Tesla P100, Qwen4 35B:** the number is from the 12.95 GB file called `16GB-card-best-quality-needs-6.0`, the fastest one on two P100; the 18.59 GB file for two cards and the one-card files with `needs-6.0.1` in the name use both cards together too.<br>Everyday texts with drafting on, always the mean, never the best run. The reading numbers are from the same files; for PXA Hydra the text had about 8,000 tokens. In a chat longer than 65,536 tokens one P100 writes about 75 with it. Earlier tables and method: [6.0.1](measurements/6.0.1.md), [6.0.0](measurements/6.0.0.md), [RTX](docs/RTX.md). Your numbers will differ with your PC.</sub>

## PXA against the others

Speed first. Same card, same size of file, the engines took turns on our machine:

| Qwen4 35B on one 16 GB card | PXA 6.0 with our file, 12.95 GB | llama.cpp with Unsloth UD-IQ2_XS, 12.66 GB |
|:--|--:|--:|
| Tesla P100, writing | **99** | 49 |
| Tesla P100, reading 2,000 tokens | **1,325** | 616 |
| Tesla V100, writing | **163** | 87 |
| Tesla V100, reading 2,000 tokens | **4,317** | 1,847 |
| Error against the 8 bit model (lower is better) | **0.112** | 0.167 |
| Picks the same next token as the 8 bit model | **87.0 %** | 83.2 % |

<sub>Measured on December 26, 2026 on our machine. Ten everyday and coding prompts, answers of 540 tokens, temperature 0.7, drafting on in both, the same word table in PC memory, the engines took turns. llama.cpp was build b13721 with the start options that came out best when we tried several, PXA ran with its defaults. [The whole test](https://www.reddit.com/comments/1yth6tk/).</sub>

The table above is our own measurement on our machine, with the card, file and version named. Other engines publish their own speed numbers with their own files and ways of measuring, so we do not set them side by side here. Below, inside the comparison, are two races we ran ourselves, with the rows where we lead.

What you get, feature by feature. A cell for another engine is what its own public pages say, read on December 28, 2026. A row where another engine is ahead stays in.

<!-- compare:start -->
| | PXA 6.3 | llama.cpp | Ollama | LM Studio | Strata | Scream | Neo |
|:--|:--|:--|:--|:--|:--|:--|:--|
| Licence | Docs MIT; programs free to use under our licence | MIT | MIT (cloud plans are separate) | Closed app; local use is free, paid plans are cloud plans | MIT | MIT | MIT |
| How you chat | Desktop app (Control) | Browser chat page | Desktop app and command line | Desktop app | Browser page | Command line | Command line and a web page |
| NVIDIA cards | P100, V100, GTX 10, RTX 20, 30, 40. RTX 50 not yet | CUDA cards | GTX 9xx and up, P100 and RTX 50 (driver rules apply) | N/S | RTX 20 to 50, GTX 10, P40, V100. P100 experimental | Built for two Tesla P100 | Tesla P100 |
| Systems and GPU makers | Linux, Windows 11, Docker. NVIDIA only | Mac, AMD, Intel and more listed | Mac, AMD, Intel listed | Windows, Linux, Mac | Mac, AMD, Intel Arc | Linux, NVIDIA | Linux, NVIDIA |
| Long chats, as each page states it | 1 million tokens by itself, 10 million by hand (Linux, Docker) | Depends on the model and your settings | Defaults of 4k, 32k or 256k by card memory | N/S | 8K to 512K listed | 1 million (Mistral, Muse), 768K Qwen4 | Up to 1 million in their wiki |
| Save a chat and open it again | Save States, in any connected program (not on Windows) | Slot save of the prompt cache | N/S | N/S | N/S | N/S | Parked chats on the drive |
| Two cards on one model | Two P100; two or three cards in layer split; two V100 | Yes (layer, row, tensor split) | Yes | Multi-GPU controls | Yes | Two P100 | Yes |
| Picks settings for your card | Yes, updated over the air | Automatic memory fit | Context size by card memory | Per-model defaults | Auto tuning | Per-model profiles | Yes |
| Interfaces for your tools | OpenAI (chat, completions, responses, embeddings) and Anthropic | OpenAI and Anthropic | OpenAI and Anthropic | OpenAI, Responses, Anthropic | OpenAI and Anthropic | OpenAI | OpenAI, Responses, Anthropic |
| From your phone | On your network with a token; away from home as a supporter reward | Network API | N/S | LM Link, up to 5 devices on Free | N/S | N/S | Web page on your network |

<sub>Sources: the public pages of each engine, read on December 28, 2026: [llama.cpp](https://github.com/ggml-org/llama.cpp), [Ollama](https://docs.ollama.com), [LM Studio](https://lmstudio.ai/docs), [Strata](https://github.com/Niko1221/Strata), [Scream-P100](https://github.com/Megla123/Scream-P100), [Project Neo](https://github.com/JahadTK/Project-Neo). N/S = not stated on the pages we read; it does not mean the engine lacks it. Our own cells are what we state in our docs.</sub>

Two races we ran ourselves on December 29, 2026, same card, the engines took turns, two starts each, tokens a second (against Project Neo both kept the word table in PC memory). Only the rows where PXA 6.1 is ahead:

| Qwen4 35B | PXA 6.1 | Project Neo 1.2.1 |
|:--|--:|--:|
| One Tesla P100, changing a code file that stands in the chat | **292 and 295** | 253 and 255 |
| One Tesla P100, changing a document that stands in the chat | **302 and 300** | 277 and 276 |
| One Tesla P100, reading | **1,485** | about 1,140 |
| One Tesla P100, free memory left on the card | **3.7 GB** | 0.4 GB |

New text is level on that card (about 129 for both).

| Qwen4 35B on one Tesla V100 (32 GB) | PXA 6.1, 10.00 GB file | ninfer-v100 |
|:--|--:|--:|
| New text | **183 and 169** | 167 and 166 |
| Changing a code file that stands in the chat | **632 and 640** | 379 and 377 |
| Changing a document that stands in the chat | **538 and 584** | 347 and 342 |
| Memory the model takes on the card | **10 GB** | 20 GB |

<sub>Measured by us on one machine. ninfer-v100 as published on its page in December 2026. Your numbers will differ with your PC.</sub>

<!-- compare:end -->

<p align="center"><img src="docs/img/which-card.jpg" width="82%" alt="Which card do you have: the file to take, the speed and the chat length for each card."></p>

## The headliners

### PXA Hydra: a 95B model on one 16 GB card
<p align="center"><a href="https://huggingface.co/poisonxa/PXA-Hydra-95B-PXQS"><img src="docs/img/hydra-banner.jpg" width="82%" alt="PXA Hydra, a long-horizon agentic beast. Top speed with PXA 6.3, changing a file, average of five, in tokens a second: two Tesla P100 198, one Tesla P100 166, two Tesla V100 273, one Tesla V100 175. Everyday text: 130, 102, 144, 106. Good at agents, code and long jobs."></a></p>

**PXA Hydra** is our strongest model for agents and code: 95 billion weights in one file of 25.2 GB. It reads your files, writes the code, runs the tests and tries again until the job is done. On one Tesla V100 with PXA 6.3 it finished **71 of 72** agent jobs. It solved **164 of 192** hard tasks there (166 with the usual engine, PXA Kraken 164) and **13 of 28** jobs in a terminal (PXA Kraken 8), and wrote less than half as much there. It keeps its thoughts short by itself.

It lies whole on one card with 24 GB or more, or on two 16 GB cards, in a PC with 32 GB of memory or more. Since 6.2 it also runs on **one single 16 GB card**. The parts your text needs most move onto the card while you chat, and the rest stays in PC memory. Nothing to switch on.

**Two P100 or two V100:** both cards work on every word together, by itself. Two P100 write about 130 tokens a second and two V100 about 144, instead of about 45. In a long chat two P100 still write about 85 (behind 65,000 tokens) and two V100 about 116 (behind 58,000). Two P100 read long texts at about 910 instead of about 580, two V100 at about 1,840, level with 6.1. It needs Linux or Docker, both cards free and able to read each other's memory, and a PC with 32 GB of memory or more. It is for one chat at a time. When two P100 change a file that stands in the chat, they write about 137 (new in 6.3).

| PXA Hydra on one 16 GB card | before | PXA 6.3 |
|:--|--:|--:|
| Tesla V100, writing (6.2 before) | 62 | **106** |
| Tesla V100, code (6.2 before) | 67 | **136** |
| Tesla V100, reading (6.2 before) | 2,070 | 1,850 |
| Tesla P100, writing (6.2 before) | 49 | **102** |
| Tesla P100, code (6.2 before) | 50 | **122** |
| Tesla P100, reading (6.2 before) | 849 | 841 |

<sub>Tokens a second, everyday texts. The V100 and P100 numbers are with the new file, which has the drafter inside, on Linux and Docker. In a chat longer than 65,536 tokens one P100 writes about 75 tokens a second. You need about 24 GB of free PC memory on a V100 and about 24 on a P100. On an RTX card with 12 GB PXA Hydra starts, but writes only about 8 tokens a second: take PXA Zoom Mini there. We have no numbers yet for RTX cards with 16 GB or more.</sub>

### Horizon: a whole book or a whole codebase in one chat
A chat that is longer than the card holds simply goes on, up to a million tokens by itself and up to 10 million by hand on Linux and Docker. On Windows, long memory starts switched off. Since 6.3 there is no long pause any more when a chat with Qwen4 35B outgrows the card: the long memory takes it over as it stands. We read 9.76 million tokens on one V100 in 90 minutes and it found 39 of 40 hidden codes. Long chats that go on in Horizon keep drafting on a Tesla P100 and a Tesla V100. The same holds when you switch the long memory on yourself, as long as one chat writes at a time. On a GTX 1080 Ti drafting still rests there, so writing is slower. 

 [How to](docs/FEATURES.md#horizon-long-memory)

### Ask it to change a file it has just seen
<p align="center"><img src="docs/img/edit-speed.jpg" width="82%" alt="Changing a file that stands in the chat: PXA 6.1 writes the changed file at 270 to 290 tokens a second on one Tesla P100 and 470 to 600 on one Tesla V100."></p>

When you ask for a change in code or text that already stands in the chat, PXA now writes the changed file much faster. We gave Qwen4 35B 24 real file edits; all 24 came out right in both versions.

| Qwen4 35B, changing a file in the chat | PXA 6.1 |
|:--|--:|
| One Tesla P100 | **270 to 290** |
| One Tesla V100 | **470 to 600** |

<sub>Tokens a second while the model writes the changed file, our two tests: a code file and a document. Your numbers will differ with your text.</sub>

Two long chats at once with Qwen4 35B (`--np 2`): both keep drafting. Together they write **133** tokens a second on one V100 (66 with 6.1) and **115** on one P100 (50 with 6.1), measured with Qwen4 35B, 10.00 GB file.

A chat that cuts out an old thought of the model, or an old tool result, goes on in seconds instead of minutes: on one Tesla P100 with a chat of 52,000 tokens, 260 seconds became 1.7 seconds.

### Save States: read it once, open it any time
What the model has read stays on your PC and opens again in one click, in seconds. It works in every program you have connected.

<img src="docs/img/save-states.webp" width="100%" alt="PXA Control: a saved book is opened and answers questions at once">

### PXQS files: smaller, close to the original
Our PXQS files are made for these cards. In the same size as Unsloth's file, ours has the lower error and picks the same next word more often (table above). Making PXQ and PXQN files yourself is free.

### PXA Kraken
<p align="center"><a href="https://huggingface.co/poisonxa/PXA-Kraken-30B-PXQS"><img src="docs/img/kraken-banner.jpg" width="82%" alt="PXA Kraken by PXA Labs, a Muse model for code and agent work on one card with 11 GB or more."></a></p>

**PXA Kraken** is a Muse model for code and agent work. It writes files, runs the tests, reads what went wrong and tries again. In our test it finished **72 of 72** agent jobs and solved 164 of 192 hard tasks. It looks at screenshots, and you choose how long it thinks. One card with 11 GB or more. It needs PXA 6.1 or newer. It writes about 100 tokens a second on one Tesla V100, and about 60 on one Tesla P100 or one GTX 1080 Ti. 

<img src="docs/img/kraken-repair.webp" width="100%" alt="PXA Kraken repairs a bug with tools until the tests pass.">

### PXA Zoom Mini
<p align="center"><a href="https://huggingface.co/poisonxa/PXA-Zoom-Mini-PXQS"><img src="docs/img/zoom-mini.webp" width="82%" alt="PXA Zoom Mini by PXA Labs. Writes code, uses tools, finishes the whole job. 178 tokens a second on one Tesla V100, 141 on one Tesla P100. 0 % drift in tool calls and 1.6 % in coding against Qwen4 35B in 8 bit. 62 % smaller."></a></p>

It solves **50 of 52** programming jobs with several steps, our normal file of the same size 42. In tool calls it is level with the full 8 bit model (87 of 100, both), in coding it is 1.6 % behind (429 against 436 of 539), and it is 62 % smaller to download.

> "A great model and wildly fast for my equipment."
>
> [Fightplane on Reddit](https://www.reddit.com/r/PXANetwork/comments/1yu93kt/), GTX 1080 Ti, coding with Cline

### Two cards as one
Two Tesla P100s work on one model together. Qwen4 35B, 12.95 GB file: **240** tokens a second with everyday text, 368 for a new program, 502 for short tasks. PXA Hydra: about 130, and about 144 on two Tesla V100. Linux and Docker. The Qwen4 35B speeds are from the 12.95 GB file called `16GB-card-best-quality-needs-6.0`, the fastest one on two P100; the 18.59 GB file for two cards and the one-card files with `needs-6.0.1` in the name use both cards together too.

### The RTX engine
One RTX card with 8 GB or more runs a usual GGUF of Qwen4 35B at about **200** tokens a second (RTX 3080 Ti, Windows, measured with 6.0.1). PXA fetches the add-on by itself, once. [What we tried and what not](docs/RTX.md)

### PXA Control: one app for everything
Pick a model, press Start, chat, connect your tools. Watch it think, ask your own files, look at pictures.

| Pick a model and press Start | Chat, on your own card |
|:--|:--|
| <img src="docs/img/first-model.webp" width="100%" alt="PXA Control: download a model, press Start"> | <img src="docs/img/first-chat.webp" width="100%" alt="PXA Control: a chat with a model on your own card"> |
| **Ask your whole codebase**, and it shows you the line | **Your tools connect:** coding tools, editors, chat apps |
| <img src="docs/img/codebase.webp" width="100%" alt="PXA Control: a question about a project folder, the answer names the file and the line"> | <img src="docs/img/connect.webp" width="100%" alt="PXA Control next to a coding tool that uses the model"> |
| **Watch it think:** every dot is one expert of the model | **Take over at:** you choose when the long memory takes a chat over |
| <img src="docs/img/watch.webp" width="100%" alt="PXA Control: the experts of the model light up while it writes"> | <img src="docs/img/take-over-at.png" width="100%" alt="PXA Control: the Take over at setting for long chats"> |

### Chat from your phone
Open Control from your phone, away from home, and talk to the model on your own PC. This is a supporter reward: 50 coins, or free with Valued supporter. Inside your own network it works with `./pxa --lan`. 

### Anibal and PXA Hive Lite
**Anibal** is an assistant on your own PC that works with files, tools and the web through your own model: 100 coins in the Store, for Linux, Docker and Windows. **PXA Hive Lite** is a shared board for several AI sessions: messages, orders, notes and search: 50 coins in the Store, for Linux and Windows. Both are supporter rewards.

## Start in 5 minutes

**1. Install**

Linux, one line:
```bash
curl -fsSL https://raw.githubusercontent.com/poisonxa16/pxa/main/install.sh | bash
```
Windows: download `install-pxa.ps1` from the [release page](https://github.com/poisonxa16/pxa/releases/latest) and run this in the download folder:
```powershell
powershell -ExecutionPolicy Bypass -File install-pxa.ps1
```
Docker:
```bash
docker run -d --name pxa-6 --cap-add SYS_NICE --gpus '"device=0"' --shm-size=1g -p 127.0.0.1:7777:7777 -p 8080:8080 \
    -v /path/to/models:/models -v pxa-data:/pxa-data -v pxa-encode:/work/.local/share/pxa \
    ghcr.io/poisonxa16/pxa:v6.3.0 gui
```

**2. Get a model.** PXA Control opens in your browser (Docker: `http://localhost:7777`). On **Home**, press **Get a model**, pick one, then **Start**. PXA picks the settings for your card by itself.

**3. Use it.** Chat right there, or point your tools at `http://127.0.0.1:8080/v1`. It speaks the OpenAI API, so coding tools, editors and chat apps just connect.

You need an NVIDIA card from the GTX 10-series up to the RTX 40 series, with driver 570 or newer. RTX 50 is not supported yet. More: [docs/INSTALL.md](docs/INSTALL.md).

## Which model for me

| You have | Take | Good for | Download |
|:--|:--|:--|--:|
| one card with 24 GB or more, two 16 GB cards, or one 16 GB card and 24 GB of free PC memory | [**PXA Hydra**](https://huggingface.co/poisonxa/PXA-Hydra-95B-PXQS) | long agent jobs and code, our strongest | 25.2 GB |
| one card, 11 GB or more | [**PXA Kraken**](https://huggingface.co/poisonxa/PXA-Kraken-30B-PXQS) | code and agent jobs, screenshots, in English | 10.95 GB |
| one card, 11 GB or more | [**PXA Zoom Mini**](https://huggingface.co/poisonxa/PXA-Zoom-Mini-PXQS) | code, tool calls, agents, in English | 22.2 GB |
| one card, 11 GB or more | [Qwen4 35B, 10.0 GB on the card](https://huggingface.co/poisonxa/PXA-Qwen4-35B-A3B-PXQS-small-download) | everyday chat, other languages | 22.2 GB |
| one card, 16 GB | [Qwen4 35B, 13.0 GB on the card](https://huggingface.co/poisonxa/PXA-Qwen4-35B-A3B-PXQS-small-download) | the best answers on one card | 25.1 GB |
| two cards, 16 GB each | [Qwen4 35B in 4 or 5 bit](https://huggingface.co/poisonxa/PXA-Qwen4-35B-A3B-PXQS-small-download) | close to the full model | 30.8 / 34.9 GB |
| one card, 16 GB | [Muse Glimmer 1.5 30B](https://huggingface.co/poisonxa/PXA-Muse-Glimmer-1.5-30B-GGUF) | writing and pictures | about 12 or 14 GB |

About half of each Qwen4 download is a word table that stays in PC memory or on the SSD. PXA opens usual GGUF files too, so your own models work. Hugging Face counts about 32,000 downloads of our files in the last 30 days.

## Why people stay

- **The best settings for your card, picked for you.** You press Start, PXA does the rest. New speed settings arrive over the air, without a new version.
- **Very long chats on one 16 GB card.** On Linux and in Docker a chat with Qwen4 35B simply goes on when the card is full, up to a million tokens. By hand you can go to 10 million: we read 9.76 million tokens on one V100 in 90 minutes, and it found 39 of 40 hidden codes.
- **Save a book or a whole codebase, open it any time.** What the model has read once stays on your PC and opens again in one click, in seconds, without being read a second time. It works in every program you have connected, not only in our chat.
- **Two old cards as one.** Two Tesla P100s work on one model at the same time. Two Tesla V100s do too, with PXA Hydra, Qwen4 35B and PXA Zoom Mini.
- **Works with your tools.** An OpenAI-compatible port, a [free plugin for OpenCode](opencode/README.md), and a Connect page with the lines to paste for other apps.
- **Watch it think, talk hands free, ask your own files, look at pictures.** All in Labs, each with its own switch.
- **Repair and Mem Boost.** Repair finds and helps fix an unstable card. Mem Boost (supporter reward) makes memory-heavy runs faster on P100 and V100 and watches the card for errors the whole time.
- **Make your own files.** The encoder is built in. Making PXQ and PXQN files is free.
- **Free, for everybody.** Nobody has to donate. Donations fund the testing, and come back as coins for supporter rewards.

## New in 6.3

- **Qwen4 35B on two Tesla V100 (Linux and Docker):** everyday text at about 265 tokens a second instead of 175, short tasks at about 574 instead of 299. Both cards work on every word together, by itself, with our files of 10.00, 12.95 and 18.59 GB and with PXA Zoom Mini.
- **PXA Hydra on one Tesla V100:** everyday text at about 106 tokens a second instead of 62, code at about 136 instead of 67. It reads a new long text about a tenth slower than with 6.2 (about 1,850 tokens a second instead of 2,070), but writes much faster (everyday text about 106 instead of 62), so most answers are still done sooner.
- **PXA Hydra on two Tesla V100 (Linux and Docker):** everyday text at about 144 tokens a second instead of 130, code at about 141 instead of 128.
- **Reading on V100:** Qwen4 35B on two V100 reads a 12,000-token text at about 6,100 tokens a second (6.2: 5,600) and an 8,000-token text at about 5,300 (6.2: 5,800). PXA Kraken on one V100 reads at about 1,200 instead of 1,008.
- **Qwen4 35B on two Tesla P100** (Qwen4 35B, 12.95 GB file, Linux and Docker): short tasks at about 502 tokens a second instead of 368, a new program at about 368 instead of 277, everyday text at about 240 instead of 169, in German about 213 instead of 146. This is the 12.95 GB file called `16GB-card-best-quality-needs-6.0`, the fastest one on two P100; the 18.59 GB file for two cards and the one-card files with `needs-6.0.1` in the name use both cards together too.
- **Qwen4 35B on two P100, the one-card files too (Linux and Docker):** the files with `needs-6.0.1` in the name use both cards together now. Everyday text, tokens a second: the 12.95 GB file about 205 instead of 113, the 10.00 GB file about 240 instead of 114.
- **PXA Hydra on one Tesla P100 writes much faster** (Linux and Docker). It guesses the next words ahead now and checks every one of them. Everyday text at about 102 tokens a second instead of 49, code at about 122 instead of 50, long answers at about 113 instead of 52. Take the new file [`PXA-Hydra-95B-PXQS-v2.gguf`](https://huggingface.co/poisonxa/PXA-Hydra-95B-PXQS), the drafter lies inside; with the file you have it is about 72.
- **More for Hydra on one P100:** it keeps drafting with a repeat penalty, and it loses less when other programs run or the processor has few cores.
- **PXA Hydra on two P100 (Linux and Docker):** everyday text at about 130 tokens a second instead of 103, code at about 121 instead of 101, and about 137 instead of 90 when it changes a file that stands in the chat.
- **Very long chats with PXA Kraken.** The card's own memory holds 262,144 tokens. A longer chat goes on in the long memory by itself (one 16 GB P100 or V100, Linux and Docker). In our test a chat grew to about 274,000 tokens, and all 24 facts we had hidden in it were still found.
- **A longer chat, by itself.** PXA Hydra starts with a window of 65,536 tokens. A chat that outgrows it on one 16 GB P100 or V100 goes on by itself with 262,144 tokens and keeps drafting. That change is one wait, about two and a half minutes on a P100. Behind it PXA Hydra writes slower than before: everyday text at about 75 tokens a second on a P100. You can also start with the longer window: in our test one chat grew to about 254,000 tokens that way, and at the end PXA Hydra still knew all four things we asked for, from the beginning, the middle and the end.
- **Qwen4 35B on two cards, long chats:** a chat that outgrows their window keeps drafting now, so it writes faster there.
- **Long chats write faster.** With Qwen4 35B (10.00 GB file) one V100 writes about 98 tokens a second in a chat of 155,000 tokens (73 with 6.2), code about 141 (100). One P100 writes about 53 in a chat of 143,500 tokens (44), code about 70 (57); up to about 130,000 tokens it is as fast as before. PXA found all the facts we had hidden in the chats.
- **The long pause is gone with Qwen4 35B.** When a chat outgrew the card, PXA read the whole chat again. Now the long memory takes the chat over as it stands. In our test on one P100 with 143,500 tokens the longest wait for an answer fell from 220 seconds to 51. On Windows, long memory starts switched off; you can switch it on.
- PXA Hydra no longer prints a stray [TOOL_CALLS] line when you ask for code and offer no tools: 0 times in 120 questions on one V100, and 0 in 120 on one P100.
- Stray Chinese words in other languages are rarer: in our test 2 of 64 German texts instead of 8 (10.00 GB file).
- Right after a chat has gone over into the long memory, Try again, a changed last question and Stop work at once.
- A model file in the MXFP4 format of other makers, for example Mistral 5 Nano, starts now. The first start takes about 10 minutes, because PXA learns the file once.
- **Share this result:** after a benchmark the button stays on the page until you have sent it, and it takes every result, a record or not. Nothing is sent until you confirm.
- When the fast engine for two cards has ended during a pause, Control now shows one clear sentence: the usual engine has taken over, and Restart tries both cards again.

## New in 6.2

- **PXA Hydra**, a 95B model for agents and code in one file of 25.2 GB. 166 of 192 hard tasks, 13 of 28 jobs in a terminal.
- **A model bigger than your card, fast.** PXA Hydra on one 16 GB V100 wrote 62 to 65 tokens a second with 6.2 (36 with 6.1) and read about 2,000 (26 with 6.1); on one 16 GB P100 it writes about 48 and reads about 840. By itself, nothing to switch on.
- **PXA Hydra on two P100 or two V100:** both cards work on every word together, by itself. With 6.2 it wrote about 104 tokens a second on two P100 and about 130 on two V100, instead of about 45. Two P100 read long texts at about 910 instead of about 580.
- **Two long chats at once** with Qwen4 35B both keep drafting: 133 tokens a second together on one V100 (66 before), 115 on one P100 (50 before).
- **V100, very long chats:** on one V100, very long texts are read up to three times as fast once the chat is longer than the card itself can hold. With Qwen4 35B a text of 160,000 tokens is read at 1,617 tokens a second, 900 with 6.1 (12.95 GB file), and one of 211,000 tokens at 1,556, 492 with 6.1 (10.00 GB file). The V100 now reads exactly, as the usual full precision way does.
- **Qwen4 35B on two P100 writes code faster:** about 240 tokens a second instead of about 220. Everyday texts: about 200 instead of about 180 (12.95 GB file).
- **Long memory switched on by hand** goes on at once after a changed question. It read the whole chat again before.
- **Restart works again:** Settings > Restart and `pxa restart`.
- Starting the engine directly, without our launcher, with a model in several files: the window now fits the card (before, the 35B on an 11 GB card wrote 2 tokens a second this way, now about 63).
- A model file can bring its own usual length of a thought. PXA Hydra does: it thinks short unless you choose more.

## New in 6.1

- **Everyday texts are faster:** Qwen4 35B writes 131 tokens a second on one P100 (106 with 6.0.1) and 190 on one V100 (171 with 6.0.1). Two P100 with the 4 bit file read 2,140 (1,599 with 6.0.1).
- **PXA Kraken**, our Muse model for code and agent work, on one card with 11 GB or more. It finished 72 of 72 agent jobs in our test. It solved 164 of 192 hard tasks. On a GTX 1080 Ti, a P100 and a V100 the results were level (164, 165 and 162 of 192).
- **Muse Glimmer 1.5 on one P100** with Meta's drafting file beside it: everyday texts went from 32 to 45 tokens a second.
- **Changing a file that stands in the chat** is much faster: 270 to 290 tokens a second on one P100, 470 to 600 on one V100, 24 of 24 edits right ([details](#ask-it-to-change-a-file-it-has-just-seen)).
- **Long chats keep drafting.** That holds in Horizon by itself and when you switch long memory on yourself, as long as one chat writes at a time. On one GTX 1080 Ti drafting still rests in the long memory.
- **Inkling 2 Mini, the small file (6.5 GB),** opens now: about 43 tokens a second on one V100, 29 to 30 on a P100, 37 on a GTX 1080 Ti. 6.0.1 could not open it.
- **Chats come back at once.** A finished chat waits in PC memory and goes on within a second or two, even when another chat used the card in between.
- You changed an older message in a long chat of 52,000 tokens? On one P100 PXA took about four minutes before and takes under two minutes now. PXA goes on from the changed place. When a program leaves the model's last long thought out of a chat of 52,000 tokens, one P100 took over four minutes to go on; now it takes about two seconds.
- **Unsloth's Qwen4 35B in 4 bits** on one P100: from 14 to 23 tokens a second.
- **Long memory on one GTX card with 11 or 12 GB**: switch Horizon on in Control, and a chat can grow past what the card holds.
- **In Control:** the start says in one plain sentence whether the whole model lies on your card, and a new model gets a short self test, once.
- **Agent programs** get a clear error when the chat length cuts a tool call off, and files come out exactly as the model wrote them.
- **Repairs:** Muse with pictures, DeepSeek V2 Lite on GTX 10 cards, Inkling 2 with several chats at once, answers that repeat themselves, and Windows starts. All repairs: [release page](https://github.com/poisonxa16/pxa/releases/latest).

## Questions new people ask

<details><summary><b>Does anything leave my PC?</b></summary><br>Your chats, files and answers never do. PXA shares anonymous speed numbers (card type, model, settings, speed) so that it can pick better settings for everybody. The switches for that are at the bottom of every page in Control. <a href="docs/FAQ.md">More in the FAQ</a></details>
<details><summary><b>Does it cost anything?</b></summary><br>No. The engine, PXA Control and our models on Hugging Face are free. Some extras in the Store are rewards for people who donate.</details>
<details><summary><b>Which card should I look for?</b></summary><br>For one card, a Tesla V100 or P100 with 16 GB. Both are server cards without a fan of their own, so plan for cooling. A GTX 1080 Ti with 11 GB is the easy start in a normal PC.</details>
<details><summary><b>How much PC memory do I need?</b></summary><br>Qwen4 35B wants about 12 GB of free memory for its word table. With less it is read from the SSD, and an NVMe SSD makes that work even in a PC with 16 GB. Very long chats want about 38 GB.</details>
<details><summary><b>Can I use my own GGUF files?</b></summary><br>Yes. PXA opens the usual GGUF files. Our own formats (PXQ, PXQN, PXQS) are made for these cards and are faster and closer to the original at the same size.</details>
<details><summary><b>AMD, Intel, Mac?</b></summary><br>No, NVIDIA only.</details>
<details><summary><b>Is it open source?</b></summary><br>The docs and the plugin API are MIT. The PXA programs are compiled binaries, free to use under <a href="LICENSE-PXA-BINARY.md">LICENSE-PXA-BINARY.md</a>. Licence notices of the open source parts are in the file NOTICE.md inside every download.</details>

## The details

<details>
<summary><b>Every way to install: tarball, Docker, Compose</b></summary>

**Linux, one line:** `curl -fsSL https://raw.githubusercontent.com/poisonxa16/pxa/main/install.sh | bash`

**Windows:** download `install-pxa.ps1` from the release page and, in the download folder, run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1`.

**Linux x86_64 tarball:** from [Releases](https://github.com/poisonxa16/pxa/releases), pick `pxa-v6.3.0-linux-x86_64-cuda12.8-sm60_61_70_75_80_86_89.tar.gz` (needs glibc 2.35 or newer, Ubuntu 22.04 and newer). Check it against its `.sha256`, unpack (one folder, `pxa-v6.3.0/`), run. See [docs/INSTALL.md](docs/INSTALL.md#linux-by-hand-tarball).

**Docker:** with no model under `/models`, end the start line with the word `gui` (PXA Control only). To start a model with the container, leave `gui` out and add `-e PXA_CONTROL=1`.
```
docker run -d --name pxa-6 --cap-add SYS_NICE --gpus '"device=0"' --shm-size=1g -p 127.0.0.1:7777:7777 -p 8080:8080 \
    -v /path/to/models:/models -v pxa-data:/pxa-data -v pxa-encode:/work/.local/share/pxa \
    ghcr.io/poisonxa16/pxa:v6.3.0 gui
```
Then open `http://localhost:7777` and set a password within 15 minutes (after that the page asks for the token that `docker logs pxa-6` shows). To open Control from another PC, write `-p 7777:7777` instead and add `-e PXA_CONTROL_PASSWORD=<8 or more characters>`. `-v pxa-data:/pxa-data` keeps your models, settings and chats across image updates. If `--gpus` fails with an `ldcache` error (some hosts, Unraid among them), use `--runtime=nvidia -e NVIDIA_VISIBLE_DEVICES=GPU-<uuid>` instead. Updating a container you already have: first copy your settings over, then pull the new image. See [docs/INSTALL.md](docs/INSTALL.md#docker-linux-nvidia-runtime). Two cards: the container must see both, so write `--gpus '"device=0,1"'` (with Compose `GPUS=0,1` in `.env`).

**Docker Compose:** `docker/docker-compose.yml` starts the container through the PXA launcher: set `MODELS_DIR` and `MODEL_FILE` in `.env` (the file becomes `PXA_MODEL=/models/<file>.gguf` inside the container) and keep any draft-head `*mtp*.gguf` in the same folder. Context and extra launcher options go in `CTX` and `PXA_EXTRA_FLAGS`; raw engine arguments via `command:` skip the launcher. The `pxa-config` volume keeps PXA Control's settings (model picked, access token) across recreates.

**PXA Control in Docker:** the `gui` command starts Control only; with a model and `-e PXA_CONTROL=1` it starts next to the server. It opens on this PC only (`-p 127.0.0.1:7777:7777`). The API answers on port 8080, and other computers in your network can reach it; write `-p 127.0.0.1:8080:8080` to keep it on this PC.

**PXA Control:** part of the Linux build on the release page. Control ships as a compiled app.

Releases contain: the Linux tarball, the Docker image reference and digest, the Control package, the .sha256 files and release notes. GitHub's automatic "Source code" downloads contain the docs only.

</details>

<details>
<summary><b>Updating, and how to go back</b></summary>

**Updating from 6.0.0, 6.0.1, 6.1.0 or 6.2.0**
- **Linux:** press Update in PXA Control, or run `~/.local/share/pxa/current/bin/pxa-update apply` in a terminal.
- **Windows:** close PXA Control, download `install-pxa.ps1` from the release page and run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1` in the download folder.
- **Docker:** `docker pull ghcr.io/poisonxa16/pxa:v6.3.0`, then `docker stop pxa-6` and `docker rename pxa-6 pxa-6-old` (use the name of your container). Now start the new one with the start line from this page (`docker run ... --name pxa-6 ...`) and the same `-p` and `-v` lines as before. Your settings and chats are in `pxa-data`. Never run both at the same time. With Compose, set `PXA_VERSION=v6.3.0` in your `.env` and run `docker compose pull && docker compose up -d`.
- **Mem Boost (Linux and Windows):** it has to be linked once after an update. Home shows a line with the **Re-link** button for it. Press it, confirm, and start your model again. Nothing you unlocked is lost. On a Linux PC without a desktop, run this once on the PC with the cards: `sudo ~/.local/share/pxa/current/bin/pxa-memboostd install --uid $(id -u)`

**Updating from 5.1.0 or older.** In Control, click the version text at the bottom of any page, or the Update button on Home, and install 6.3.0. Or run `~/.local/share/pxa/current/bin/pxa-update apply`. If the update in Control 5.1.0 stops after 40 minutes, use the terminal command; it has no time limit. **Windows:** PXA Control 5.1.0 says "Up to date" even when it is not. Close Control, download `install-pxa.ps1` fresh from the release page and, in the download folder, run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1`.

**How to go back.** On Linux: in Control, open the Update window and press **Go back to 6.2.0**. Your settings, chats and models stay. `~/.local/share/pxa/current/bin/pxa-update rollback` does the same in a terminal and needs no internet. On Windows, close Control and run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1 -Version v6.2.0`. In Docker: `docker stop pxa-6`, then `docker start pxa-6-old` (never both at the same time). Compose users: set `PXA_VERSION=v6.2.0` in `.env` and run `docker compose up -d` (the container is named `pxa`, not `pxa-6`). All your models stay on your disk and open in 6.2.0.

**Going back to 5.1.0** if you came from it (your settings, chats and models stay). **Linux**, if you updated from 5.1.0: Control, Update, **Go back to 5.1.0**, or `~/.local/share/pxa/current/bin/pxa-update rollback`. **Windows:** close Control and run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1 -Version v5.1.0`. **Docker:** stop the new container and start your old one again.

**Updating Docker.** In Docker, ignore the slider and the `sudo` line in the Update window of 5.1.0. Pull the new image instead. Coming from 5.1.0 with only `/pxa-data` mounted? Your settings and chats are still inside the old container. Copy them once, while the old container is still running (`pxa` is the name of your container):
```
docker exec -u 0 pxa sh -c 'mkdir -p /pxa-data/config && cp -a /work/.config/pxa/. /pxa-data/config/'
```
Then stop it, but keep it until 6.3 works for you: it is your way back. Start v6.3.0 with the same `-v ...:/pxa-data`, as `pxa-6` as in the start line above (it also has `-v pxa-encode:/work/.local/share/pxa`, which holds the encoder and its jobs). If you already mount `-v pxa-config:/work/.config`, there is nothing to copy: keep that line. Forgot it? The old container still has them: `docker stop pxa-6`, then `docker cp -a pxa:/work/.config/pxa/. - | docker cp -a - pxa-6:/pxa-data/config/`, then `docker start pxa-6`. From 6.0.0 on, your settings stay in `/pxa-data` by themselves. If you update an existing container, keep the `-p` line you have. 

**Compose:** look into your `docker-compose.yml` first. Is there a line `pxa-config:/work/.config`? Then your settings and chats are safe in that volume and there is nothing to copy: set `PXA_VERSION=v6.3.0` in your `.env`, then `docker compose pull && docker compose up -d`. No such line? Copy your settings first with the `docker exec` line above, while 5.1.0 still runs, because `up -d` removes the old container. That copy needs the line `pxa-data:/pxa-data` in your file. Neither of the two lines there? Ask us on Discord before you update. To go back, set `PXA_VERSION` back to the version you had before and run the same two commands; if your compose file has `pxa-data:/pxa-data` instead of the `pxa-config` line, two more lines fetch your settings: see [docs/INSTALL.md](docs/INSTALL.md).

**Joined an earlier beta with coins?** 6.3 is for everybody and needs no coins. Choose the public channel once in the Update window.

</details>

<details>
<summary><b>Your card: P100, V100, GTX 10-series, RTX</b></summary>

### Tesla P100
16 GB Pascal, built and tested here. Runs current model families through an OpenAI-style API. Add-ons that apply: PXA Control, PXA Enhance, Repair, PXQN quants, memory boost (supporter reward).

### Tesla V100
16 GB and 32 GB cards. Same engine and Control.

### GTX 10-series and RTX 30-series
These cards run PXA and Control. On GeForce cards a level the card already has keeps working. Looking for a new level is switched off for now and comes back with an update. An RTX 20, 30 or 40 card can use the RTX engine for a usual GGUF of Qwen4 35B. See [docs/RTX.md](docs/RTX.md).

</details>

<details>
<summary><b>What is in the box</b></summary>

- **Engine.** Serves models through an OpenAI-style API on your own machine.
- **PXA Control.** One app for chat, launching models, benchmarks, Repair, memory boost and plugins. No command line needed. Engine updates arrive in Control: accept the offer and restart.
- **Server web UI.** Chat with a running engine from a browser.
- **Encoder.** Make your own files in Control. Making PXQ and PXQN files is free.
- **Repair.** Finds and helps fix an unstable card. Free.
- **Slipstream drafting.** PXA guesses ahead and checks every word, which makes writing faster. On by default. Turn it off in Launch, Advanced settings, or with `--spec-type none`. [How to](docs/FEATURES.md#slipstream-drafting-mtp).
- **Horizon, long memory.** Keeps the useful parts of a very long chat when the context would not fit on the card. On by itself with Qwen4 35B on one 16 GB P100 or V100, in a start without the picture part; in other starts you switch it on in PXA Control, where the model supports it (Qwen4 35B: on a 16 GB card). [How to](docs/FEATURES.md#horizon-long-memory).
- **Automatic settings updates.** Newer speed settings arrive as a signed table over the network, with no new version needed. `PXA_TUNE_CALLHOME=0` stops the check. [How to](docs/FEATURES.md#automatic-settings-updates).

</details>

<details>
<summary><b>Add-ons</b></summary>

**Memory boost** (supporter reward). Faster memory-heavy runs on P100, V100 and GV100. It watches for errors the whole time, goes back to safe settings on one, and returns the card to stock on exit. On GeForce cards a level the card already has keeps working. Looking for a new level is switched off for now and comes back with an update.

**PXA Enhance.** Picks tested settings for your card and model at server start.

**PXQN quants.** Smaller files at the same quality class, made with the encoder in Control.

**PXA Zoom Mini.** A small model by PXA Labs for code, tool calls and jobs with several steps, made for code in English. One card with 11 GB or more, 22.2 GB to download, needs PXA 6.0.1. Get it on the Models page in PXA Control, or at [PXA-Zoom-Mini-PXQS](https://huggingface.co/poisonxa/PXA-Zoom-Mini-PXQS). It is a PXQS file of Swift-Qwen4-35B-A3B by UkisAI (Apache-2.0). Thank you, UkisAI.

**PXA for OpenCode** (free). A plugin for the coding tool OpenCode: your PXA models show up there, and it remembers your project folder on your own PXA (with Save States switched on). It sees models started in PXA Control or with `/pxa-model`, not one started with the `pxa` command in a terminal. [How to install](opencode/README.md).

**Plugins.** New capability arrives as plugins. The spec and manifest schema are in [plugin-api/](plugin-api/).

</details>

<details>
<summary><b>Good to know in 6.3</b></summary>

- Long chats that go on in Horizon keep drafting. The same holds when you switch the long memory on yourself, as long as one chat writes at a time. On one GTX 1080 Ti drafting still rests while a chat goes on in long memory, so writing is slower there.
- Qwen4 35B on two Tesla P100: Both cards work together with the 12.95 GB file called `16GB-card-best-quality-needs-6.0` (the fastest), with the 18.59 GB file for two cards, and now also with the one-card files that have `needs-6.0.1` in the name. In PXA 6.2 those still start the usual, slower way.
- PXA Hydra on two Tesla P100 or two Tesla V100 is for one chat at a time, up to 65,536 tokens, on Linux or Docker, with both cards free and able to read each other's memory, in a PC with 32 GB of memory or more. On two P100 it drafts from the text of the chat. A chat that outgrows that window goes on by itself with 262,144 tokens, on one of the two cards. That change is one wait of about two and a half minutes and needs about 24 GB of free PC memory. Behind it PXA Hydra keeps drafting, but writes slower than on both cards: about 75 tokens a second, with P100 and with V100 cards. Two chats at once (`--np 2`), or `PXA_SW_PAIR_ENGINE=0` in front of the start command, run the usual way: slower writing, a window of 131,072 tokens. The Windows package always takes the usual way.
- PXA Hydra on one Tesla P100: the fast way is for Linux and Docker, for one answer at a time, with about 24 GB of free PC memory and a processor with AVX2. It reads a new long text at about 841 tokens a second, as in 6.2.
- PXA Hydra on one 32 GB V100 drafts from the text itself, so it writes faster where text repeats, for example when it changes a file.
- The RTX engine and network drives (Windows): a model that comes in several files and lies on a network drive runs on the usual engine. Put it on a drive inside your PC to use the RTX engine.
- Windows: Save States and Long memory start switched off. The fast engine for two cards is for Linux and Docker. Windows was tried on Windows 11. The RTX engine measurement on one RTX 3080 Ti is in [docs/RTX.md](docs/RTX.md).
- Anibal in the Store for Linux, Docker and Windows, PXA Hive Lite for Linux and Windows.
- If something is worse than in 6.2.0, go back. Linux: Control, Update, **Go back to 6.2.0**. Windows: close Control and run `powershell -ExecutionPolicy Bypass -File install-pxa.ps1 -Version v6.2.0`. Docker: `docker stop pxa-6`, then `docker start pxa-6-old`. Compose users: set `PXA_VERSION=v6.2.0` in `.env` and run `docker compose up -d`.
- Pictures and very long chats: with the picture part loaded, a chat with Qwen4 35B holds up to 65,536 tokens on a 16 GB card. For longer chats start without the picture part.
- More: [docs/FEATURES.md](docs/FEATURES.md). Known issues are listed in `docs/KNOWN-ISSUES.md` in the package and on the support desk.

</details>

## How we differ

1. **Old datacenter cards are built and tested here.** P100 and V100 are the cards we build and test on, not an afterthought.
2. **Numbers with their method.** Card, model, quant, version and prompts are in [measurements/6.0.0.md](measurements/6.0.0.md), which compares PXA 5.1.0 with PXA 6.0.0 on the same machine. A row comes off if a newer build no longer reproduces it.
3. **A free core with supporter rewards.** Nobody has to donate and the engine is for everyone. Donations fund the testing and the releases, and come back as coins you use for supporter rewards.

## Repository

| Path | What |
|---|---|
| `docs/` | install, Mem Boost, FAQ, troubleshooting, how we measure, release notes, the RTX engine |
| [`docs/RTX.md`](docs/RTX.md) | The RTX engine: the card we measured, the file, the PC memory, the switch and what we did not try |
| [`docs/FEATURES.md`](docs/FEATURES.md) | How to use every feature: what it does, the clicks in PXA Control, the command line, and how to turn it off. Also at https://pxa.pxanetwork.com/features/. |
| [`opencode/`](opencode/README.md) | PXA for OpenCode, our free plugin, with its own licence in `opencode/LICENSE.md` |
| `docker/` | the Compose file and its `.env` example |
| `plugin-api/` | plugin spec and manifest schema |
| `measurements/` | `5.0.0.md`, `5.0.1.md`, `6.0.0.md`, `6.0.1.md` (PXA Zoom Mini): the published numbers, with their method |
| `LICENSE` | MIT, for the docs and plugin API |
| `LICENSE-PXA-BINARY.md` | terms for the PXA binaries |

The PXA programs in the release packages, PXA Control included, are compiled binaries under LICENSE-PXA-BINARY.md; licence notices of the open source parts are in the file NOTICE.md inside every download.

## Community

[Discord](https://discord.pxanetwork.com) · [Leaderboard](https://benchmarks.pxanetwork.com) · [Reddit](https://www.reddit.com/r/PXANetwork/). Bug reports: Discord support desk or an issue here (card, driver, version, log).

Run the benchmark in PXA Control (Benchmarks > Run benchmark), open Share your rig's speed, and post the image or the copied text in our benchmarks channel on [Discord](https://discord.pxanetwork.com), from the Discord account you linked in Control (Store > Link Discord). You get the Benchmarker role and our supporter models, once per Discord account and once per computer.
