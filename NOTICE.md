# NOTICE

PXA is made by PXA Network (https://pxanetwork.com). This file lists the third-party software that is part of, or
shipped with, an official PXA package (the Linux tarball, the Docker image, the Windows package), with the licence
text each one asks us to carry. PXA's own terms are in `LICENSE` (the open engine source, MIT) and
`LICENSE-PXA-BINARY.md` (the PXA programs as we publish them in binary form). The PXQN library has its own terms in
`LICENSE-ggml-pxqn.txt`. The short copyright list that older packages carried is still in `NOTICE` and
`THIRD-PARTY-NOTICES.txt`; everything in them is repeated below.

## 1. The engine: llama.cpp and ggml (MIT)

Code from these projects is in the engine and in the binaries and libraries we ship. Their licence, in full:

```
MIT License

Copyright (c) 2023-2026 The ggml authors
Copyright (c) 2023-2024 The llama.cpp authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 2. Other MIT-licensed work in the engine

One further copyright line applies to parts of the engine, under the same MIT text as section 1
(with the holder below in place of the lines in section 1):

- Copyright (c) 2026 WebWalker3D

## 3. The PXQN library (closed)

`libggml-pxqn.so` and `ggml-pxqn.dll` contain Monocypher 4.0.2, Copyright (c) 2017-2023 Loup Vaillant and
Fabio Scotoni, Copyright (c) 2017-2019 Michael Savage, licensed BSD-2-Clause OR CC0-1.0. The library's own terms
are in `LICENSE-ggml-pxqn.txt`.

## 4. PXA Control and its web pages

PXA Control, its built-in plugins and its chat page are written by PXA Network and run on the Python standard
library. What else is inside them:

| part | where | licence |
|---|---|---|
| KaTeX 0.16.22 (maths display in the chat page) | the chat page's maths display (its own `LICENSE` and font files sit beside it) | MIT |
| gguf-py (GGUF reader/writer used by the converter) | the converter's GGUF module | MIT, with the llama.cpp / ggml copyright lines of section 1 |
| vLLM sidecar and the PXQ4 plugin | the vLLM sidecar image and the PXQ4 plugin | Apache License 2.0; the notice and the list of changed files travel with the plugin |
| Speech test sound (`question.wav`) | the speech service's test files | Apache License 2.0 (see the `LICENSE.txt` beside it) |

KaTeX, in full:

```
The MIT License (MIT)

Copyright (c) 2013-2020 Khan Academy and other contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### Python packages baked into the Docker image

The Encode tab (model conversion) uses the packages in `requirements-convert.txt`, which the Docker image carries.
The licences below are the ones each project declares in its published package metadata (PyPI, read 2026-12-07);
read the licence file inside each package for the full text.

| package | declared licence |
|---|---|
| torch 2.2.2 | BSD-3 (BSD License) |
| numpy 1.26.4 | BSD License (3-clause text in the package) |
| sentencepiece 0.2.0 | Apache Software License (Apache) |
| transformers 4.x | Apache 2.0 |
| protobuf 4.x | 3-Clause BSD |
| safetensors | Apache Software License |

### pystray (Windows tray icon)

pystray 0.19.5 is licensed under the GNU Lesser General Public License v3 (LGPLv3). It ships as plain `.py` source
files beside the compiled Control build, never compiled into it, so it can be replaced. Its licence texts
(`COPYING` and `COPYING.LGPL` from the package) sit with it in the package layout.

### Installed on demand by the user, not part of the PXA package

Voice features install these packages with pip at the user's own request (PXA Control's speech setup). PXA
does not ship them. Each keeps its own licence, as declared in its package metadata:

| package | declared licence |
|---|---|
| kokoro-onnx 0.6.1 | MIT |
| onnxruntime | MIT License |
| phonemizer | GNU General Public License v3 or later (GPLv3+) |
| espeakng-loader 0.2.4 | declares no licence in its metadata |
| pywhispercpp 1.5.1 | MIT |

## 5. Runtime libraries inside the packages

| library | where | licence |
|---|---|---|
| CUDA runtime (`libcudart`), cuBLAS (`libcublas`, `libcublasLt`) | `lib/` in the tarball and image, next to the engine in the Windows package | redistributed under the NVIDIA CUDA Toolkit licence agreement |
| NCCL (`libnccl`) | `lib/` in the tarball and image | BSD-3-Clause, Copyright (c) NVIDIA CORPORATION |
| GCC runtime (`libstdc++`, `libgomp`) | `lib/` in the tarball and image | GPL-3.0 with the GCC Runtime Library Exception |
| Microsoft Visual C++ runtime | Windows package | redistributed under the Microsoft Visual Studio terms for distributable code |

The NVIDIA display driver is not included; install it from NVIDIA.

## 6. The Docker image

The image is assembled from the release tarball on an Ubuntu 24.04 base, with curl, ca-certificates, libgomp1, python3 and pip
from the Ubuntu archive, plus the Encode packages listed in section 4. Those packages keep their own licences; each package's copyright file is in
`/usr/share/doc/<package>/copyright` inside the image. The PXA files in the image are the tarball's, byte for byte,
including this file and `LICENSE-PXA-BINARY.md`, and they are also copied to `/licenses/` in the image.

## 7. Names

"PXA", "PXA Network" and "PXQ" name this project and its maker. The MIT licence grants rights to the software; it
does not grant permission to use these names to endorse or promote derived works. Factual reference to the project,
including saying that a work is derived from it, is fine.
