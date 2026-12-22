# parakeet.cpp

NVIDIA Parakeet TDT speech recognition and Silero voice activity detection in C/C++, on top of [ggml](https://github.com/ggml-org/ggml).

This is a fork of [whisper.cpp](https://github.com/ggml-org/whisper.cpp) v1.9.6, which added Parakeet support in `src/parakeet.cpp`. The fork keeps that file and the Silero VAD, removes the Whisper models and everything that only served them, and makes the Parakeet path faster on GPUs and on phones.

It is not affiliated with NVIDIA, with the whisper.cpp project, or with other projects named parakeet.cpp.

## What is here

- `src/parakeet.cpp`, `include/parakeet.h`: the Parakeet TDT model (encoder, prediction network, joint, greedy TDT decoding, token timestamps).
- `src/parakeet-phrase-boost.cpp`: phrase boosting for the decoder, ported from transcribe.cpp.
- `src/parakeet-vad.cpp`, `include/parakeet-vad.h`: the Silero VAD (`parakeet_vad_*`), moved out of whisper.cpp's `src/whisper.cpp`.
- `ggml/`: the tensor library, as vendored by whisper.cpp, with two small changes listed below.
- `examples/parakeet-cli`, `examples/parakeet-quantize`, `examples/parakeet-vad-speech-segments`.
- `models/convert-parakeet-to-ggml.py`: converts a `.nemo` checkpoint to the ggml format.
- `build-xcframework.sh`: builds `parakeet.xcframework` for Apple platforms.

One library, `parakeet`, holds both the model and the VAD.

## Build and run

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_LLAMAFILE=ON
cmake --build build -j

# convert and quantize a model (needs the Python packages in models/requirements-parakeet.txt)
python models/convert-parakeet-to-ggml.py --model parakeet-tdt-0.6b-v2.nemo --out-dir models --out-name parakeet-v2.bin
./build/bin/parakeet-quantize models/parakeet-v2.bin models/parakeet-v2-q4_0.bin q4_0

./build/bin/parakeet-cli -m models/parakeet-v2-q4_0.bin -t 4 audio.wav
```

Add `-DGGML_VULKAN=ON` or `-DGGML_CUDA=ON` for a GPU; Metal is on by default on Apple platforms. `-ng` in `parakeet-cli` forces the CPU. Input is 16 kHz mono WAV.

`GGML_LLAMAFILE=ON` matters: without it the f32 matrix products in the encoder take the slow path on CPU.

### One binary for many x86 CPUs

A build with `-march=native` does not run on older CPUs, and a build for plain AVX2 leaves newer ones slow. ggml can instead build the CPU backend once per CPU generation and pick one when the program starts:

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_LLAMAFILE=ON -DGGML_NATIVE=OFF \
      -DBUILD_SHARED_LIBS=ON -DGGML_BACKEND_DL=ON -DGGML_CPU_ALL_VARIANTS=ON
```

The `libggml-cpu-*` libraries must then ship next to the program. It is as fast as `-march=native`, and on an AVX-512 CPU much faster than a build fixed to AVX2; see [Measurements](#one-binary-for-many-x86-cpus-1).

Run under Intel SDE it picks the matching library for Nehalem, Sandy Bridge, Haswell, Skylake-X, Ice Lake, Alder Lake and Sapphire Rapids, and gives the same text on each. On real machines (AWS, 2026-12-13) it picked `zen4` on an AMD EPYC 9R14 (Zen 4) under Linux and `icelake` under Windows, where MSVC builds no `zen4`; `haswell` on an EPYC 7R32 (Zen 2); `sapphirerapids` on a Xeon 8488C; and `skylakex` on a Xeon 8259CL whose hypervisor shows the guest only base AVX-512.

### Phrase boosting

Names and domain words the model rarely saw can be boosted: a text file with one phrase per line, `#` for comments.

```sh
./build/bin/parakeet-cli -m models/parakeet-v3-q8_0.bin --phrases phrases.txt --phrase-boost 3.0 audio.wav
```

Each token that continues a phrase the model has already begun gets the score added to its logit before the greedy pick, from the phrase's second token on; a match that breaks gives its bonus back (`parakeet_set_phrase_boost()` in `parakeet.h`, shallow fusion over an Aho-Corasick automaton, the same as in transcribe.cpp). The model has to start a phrase itself, so a name does not replace unrelated speech, and blank frames stay blank. Phrases also match with the case of their first letter flipped, Ö and Š included. Matching starts anew with each call, so a phrase split between two chunks of audio is not boosted. The default score is 3.0, as in transcribe.cpp.

On a Swedish fine-tune of v3 with 573 phrases it makes 31% fewer word errors on voice commands at the same speed; see [Measurements](#phrase-boosting-1).

## What the fork changes

Against whisper.cpp v1.9.6, all in `src/parakeet.cpp` unless noted:

- **Decoder on the CPU, also when the encoder runs on a GPU.** The prediction and joint networks run one small graph per step, hundreds per clip. On a GPU, dispatching each one costs more than computing it.
- **Positional projections cached between encodes**, on the GPU when there is one.
- **Relative position shift as a view** instead of a copy.
- **A thread pool that lives across graph computes**, and that is put to sleep when a call returns, so idle threads do not keep spinning.
- **Faster pre-encode on CPU**, contiguous Q for the attention content scores, mel filters that skip their zero bins, and scale and mask inside the softmax when the encoder runs on the CPU.
- **ggml.** tinyBLAS takes f32 matrix products of any size. CPU workers spin briefly at a barrier, then yield, following a patch in [transcribe.cpp](https://github.com/handy-computer/transcribe.cpp) that also adds the missing pause on MSVC. On x86-64 Windows and Linux with at least four active workers, long waits put workers to sleep until the last one arrives. This frees up CPU time when other programs are busy.
- **ggml Vulkan:** runs on Mali (Android) without crashing. It is slower than the CPU there, so it is not worth using.
- **ggml, MSVC:** with `GGML_CPU_ALL_VARIANTS`, a CPU with AVX-512 but without VBMI (Skylake-X, Cascade Lake) no longer loads a backend built with VBMI.
- **BatchNorm with eps.** The conformer convolution module divided by `sqrt(running_var)`; NeMo divides by `sqrt(running_var + 1e-5)`. Stock v3 has two channels with a near-zero running variance and barely notices, but fine-tunes can have hundreds, and then whole words disappear.
- **Phrase boosting** (above), and `parakeet_tokenize()` splits text with SentencePiece BPE merges instead of by longest match, so it gives the pieces the model writes.

## Measurements

Every figure is how much less the fork needs than what it is compared with, for the same work: less time, fewer word errors, less memory. 40% means the fork needs 60% of what the other one does. For ranges, the midpoint is used. Measured 2026-12-13 and 2026-12-14; the raw numbers and the setup are in the folded sections below each table.

### Speed

How much less time the fork takes.

| Machine | Backend | vs whisper.cpp | vs transcribe.cpp |
|---|---|---|---|
| Apple M5 | Metal | **43%** | **34%** |
| RTX 3060 Ti | Vulkan | **28%** | **40%** |
| RTX 3050 Ti Laptop, Swedish fine-tune, median / p90 | CUDA | not measured | **78% / 63%** |
| Intel i5-11400F (AVX-512) | CPU, 4 threads | **20%** | **8%** |
| Intel i5-11400F (AVX-512) | CPU, 6 threads | **21%** | **14%** |
| Apple M5 | CPU, 4 threads | **12%** | **67%** |
| Intel i5-8250U (AVX2, 2017 laptop) | CPU, 4 threads | **19%** | not measured |
| Intel i5-8250U (AVX2, 2017 laptop) | CPU, 8 threads | **23%** | not measured |
| iPhone 13 (A15), first run / sustained | in an app | **46% / 43%** | not measured |
| Galaxy A53 (Exynos 1280), first run / sustained | CPU, 2 threads, in an app | **41% / 54%** | not measured |

On x86 the quantized matrix products, which take three quarters of the time, are the same code in the fork and in whisper.cpp; the gain is in everything around them. Without phrases, on CPU the text is identical to whisper.cpp except where the [BatchNorm eps](#what-the-fork-changes) matters: 1 of 292 LibriSpeech test-clean transcripts with stock v3, a name that both get wrong.

<details>
<summary>Setup and raw numbers</summary>

All rows but the CUDA one: one 22 s English clip, parakeet-tdt-0.6b-v2. Time is mel + encoder + decoder, model load excluded, average of five clips after a warm-up, three rounds; ranges show the spread between rounds.

"whisper.cpp" is v1.9.6 (`96ec4d98`). "transcribe.cpp" is `fcdf11c` (release 0.6.0) with its own published GGUF models, so the quantization is not the same file format as ours: Q4_K_M there, q4_0 here. Each project was built with its default flags for the machine (`-march=native` on x86). The whisper.cpp and fork columns were measured in the same session per machine; the transcribe.cpp columns come from an earlier session the same day. The i5-8250U runs Pop!_OS 24.04 with GCC.

| | whisper.cpp | this fork | transcribe.cpp |
|---|---|---|---|
| Apple M5, Metal | 187–190 ms | 106–108 ms | 161 ms |
| RTX 3060 Ti, Vulkan | 88–90 ms | 64–65 ms | 107–108 ms |
| i5-11400F, 4 threads | 944–973 ms | 744–782 ms | 822–840 ms (Q8_0: 1 187–1 268 ms) |
| i5-11400F, 6 threads | 741–746 ms | 581–589 ms | 676–689 ms |
| Apple M5 CPU, 4 threads | 483–514 ms | 423–451 ms | 1 277–1 350 ms (Q8_0: 1 015–1 088 ms) |
| i5-8250U, 4 threads | 2 129–2 155 ms | 1 721–1 729 ms | |
| i5-8250U, 8 threads | 2 042–2 076 ms | 1 579–1 587 ms | |

Phones, times real time (higher is better), measured inside the app:

| | whisper.cpp | this fork |
|---|---|---|
| iPhone 13, first run / sustained | 20× / 20× | 37× / 35× |
| Galaxy A53, first run / sustained | 4.4× / 3.2× | 7.5× / 6.9× |

The iPhone baseline is the official v1.9.6 xcframework; the fork is built with `GGML_LLAMAFILE=ON`, so that row measures the flag and the code changes together.

The CUDA row is described under [Phrase boosting](#phrase-boosting-1) below: 113 ms median and 195 ms p90 for transcribe.cpp, 25 ms and 73 ms for the fork, both with phrases.

</details>

### Phrase boosting

| | WER | vs the fork without phrases | vs transcribe.cpp with phrases |
|---|---|---|---|
| this fork q8_0 + phrases | 7.0% | **31% fewer word errors** | **10% fewer word errors**, 6% less VRAM |

The BatchNorm eps fix alone gives 20% fewer word errors on the same model without phrases (10.2% against 12.7%). Before it, the model dropped "Tänd middagsbordet." entirely and cut "Vad blir det för mat i skolan i morgon?" to "Vad blir det för matisk?". whisper.cpp has no phrase boosting and was not measured here.

<details>
<summary>Setup and raw numbers</summary>

[KlangAI Pianissimo](https://huggingface.co/KlangAI/pianissimo-sv), a Swedish fine-tune of parakeet-tdt-0.6b-v3, on an RTX 3050 Ti Laptop GPU (4 GB). 144 short smart-home voice commands recorded in a home, 3 runs each, against human-reviewed transcripts; 573 phrases (device names, rooms, verb and device combinations). Each engine ran behind the same small Wyoming server, alone on the GPU, and the time is from the end of the audio to the transcript, so it includes the server.

"transcribe.cpp" is `cfa237c` with its phrase boosting and KlangAI's published Q8_0 GGUF. The fork's q8_0 and f16 files were converted from KlangAI's `.nemo` with `models/convert-parakeet-to-ggml.py`.

| | WER | exact (of 144) | median | p90 | VRAM |
|---|---|---|---|---|---|
| transcribe.cpp Q8_0 + phrases | 7.8% | 120 | 113 ms | 195 ms | 820 MiB |
| this fork q8_0 + phrases | 7.0% | 122 | 25 ms | 73 ms | 774 MiB |
| this fork q8_0, no phrases | 10.2% | 112 | 25 ms | 73 ms | 774 MiB |
| this fork f16 + phrases | 7.2% | 122 | 33 ms | 81 ms | 1 320 MiB |

</details>

### When the cores are busy

| | vs whisper.cpp |
|---|---|
| Windows (MSVC), 8 threads on 6 cores, 2 clips | **94% less time** |
| Linux, 6 threads on 4 cores, 2 clips | **84% less time** |
| CPU time burnt in the second after a call, 4 threads | **over 99% less** |

These are the cost of asking for more threads than there are free cores. The fork no longer stalls, but it is still slower than asking for the right number, so pick the thread count with care.

<details>
<summary>Setup and raw numbers</summary>

| | whisper.cpp | this fork |
|---|---|---|
| Windows (MSVC), 8 threads on 6 cores, 2 clips | about 260 s | 15 s (3.4 s with 6 threads) |
| Linux, 6 threads on 4 cores, 2 clips | 24.9 s | 4.0–4.2 s |
| CPU time burnt in the second after a call, 4 threads | 730 ms | 1 ms |

The Windows row and the CPU-time row compare against the fork before its thread changes, where the waiting code was still whisper.cpp's.

</details>

### One binary for many x86 CPUs

The [`GGML_CPU_ALL_VARIANTS`](#one-binary-for-many-x86-cpus) build from above, against other builds of the fork, 4 threads:

| | vs `-march=native` | vs fixed AVX2 build |
|---|---|---|
| i5-11400F (AVX-512) | same | **32% less time** |
| i5-8250U (AVX2) | same | same |

<details>
<summary>Raw numbers</summary>

22 s clip, 4 threads. i5-11400F: all variants 716–719 ms, `-march=native` 714–721 ms, fixed AVX2 1 056–1 061 ms. i5-8250U: all variants 1 773–1 774 ms, `-march=native` 1 770–1 777 ms.

</details>

Not measured: CUDA with stock models, AMD and Intel GPUs, x86 without AVX2, and energy on phones.

## Relation to whisper.cpp

The fork is rebased onto whisper.cpp releases. `src/parakeet.cpp` and `include/parakeet.h` stay at whisper.cpp's paths so that whisper.cpp's changes to them apply. The VAD is a copy of the relevant parts of whisper.cpp's `src/whisper.cpp`; the header comment in `src/parakeet-vad.cpp` lists which parts, so that whisper.cpp's fixes can be carried over.

## Licence

MIT, as whisper.cpp; see `LICENSE` and `AUTHORS`. Parakeet model weights are published by NVIDIA under CC BY 4.0 and are not part of this repository.
