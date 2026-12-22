# Performance notes

What has been investigated on the engine's speed and memory, what it gave, and what was left out and
why. The newest investigation comes first. Add to this file when an investigation ends, also when
nothing is merged: the dead ends are the part that is otherwise lost. The rules for this kind of
work are in `AGENTS.md`.

## 2026-12-22 – four or six live threads in the app

The app uses logical processors − 2 threads in live (at most 6) and − 1 in batch: 6 and 7 on a
4-core laptop with 8 threads. Tested against 4 and 4 in Ripsa itself (app main `b029ac6e`, engine
v1.9.6-11, Zenbook i5-8250U, Windows 11, Balanced, Pianissimo q4_0 on the CPU). One build that
read the thread counts from a file, the app restarted before each round, orders balanced.

Compute per live call, ms, one value per round:

| | 6 threads | 4 threads |
|---|---|---|
| Battery, no meeting | 310 311 343 529 616 623 625 628 631 637 (mean 525) | 304 305 312 356 388 394 409 413 425 454 (mean 376) |
| Battery, Zoom meeting | 489 393 | 442 480 |
| AC, no meeting | 162 160 160 158 | 178 176 178 176 |
| AC, Zoom meeting | 180 185 181 | 197 203 204 |

- **Battery without a meeting: 28 % less compute with 4 threads.** With 6 threads most rounds ran
  in a slow state for the whole round, about twice the time and twice the CPU use. With 4 threads
  no round was above 454 ms. The cause of the slow state is unknown. In the last twelve rounds the
  median time to final text was 3.3 s with 6 threads and 2.9 s with 4 (mean of the medians).
- **Battery with Zoom: no clear difference.**
- **AC: 4 threads cost about 11 %**, 17-19 ms per call, with no visible effect on time to text.
- **Batch should keep 7 threads.** On battery 4 threads took 5 % longer without a meeting and 9 %
  longer with Zoom (bench tool, four runs each, same token hashes).
- The bench rhythm (3-13 s windows every 2 s) had shown 23 % on battery. The app's short calls
  give another picture per round but a similar mean.
- Not tested: a T490, other processors, Linux, English.
- Plugging in the charger starts Windows' automatic maintenance (WinSAT, defragmentation, component
  cleanup). It disturbed two rounds, which are left out. Wait until it is done before measuring.

Scripts and raw results are in `~/parakeet-perf/t490/threads/`.

## 2026-12-22 – the wait change in a real Zoom meeting

The barrier change `ded6503f` (next section) was tested in the app: Ripsa 0.4.28-alpha.3 built
twice for Windows (clang-cl), with engine `3d936573` (A) and `ded6503f` (B). Zenbook (i5-8250U,
Windows 11, Balanced), Zoom app with one lecturer on video, Online, Live, Pianissimo q4_0 on the
CPU, six threads, five minutes per round in the order A, B, B, A. The sender restarted before
each round, so every round has the same part of the lecture.

| | A | B |
|---|---|---|
| AC, compute per call | 178, 177 ms | 200, 202 ms |
| AC, spoken word to final text, median | 2.35, 2.22 s | 2.37, 2.27 s |
| AC, the same, p90 | 3.29, 3.24 s | 3.31, 3.35 s |
| Battery, compute per call | 393, 443 ms | 383, 444 ms |
| Battery, spoken word to final text, median | 2.60, 2.63 s | 2.70, 2.67 s |
| Battery, the same, p90 | 3.49, 3.66 s | 3.49, 3.54 s |

- On AC, B needed about 13 % more compute, in both rounds and in every 30-second checkpoint.
  On battery there was no difference beyond the variation between rounds. Time to final text did
  not improve in either case. The meeting is not the sustained load the change was made for.
- One B round on battery lost a sentence of about three seconds that the other seven rounds have.
  It happened once and the cause is unknown.
- Batch with Zoom running, bench tool, seven threads: no clear difference on AC or on battery
  (battery 2959 ms per call for A, 2904 ms for B, four runs each), same token hashes.
- The app's live calls average 2.4 s of audio, about one per second. The bench rhythm used before
  (3-13 s windows every 2 s) showed only 1.5 % in the same meeting. With 2.4 s and 6 s clips the
  first call of a run was about 5-7 % slower with B and the following calls 1-2 %. That points
  towards short calls after a pause but does not explain the whole 13 %.
- Not tested: English, four threads, Zoom together with other heavy programs.

The change was reverted on main after this test. Ripsa pins v1.9.6-11 (`b553a5ea`), which never
had it. Scripts and raw results are in
`~/parakeet-perf/t490/zoomab/`. New live measurements should include calls of 2-3 s, one per second.

## 2026-12-22 – CPU workers waiting on a busy laptop

Reverted on main after the meeting test above. The text below describes the change as it was.

The app decides how many threads to use. At a barrier the engine waits for all workers
to finish the current operation. A worker that yields can immediately get the CPU back
while the worker it needs is still waiting to run. After a short spin it now sleeps on the
pool's condition variable until the last worker arrives. The change to `ggml_barrier`
(35 lines added, 8 removed) applies to the native thread pool on x86-64 Windows and Linux
with at least four active workers.

The first tests (`d7cd9b6c` against v1.9.6-10) saved 35–43 % per call on the i5-8250U on AC
with continuous competing work. The same patch rebased onto `3d936573` is `ded6503f`. Both
sides of the new comparison include the AVX2 kernels `601ba0a7` and `b553a5ea`.

Whole calls in ms on the Zenbook (i5-8250U, Windows 11, Balanced, AC, clang-cl). With three
other busy processes in live or two in batch, nine threads compete for eight logical processors.
Each build ran twice in opposite orders. Token hashes including timestamps and probabilities
matched in each comparison with Pianissimo and Parakeet TDT 0.6B v2, both q4_0.

| Model and mode | Workers | Other busy processes | Main | With sleep | Time saved |
|---|---:|---:|---:|---:|---:|
| Swedish live | 6 | 0 | 377.4 | 377.5 | 0.0 % |
| Swedish batch | 7 | 0 | 1636 | 1631 | 0.3 % |
| Swedish live, every 2 s | 6 | 3 | 855 | 514 | 39.9 % |
| Swedish batch | 7 | 2 | 3967 | 1896 | 52.2 % |
| English live | 6 | 3 | 836 | 534 | 36.1 % |
| English batch | 7 | 2 | 3635 | 1844 | 49.3 % |

Each live run used ten overlapping windows growing from 3 s to 8–13 s. Each batch run used
31, 32 and 32 s. Calls ran back to back except for the paced test. In that test the 13 s
window took 1306 → 780 ms. Dropping the first call of each run still gave 36 % less time.
With short bursts of background work averaging 0.4 logical processors, Swedish live was
effectively unchanged (458 → 460 ms). Sustained CPU contention is where this helped.

To separate the effect of the wait from the effect of a thread cap, we also ran both builds
with four and six threads, Swedish live, back to back on the same laptop on AC (ms per call).

| Other busy processes | Main, 4 | Main, 6 | With sleep, 4 | With sleep, 6 |
|---|---:|---:|---:|---:|
| 1 | 541 | 487 | 554 | 501 |
| 3 | 703 | 864 | 729 | 564 |

With one competitor, six threads on main were fastest. With three, capping main at four
helped, but six with the new wait was faster still. At four threads the change cost 2.5–3.7 %.
The app's thread policy is unchanged.

On Linux (i5-11400F, AVX2, release image GCC 13.3, both the engine and load limited to four
cores and eight logical processors), the change saved 45–57 % in live and 42–45 % in batch
under that load. Without added load, live calls took 1.6–2.5 % longer and batch was within
1.1 %. These are engine timings with synthetic load. The tests did not measure a meeting,
time to visible text or the effect of this change on battery.

Shortening the spin while continuing to yield did not fix the Windows stalls. The pool's
existing condition variable gave similar results to Windows WaitOnAddress without a new
dependency. Sleeping hurt smaller worker groups in early tests. On the Galaxy A53 with two
threads, live took 7.5 % longer and batch 3.2 % longer. The final change leaves the ARM
barrier instructions unchanged. Two and three workers on x86 also keep the previous wait
loop. Test logs and scripts are in `~/parakeet-perf/t490/main/`.

## 2026-12-22: the x86 CPU path on four-core laptops

The question was what more can be done for laptops like the ThinkPad T490 (i5-8365U, 4 cores,
8 threads, AVX2, Windows 11), with the same models. The test machine was a laptop of the same
generation (i5-8250U, "the Zenbook"). Compared against v1.9.6-10 (`b5a3673d`).

### Where the time goes

Profile of v1.9.6-10 on the i5-8250U, Swedish model, 6 threads in live and 7 in batch, share of the
time in the graph:

| | live | batch |
|---|---|---|
| q4_0 matmul through the repacked kernels | 75 % | 70 % |
| of which the gemm (four columns at a time) | 64 % | 59 % |
| of which the gemv (one column) | 4 % | 1.2 % |
| of which quantizing the activations | 1.3 % | 1.9 % |
| f32 matmul (attention) | 7 % | 12 % |
| add | 3.2 % | |
| cont (copies) | 2.2 % | |
| q4_0 matmul that is not repacked (the joint, 8198 rows) | 1.5 % | 1.3 % |
| sigmoid, ssm_conv, norm, silu | 1.2–1.4 % each | |

About 5 % of a live call is spent inside the repacked matmul without being in a kernel or in the
quantization, most likely threads that are done waiting for the others; it was not broken down
further. The gemv gets the decoder's matrices (one column) and the one to three columns the gemm
leaves over when the frame count is not a multiple of four, roughly half each by multiply-adds
(estimated from the frame counts, not measured).

### What was merged

Both give the same floats as before, bit for bit, and the same token hashes end to end.

- `601ba0a7`, a new AVX2 gemm for builds without VNNI. The activations go into `maddubs` as unsigned
  bytes and are broadcast once for three groups of eight rows; the weights are unpacked to signed
  bytes in a buffer that stays in L1 and are used as memory operands. 26 uops per block, column and
  eight rows instead of 35 (GCC) to 39 (clang).
- `b553a5ea`, a new AVX2 gemv for the same builds, with nine multiplies per block and eight rows
  instead of sixteen.

Whole calls on the i5-8250U, Windows, clang-cl, old → first commit:

| | on AC | on battery |
|---|---|---|
| live, 6 threads | 439 → 400 ms, −8.9 % | 752 → 687 ms, −8.6 % |
| live, 4 threads | 431 → 384 ms, −10.7 % | 713 → 632 ms, −11.4 % |
| batch, 7 threads | 1619 → 1478 ms, −8.7 % | 2751 → 2544 ms, −7.5 % |

English: −9.6 % live, −8.8 % batch. In the app's live rhythm (a call every 2 s, on AC) the package
draws 6.6 W instead of 7.6 W. The second commit adds −1.1 to −2.4 % in live and −0.8 % in batch
(measured on battery). The commit messages have the other machines and compilers.

### What bounds these kernels now

- **Intel 6th to 10th generation** (two ports for vector integer multiplies): the gemm runs at
  8.1–8.7 cycles per block, column and eight rows (i5-11400F with haswell flags), bound by the two
  load ports and by ports 0 and 1. Little is left in this formulation.
- **Haswell and Broadwell** (one such port): old and new gemm both take about 11–12 cycles, because
  the nine multiplies per block bound both. The gemm gives −0.3 to −1.3 % there and the gemv
  another −0.7 to −1.8 % (Xeon E3-1231 v3). Kernel work of this kind will not help that generation.
- **Builds with VNNI** (the icelake and alderlake variants) keep the kernels they had. `dpbusd`
  needs 18 uops with either layout, and the new layout was 1.1–2.2 % slower end to end on an
  i5-11400F.
- **AVX-512 without VNNI** (skylakex): −3 % from the gemm, −2 % in live from the gemv.
- **GCC** needs `optimize("no-tree-ter")` on the gemm's inner function. Without it GCC 13 and 16
  move the adds of a block behind its 24 multiplies and spill them: 12–13 cycles, slower than the
  old kernel's 9.5–10.1. `-fno-tree-reassoc` does not help, and empty `asm` barriers made it worse.
- **MSVC** (the fallback compiler of the Windows build) compiles the new gemm to the old speed.
  Why was not looked at; the release uses clang-cl.
- **AMD** is not measured. Whether it gains should depend on the multiplier ports in the same way.

### Tried and dropped

All of these are bit-identical variants of the gemm, timed alone on the i5-8250U (old kernel = 1.00).
The one merged ("H": weights of one set of row groups stay in L1, columns pass in tiles of 128,
blocks in slabs of 12) reaches 1.21–1.26 on four threads and 1.24–1.25 on six.

- **Weights of all row groups of a thread's rows unpacked per slab** ("G"): 1.07–1.14. For 176 rows
  that is 84 kB of unpacked weights passing through L1 for every group of four columns. The
  unpacked weights take more than twice the room of the packed ones and have to stay in L1 while
  the columns go by, which is why the merged kernel takes three row groups at a time.
- **Turning the activations into unsigned bytes once per row group** instead of once per slab and
  tile ("E"): about 8 % slower than the merged one.
- **A converted copy of all activations** ("D"): as fast, but needs a scratch buffer of the size of
  the activations per thread. The merged kernel keeps everything on the stack (67 kB).
- **Slab of 16 blocks**: 1.30–1.34 on one thread and 1.25–1.26 on four, but 1.14–1.17 on six, when
  two hyperthreads share the 32 kB of L1. Slab of 8: 1.20–1.25. A slab of 32 fills L1 on its own.
- **Two add chains per row group**: clang then runs out of registers and spills a float sum.
- **Arrays of vectors for the sums**: GCC and MSVC keep them in memory. Named variables are needed.
- **The new layout with `dpbusd`**: no gain, see above.

### Not done

- **The leftover columns through the gemm** (padding them to a group of four). The gemv should be
  about 2.3 % of a live call after the new kernel, half of it leftover columns, so this is worth
  about 1 % (estimates). It needs changes in ggml's generic driver (`forward_mul_mat` in
  `repack.cpp`: quantizing the tail as an interleaved group, and three more rows in the work
  buffer), which is upstream code.
- **A gemv with `dpbusd`** for the VNNI builds, where the old gemv still runs. A new one is
  probably about twice as fast there too. Not written; AVX-VNNI cannot run on the machines at hand.
- **Sixteen rows per vector** (16-bit lanes), which would save the widening multiply, one of nine,
  on Haswell. It costs shuffles and a narrower input range (an activation of −128 could overflow).
  At most 10 % of the kernel on a generation that is not the target.
- **Sharing the broadcasts between row groups in the gemv**: it is bound by the execution ports,
  not by the loads; at most 0.3 % of a call.
- **The rest of the profile**: the f32 matmul (see 2026-12-20), the small ops, and the waiting
  inside the matmul were not touched this time.
- **The README's tables** compare against upstream and were not measured again.

### Threads and power: findings for the app

The app chooses the thread count (logical processors − 2 for live, at most 6; − 1 for batch), so
nothing here was changed. Measured on the i5-8250U with the first commit, ms per call:

| threads | live rhythm, AC | live rhythm, battery | batch, AC | batch, battery |
|---|---|---|---|---|
| 7 | | | 1478 | 2613 |
| 6 | 402 | 673 | | |
| 5 | | | | 2735 |
| 4 | 385 | 516 | 1478 | 2378 |
| 3 | | 474 | | 2212 |
| 2 | | 635 | | |

- Hyperthreads add nothing to this workload: the kernels give the same total throughput on 4, 6
  and 8 threads.
- On battery Windows holds the package near 11 W in sustained work (30 W on AC), which makes every
  call about 1.7 times slower. In the live rhythm the CPU clocks its bursts higher the fewer
  threads are active: peaks of 134 % of the nominal clock at 6 threads, 145 % at 4, 180 % at 3.
- With background load on battery the picture is mixed. With three processes that each keep a
  logical processor busy: 1393 ms at 6 threads, 1146 ms at 4. With one such process: 807 ms at 6,
  929 ms at 4. Runs vary by about 8 %.
- The later barrier tests above cover background load on AC with both kernels and calls back to
  back. A thread cap at the number of physical cores is a candidate to evaluate in the app's
  own meeting test, on battery and on AC.
- On AC, calls back to back heat the CPU to 95 °C and batch calls slow by about 13 % within 20
  calls. The live rhythm stays near 65–70 °C and has no wake-up penalty.
- Raising the process's quality of service on battery did not change the compute time. The model
  loaded in about 355 ms with it and about 780 ms without.

### How it was measured

- Old and new run in turn, in both orders, over several rounds, and every pair must give the same
  token hash. Kernels are also compared alone: two builds of the CPU backend loaded side by side
  and fed the same blocks, bit for bit over thousands of shapes around every boundary.
- The kernel alone is the steady signal; the whole call is the number that decides.
- On the laptop, state the power source with every number. Calls back to back heat the CPU
  within a run (batch calls slow by 5–13 %), so compare in both orders; the live rhythm is steadier.
- The development server is a Haswell and is noisy. Use the best time per call over several rounds
  there, and run nothing else of your own meanwhile: a zip or an rsync showed up as runs 10–25 %
  slower.
- Time GCC builds with the release image's GCC 13, not only the host's compiler. Compilers differ
  by more than the change: the old gemm is 39 uops with clang and 35 with GCC.
- Uops per block came from hardware counters (`perf_event_open`) around the kernel alone.
- The tools are outside the repo, in `~/parakeet-perf/t490b/` on the development server, with a
  `HANDOVER.md` that lists them.

## Earlier investigations, in short

- **2026-12-21, peak memory.** The first encoder convolution runs in slices on the CPU: 12–24 %
  lower peak memory, same output. Merged as v1.9.6-10.
- **2026-12-21, fallback kernels.** An SSE2/SSSE3 q4_0 dot product for x86 without AVX and a
  tinyBLAS path for ARM without dotprod exist uncommitted in a worktree, bit-identical. They help
  only CPUs that do not reach three times real time anyway, and two measurements were missing.
- **2026-12-21, Windows compiler.** clang-cl with `-ffp-contract=off` instead of MSVC: 9–15 % less
  time on the i5-8250U with identical output. Adopted in the app's build. Without the flag clang
  fuses multiply-adds and the text changes slightly.
- **2026-12-21, the Vulkan path.** Keeping the encoder scheduler between calls gave 15 % in live on
  an RTX 3060 Ti and nothing on an Intel UHD 620: not merged, it helps no slow device. An on-disk
  pipeline cache gives nothing, the drivers already cache. On the UHD 620 the q4_0 matmul shader is
  88–92 % of the time and runs at the same rate as plain f32 matmuls there, so that GPU is at its
  hardware rate, about a quarter of the same laptop's CPU.
- **2026-12-20, f32 matmul.** Skipping the half of the relative-position scores that is never read
  (107 lines) gives 1–3.5 % per call; a larger rewrite of tinyBLAS's tile kernel (about 460 lines)
  gave 2 % on a phone, 4–8 % on a Linux desktop and 6–13 % on Windows with MSVC, whose problem was
  an accumulator array kept in memory. Not merged: too little for the size of the change. With
  clang-cl most of the Windows part should already be gone; that was not measured again.
