---
layout: post
title: "Closing the Loop: A System for Finding and Fixing Kernel Performance Gaps in FlashInfer"
date: 2026-12-15 00:00:00 +0000
author: "Yunzhe Qiu, Brandon Zhang, Rajas Mhaskar, Kaustubh Rao, Jingfan Sun"
body_class: technical-blog
toc: true
comments: true
excerpt: "A pipeline that profiles real serving at kernel level and model level, turns each performance gap into a new kernel, a fused kernel or an upstream routing fix, and delivers it as a validated pull request."
---

FlashInfer's kernels sit underneath open-source inference engines such as vLLM and SGLang. When a model is served through one of those engines, a large part of its GPU time is spent in attention, GEMM, mixture-of-experts, sampling and normalization kernels, and many of those kernels come from FlashInfer. Making them faster makes every model that depends on them faster.

The difficulty is keeping up. Each new model family brings its own attention variant, its own quantization format and its own layer geometry. Each serving recipe turns that into a different mix of batch sizes, sequence lengths and data types. Each GPU generation changes which kernel design is fastest. The number of (model, recipe, GPU, shape) combinations that matter grows faster than a team can hand-tune kernels for them, and a kernel that was the best choice at release can fall behind without anyone noticing.

Over the last two months we built a pipeline that addresses this problem. It does two things:

1. **Finds the headroom.** It profiles real serving at two levels. At kernel level, it measures each FlashInfer kernel on the calls serving makes, against the best alternative implementation and against what the hardware could theoretically achieve. At model level, it profiles the whole serving run to target operations with the highest end-to-end impact—prioritizing significant kernel headroom or fusion opportunities while skipping those with minimal overall contribution.
2. **Closes the gap.** It turns each gap into a change (a new kernel, a fused kernel, or an upstream serve’s kernel routing fix), validates that change for correctness and performance, and delivers it as a pull request with its evidence attached.

Since mid-October the system has covered five GPU architectures, from Hopper to Rubin, and five model families, and it has produced 27 new kernels. This post describes how it is built: what it measures, how it decides that something is a gap, how a gap becomes a change, and what has to be true before that change is proposed.

## Design principles

Four decisions shape everything else.

- **Start from real serving.** Every measurement uses the calls that a published serving recipe actually makes, with their shapes, data types and frequencies. Synthetic shape grids are not used to decide what matters.
- **Measure the way serving runs.** Kernels are timed on the target GPU with cold caches, and under CUDA graph replay when the engine replays that call. A kernel that only wins in an eager microbenchmark does not count.
- **Compare against the hardware bound and the best alternative.** The hardware bound says how fast the operation could run on that GPU at all. The best alternative kernel, from an inference engine or another library, says how much of that speed is already achievable in practice. A new kernel is judged against both, not only against the existing FlashInfer kernel it replaces.
- **One evidence chain per change.** A proposed change carries the capture it came from, the correctness check and the performance comparison that backs its claim, all measured on the same commit.

## How the system is organized

<figure>
  <img src="/assets/imgs/closing-the-loop/pipeline.svg" alt="Serving recipes (model, engine, GPU, workload, concurrency) feed a capture stage that records library-call logs and GPU traces. Two sources read the captures: kernel-level profiling, which compares against other kernels and the hardware bound, and model-level profiling, which looks at GPU time by operation, fusion opportunities and single kernels against the hardware bound. Both feed one list of gaps (upstream kernel routing, new kernel, fusion), which passes through benchmark problem, kernel generation and integration, then validation of correctness, kernel performance and model performance, and ends in a pull request reviewed by maintainers.">
</figure>

*Figure 1. Two sources of gaps read the same captures and feed one path from gap to pull request.*

The system is a workflow graph. Each stage has a defined input and output, writes a structured record that is checked before the next stage starts, and can send work back to an earlier stage a bounded number of times when a check fails. Engineers start a run, choose which gaps to pursue, set the compute budget, and review every pull request; between those points the stages run without supervision.

## Capture

A serving recipe (model, quantization, engine, GPU, workload and concurrency) is first turned into a reproducible end-to-end benchmark. Running it produces two kinds of evidence:

- **A call log.** Every FlashInfer call with its tensor shapes, data types and scalar arguments, and how often each occurs inside the measured window.
- **A GPU trace.** A profile of steady-state serving steps, captured with Nsight Systems.

For operations whose time depends on the data and not only on the shapes, such as how tokens spread across experts or how long each request's context is, the system also records the input data so that benchmarks are realistic.

Logs from many recipes are consolidated into a catalog of operations and problem sizes, weighted by how often serving hit them. Representative sizes are selected from the catalog so that a few dozen cases stand in for hundreds of distinct shapes.

## Two sources of gaps

The system looks for gaps at two levels. Kernel-level profiling asks whether each individual call is as fast as it could be. Model-level profiling asks where a whole serving run spends its GPU time and what would change that.

### Source 1: Kernel-level profiling

The first source asks a narrow question about each kernel call in a real serving run: is this the fastest way to do this work on this GPU? It answers with two comparisons.

**Against other kernels.** For each representative call the system times three things on the target GPU: the implementation the recipe serves today, the fastest equivalent option already in FlashInfer, and the fastest equivalent kernel outside FlashInfer. Each one's output is checked against the served result. This shows where an engine's own kernel or another library is ahead, and where FlashInfer has no kernel for an operation at all.

**Against the hardware bound.** The same calls are compared with an analytical estimate of the best achievable time for that operation on that GPU, cross-checked by a second, independent performance prediction.

The per-call gap is split into two parts: time lost because a faster path already exists but is not the one being called, and time that only a better kernel can recover. Each case is then classified, so that short kernels already at their launch floor and cases already close to the bound are set aside, and work goes to the cases with real headroom.

### Source 2: Model-level profiling

The second source starts from a specific serving recipe and looks at the run as a whole. The GPU trace is broken down until nearly all GPU time is attributed to a named operation family. Adjacent small kernels are flagged as fusion candidates, since a fused kernel can remove launches and memory traffic that no single-kernel optimization touches. Expected gains are derated from isolated kernel speedup to end-to-end effect before anything is proposed.

Kernel-level profiling finds operations that are slower than they should be. Model-level profiling finds the ones that matter most to a given recipe, and the opportunities that only appear when several operations are looked at together.

Between them, the two sources produce three kinds of finding:

- **An upstream serve kernel routing gap:** FlashInfer already has the faster kernel, but the upstream engine does not call it. The fix is an integration or recipe change.
- **A kernel gap:** FlashInfer's best kernel trails an alternative or the hardware bound, or the kernel is missing.
- **A fusion gap:** several kernels that run back to back could be one.

Results accumulate in a long-term store. Every row records when it was measured and against which FlashInfer version, so a gap that has been closed, or a kernel that has fallen behind, shows up as a change over time.

## From gap to change

A gap that an engineer chooses to pursue goes through the same path regardless of which source found it.

**Build the problem.** The captured calls become a self-contained benchmark problem: a definition of the operation with a reference implementation, a set of workloads taken from the trace and weighted by serving frequency, and the measured baseline and target for each.

**Generate.** An automated kernel-generation search, driven by coding agents, looks for a faster implementation. Candidates are compiled and run on the target GPU, checked against the reference, and timed; only candidates that are both correct and faster survive. Partway through, the leading candidate is integrated and checked in place, so that a kernel that cannot ship is caught early. Where the kernel already exists and is simply not routed, this step is skipped.

**Integrate.** A generated kernel is specialized to the shapes it was built for, so it does not replace the general kernel. It ships as a `"specialized"` backend next to the existing ones. The `auto` backend selects it only for shapes on which it measured faster and uses the existing kernel everywhere else. A backend the caller selects explicitly is never swapped, and setting `FLASHINFER_SPECIALIZED_KERNEL_DISABLE=1` turns the specialized path off entirely.

## Validation gates

A change is proposed only after it passes these.

- **Correctness.** The new path must match the reference on the captured inputs. A kernel may not buy speed by lowering precision, approximating math or changing quantization, and a change measured on a serving run is also checked for model accuracy.
- **Performance.** The new build is benchmarked against the stock path and every equivalent backend to confirm the claim that motivated the change, at the level the claim was made. If the finding was that an operation could be faster, the operation is measured; if it was that a serving recipe could be faster, the recipe is measured. A kernel-level result is not presented as an end-to-end gain.
- **Freshness.** Review changes kernels, so the numbers in a pull request are re-measured on its final commit.

Each failure and its fix is recorded and folded back into the workflow's rules, so the same mistake is caught automatically the next time.

## What it has produced so far

### From kernel-level profiling

The table lists a few of the merged kernels as examples. Numbers are kernel-level timings on the GPU named, taken from the pull requests, and do not by themselves imply end-to-end speedups.

| Kernel | GPU | Speedup vs. best in FlashInfer | Found by | PR |
| --- | --- | --- | --- | --- |
| FP8 GQA context attention over paged KV | GB300 | 4.55× | vs. other kernels | [#9584](https://github.com/flashinfer-ai/flashinfer/pull/9584) |
| Block-sparse MSA decode | GB300 | 3.92× | vs. other kernels | [#9586](https://github.com/flashinfer-ai/flashinfer/pull/9586) |
| FP8 block-scale decode GEMM | RTX PRO 6000 | 3.01× | vs. other kernels | [#9571](https://github.com/flashinfer-ai/flashinfer/pull/9571) |
| FP8 decode GEMM with fused quantization | H200 | 1.52× | vs. other kernels | [#9583](https://github.com/flashinfer-ai/flashinfer/pull/9583) |
| Top-p renormalization, single launch | GB300 | 5–21× across targeted cases | vs. hardware bound | [#9598](https://github.com/flashinfer-ai/flashinfer/pull/9598) |
| Two-rank all-reduce + residual + RMSNorm | GB300 | 1.43–2.49× | vs. hardware bound | [#9736](https://github.com/flashinfer-ai/flashinfer/pull/9736) |

Routing gaps found the same way were closed upstream, with no new kernel. As one example, for MiniMax M3 in SGLang on GB300, switching the decode attention backend to a FlashInfer kernel that already existed raised median interactivity by 11–15% across the concurrency levels we measured ([sglang#47153](https://github.com/sgl-project/sglang/issues/47153), [sglang#47187](https://github.com/sgl-project/sglang/pull/47187)).

### From model-level profiling

These changes started from a serving recipe and were measured end to end on it.

- **MiniMax sparse attention (MSA) in vLLM on H200.** With FlashInfer's MSA kernels as the attention backend, an agentic-workload benchmark on MiniMax M3.1 Flash showed 8–20% higher throughput, 15–56% higher per-user interactivity (tokens per second per user) and 6–25% lower time to first token across concurrency levels from 1 to 24 ([#6140](https://github.com/flashinfer-ai/flashinfer/pull/6140), [#4324](https://github.com/flashinfer-ai/flashinfer/pull/4324), [vllm#66018](https://github.com/vllm-project/vllm/pull/66018)).
- **Qwen on RTX PRO 6000.** A fused GDN decode kernel improved end-to-end serving by up to 8% ([#4481](https://github.com/flashinfer-ai/flashinfer/pull/4481)).
- **GLM on GB300.** New fused mHC kernels improved end-to-end serving by about 7% ([#6789](https://github.com/flashinfer-ai/flashinfer/pull/6789), [#6790](https://github.com/flashinfer-ai/flashinfer/pull/6790), [#6797](https://github.com/flashinfer-ai/flashinfer/pull/6797)).

These measurements describe the stated model, recipe, GPU and load.

## What comes next

The system did what we built it for: it found gaps we would not have found by hand at this scale, and closed them with kernels that are now part of FlashInfer. Every change listed above started as a measurement on a real serving run and ended as a reviewed pull request. We will work with frameworks to ensure our developments get integrated upstream and that end-to-end perf gains in their production environments are observed.

New model families and new GPUs will keep arriving, and with each one a kernel that was the best choice at release can fall behind. The loop is meant to run each time that happens, so that FlashInfer's kernels keep pace with the models and hardware people actually serve, and we will keep extending it to more operations, engines and architectures. If a workload you serve is slow in a FlashInfer kernel, [open an issue](https://github.com/flashinfer-ai/flashinfer/issues) with the affected layers; that is the input the system starts from.
