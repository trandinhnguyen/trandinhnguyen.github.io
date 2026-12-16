---
title: "TensorRT-LLM: How It Works, and How It Compares with vLLM"
date: 2026-12-15T23:00:00+07:00
draft: false
description: "What NVIDIA's TensorRT-LLM is, what happens inside its runtime, the features that make it fast, and a like-for-like benchmark against vLLM on an RTX 4060 Ti."
summary: "A tour of TensorRT-LLM's runtime and key features, then a like-for-like serving benchmark against vLLM: two Qwen3 models on a single 8 GB consumer GPU."
tags: ["llm-inference", "tensorrt-llm", "vllm", "benchmark", "gpu"]
categories: ["machine-learning"]
ShowToc: true
TocOpen: true
lastmod: 2026-12-16T09:00:00+07:00
cover:
  image: "cover.png"
  alt: "TensorRT-LLM: how it works, and how it compares with vLLM"
  relative: true
---

I spent the last few weeks learning [TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) on a modest machine: an RTX 4060 Ti with 8 GB of VRAM, running under WSL2. This post collects what I learned: what the library is, how its runtime works, the features that matter most, and how it compares with vLLM when both get the same model, the same settings and the same benchmark client.

## 1. What TensorRT-LLM is

A trained model is only a file of weights. Turning it into a service that answers many users quickly takes a lot of engineering: batching requests together, managing GPU memory for the attention cache, picking fast kernels, quantizing weights, splitting big models across GPUs. TensorRT-LLM packages all of that for NVIDIA GPUs.

It does the same job as vLLM and SGLang. Its strengths are NVIDIA-tuned kernels, early support for new NVIDIA hardware and number formats (FP8, NVFP4), and close ties to NVIDIA's other tools: Model Optimizer for quantization, and Dynamo and Triton for large deployments.

Despite the name, current versions no longer compile models into TensorRT engines. Since release 1.2 the runtime is plain PyTorch with custom CUDA kernels underneath. You hand it a Hugging Face model name and it runs. Many tutorials online still show the old six-step `convert_checkpoint.py` → `trtllm-build` → engine workflow; with 1.2 and later, you can skip all of it.

{{< svgfig src="stack.svg" num="1" title="The stack" >}}
**You touch the copper row.** The server, the benchmark tool and your own scripts all go through the same `LLM` class, which feeds the PyExecutor loop (teal). Weights come from a normal Hugging Face checkpoint, or from one quantized ahead of time with NVIDIA Model Optimizer.
{{< /svgfig >}}

In practice there are three entry points:

```bash
# An OpenAI-compatible server on :8000
trtllm-serve Qwen/Qwen3-0.6B

# The Python API
python -c 'from tensorrt_llm import LLM; print(LLM("Qwen/Qwen3-0.6B").generate("Hello")[0].outputs[0].text)'

# Throughput / latency benchmarks and accuracy evals
trtllm-bench --model Qwen/Qwen3-0.6B throughput --dataset data.jsonl
trtllm-eval  --model Qwen/Qwen3-0.6B gsm8k
```

## 2. How it works: the PyExecutor loop

The `LLM` object tokenizes your prompt and puts a request on a queue. A **PyExecutor** runs on each GPU and repeats a short loop, once per decode step, for as long as there is work. Knowing this loop makes the logs, the tuning knobs and the source code much easier to follow.

{{< svgfig src="executor-loop.svg" num="2" title="One iteration of the PyExecutor loop" >}}
**One loop turn equals one decode step for every running request.** The CapacityScheduler checks whether a request's KV blocks fit, and the MicroBatchScheduler picks what goes into this forward pass under `max_batch_size` and `max_num_tokens`. The *overlap scheduler* (on by default) prepares step n+1 on the CPU while the GPU is still running step n.
{{< /svgfig >}}

Each turn of the loop:

1. **Fetch** new requests from the queue.
2. **Schedule.** The *capacity scheduler* decides which requests may run, based on free KV-cache blocks. By default it uses the `GUARANTEED_NO_EVICT` policy: a request is admitted only if the cache can hold its whole prompt *and* its maximum output. The *micro-batch scheduler* then fills the step up to `max_batch_size` requests and `max_num_tokens` tokens.
3. **Forward pass** through the model. Decode steps replay pre-captured **CUDA graphs**, so launching hundreds of small kernels costs almost nothing on the CPU.
4. **Sample** the next token for every request.
5. **Update & free:** append tokens, stream them out, and release the KV blocks of finished requests.

That no-evict admission rule in step 2 matters for tuning, as you'll see in the benchmark: if the KV cache is smaller than *concurrency × (prompt + output)*, requests wait in the queue instead of running.

## 3. Notable features

Most of the speed comes from three ideas that all modern serving engines share. TensorRT-LLM implements all three with its own kernels.

### In-flight batching

With static batching, a batch waits until its longest request finishes, so short requests leave their slots idle. In-flight batching (also called continuous batching) puts a new request into a slot as soon as the old one finishes. The diagram uses the same requests and lengths for both.

{{< svgfig src="inflight-batching.svg" num="3" title="Static vs in-flight batching, 4 slots × 14 steps" >}}
**Same work, same 14 steps:** in-flight batching keeps every slot busy and finishes more requests. A–L are requests in arrival order; hatched cells are slots doing nothing. TensorRT-LLM always uses in-flight batching.
{{< /svgfig >}}

### Paged KV cache and block reuse

Reserving one contiguous KV region per request at its maximum length wastes most of it. TensorRT-LLM instead splits the cache into fixed-size **blocks** (for example 32 tokens each). Each request keeps a **block table** mapping its logical blocks to physical ones, much like virtual memory pages. Because blocks are shared by reference, requests that start with the same tokens, such as a shared system prompt, can point at the same physical blocks. This is **KV cache reuse** (prefix caching), controlled by `enable_block_reuse`.

{{< svgfig src="paged-kv.svg" num="4" title="Logical blocks → physical pool" >}}
**Block #3 is computed and stored once and used by both requests.** With reuse on, request B skips prefill for its shared prefix, which cuts its time to first token. Free blocks can go to any request, so memory is not fragmented.
{{< /svgfig >}}

### Chunked prefill

A very long prompt can take a whole step on its own, and every request that is decoding waits behind it. With `enable_chunked_prefill`, the prompt is split into chunks that fit the per-step token budget (`max_num_tokens`), and the decode tokens ride along in the same steps.

{{< svgfig src="chunked-prefill.svg" num="5" title="Tokens processed per step" >}}
**Same 6,000 prompt tokens, spread over three steps.** Each step stays near the token budget, so decode latency stays steady. Bar heights are to scale except the decode slices, which are only 8 tokens.
{{< /svgfig >}}

It also decides which prompts you can serve at all. Chunked prefill is **off** by default, and without it a prompt longer than `max_num_tokens` (8,192 by default) is rejected with HTTP 400. My 32k-token benchmark below needs it.

### Also worth knowing

- **Quantization with Model Optimizer.** FP8 weights and FP8 KV cache work on Ada (RTX 40) and newer; NVFP4 needs Blackwell. I used an FP8 checkpoint for the benchmark. On a model this small it isn't free: Qwen3-0.6B dropped from 41.1% to 35.9% on GSM8K (5-shot, no thinking).
- **Speculative decoding.** A small draft model (or Eagle/MTP heads) proposes several tokens and the big model verifies them in one pass.
- **Guided decoding.** JSON-schema or grammar-constrained output via XGrammar.
- **Scaling out.** Tensor, pipeline and expert parallelism, and *disaggregated serving*, which puts prefill and decode on separate GPU pools and moves the KV cache between them.

## 4. Benchmark: TensorRT-LLM vs vLLM

### Setup

| | |
|---|---|
| GPU | RTX 4060 Ti, 8 GB (Ada, SM89), Windows + WSL2 + Docker Desktop |
| Engines | TensorRT-LLM 1.3.0 (`nvcr.io/nvidia/tensorrt-llm/release:1.3.0`), vLLM 0.35.0 (`vllm/vllm-openai:v0.35.0`) |
| Models | Qwen3-0.6B and Qwen3-1.7B, FP8 weights + FP8 KV cache, quantized with Model Optimizer 0.46. Each engine serves **the same checkpoint**. |
| Client | `tensorrt_llm.serve.scripts.benchmark_serving` for both servers: random-token prompts, `--ignore-eos`, streaming, 4 × concurrency requests per run |
| Method | A warm-up, then **3 runs per scenario**, each with different random prompts. Charts and tables show the mean; whiskers show the min–max spread. |

All scripts, configs and raw results are in [github.com/trandinhnguyen/trtllm-vs-vllm-bench](https://github.com/trandinhnguyen/trtllm-vs-vllm-bench).

### First, a fair baseline: don't spill into Windows shared memory

My first run used TensorRT-LLM's defaults. During it, Windows Task Manager showed about **1.6 GB of "shared GPU memory"** in use. On Windows, when a CUDA program asks for more VRAM than is free, the driver quietly backs the extra with system RAM over PCIe instead of failing. Here's why the defaults overflowed:

- The defaults hand 90% of the free VRAM to the KV cache.
- `max_batch_size` defaults to 2,048, so the activation buffers are sized for that many requests.
- The Windows desktop already holds about 1.2 GB of the 8 GB.

Capping both fixed it. These four lines are my tuned TensorRT-LLM preset:

```yaml
# trtllm-serve <model> --config t1.yaml
enable_chunked_prefill: true        # required for the 32k prompts
max_batch_size: 64                  # buffers sized for 64 requests, not 2,048
kv_cache_config:
  free_gpu_memory_fraction: 0.75    # leave room for activations
```

On Qwen3-0.6B (single runs, while tuning):

| Output tok/s | 1k/1k c16 | 1k/1k c32 | 32k/1k c2 |
|---|---|---|---|
| Defaults | 1,200 | 1,503 | 73.5 |
| Tuned preset | 1,458 (+22%) | 1,978 (+32%) | 72.9 |

Peak shared memory dropped from about 1.6 GB to about 0.3 GB. I tried three more variants, and none beat this preset:

- **Smaller KV fraction (0.65):** worse. The scheduler then couldn't admit all 32 requests, nor both 32k requests at once.
- **Streaming 8 tokens per message:** no change. The server is GPU-bound, not CPU-bound.
- **FlashInfer attention backend:** +4% at c16, but its larger workspace shrank the KV cache and hurt the other scenarios. It comes back later.

### Same settings on vLLM

vLLM got the same limits, mapped flag by flag:

| TensorRT-LLM preset | vLLM |
|---|---|
| `max_batch_size: 64` | `--max-num-seqs 64` |
| `max_num_tokens` 8,192 (default) | `--max-num-batched-tokens 8192` |
| `enable_chunked_prefill: true` | `--enable-chunked-prefill` |
| KV cache, FP8: 76,768 tokens (0.6B), 57,664 tokens (1.7B) | `--kv-cache-dtype fp8 --kv-cache-memory-bytes <tokens × 57,344>` |

Both Qwen3 models store 57,344 bytes of FP8 KV per token (28 layers × 8 KV heads × 128 dims × 2 for K and V), so the KV cache of the same size in bytes holds the same number of tokens.

One gotcha: vLLM refuses to start unless `--gpu-memory-utilization` (default 0.92) of the card is free at launch, and with the desktop holding about 1.2 GB it wasn't. Setting it to `0.80` passes the check. The KV cache size is still fixed by `--kv-cache-memory-bytes`.

**Sizing the scenarios to the KV cache.** TensorRT-LLM's default scheduler admits a request only if the cache can hold its whole prompt *and* its whole answer. vLLM admits more and pauses requests when memory runs out. To compare the engines rather than their schedulers, every scenario fits: concurrency × (prompt + output) is less than the cache. That's why 1k/1k stops at 32 concurrent requests on Qwen3-0.6B, and the concurrency sweep up to 64 uses 512/512. Qwen3-1.7B's cache is smaller, so it uses 256/256 at c64 and runs 32k prompts one at a time.

### Results: throughput

{{< svgfig src="bench-0.6b.svg" num="6" title="Qwen3-0.6B, output throughput" >}}
**Close on the same three scenarios as before.** With 3 runs each, the gaps are 1–9%. The 32k runs vary a lot, because each run has only 8 requests.
{{< /svgfig >}}

{{< svgfig src="bench-0.6b-sweep.svg" num="7" title="Qwen3-0.6B, 16 to 64 concurrent requests" >}}
**vLLM leads at 16 concurrent requests; TensorRT-LLM leads at 32 and 64.** From 16 to 64 requests, TensorRT-LLM's throughput grows 75%, vLLM's 58%.
{{< /svgfig >}}

{{< svgfig src="bench-1.7b.svg" num="8" title="Qwen3-1.7B, output throughput" >}}
**Within 4% everywhere except one.** With a single 32k-token prompt, vLLM produces twice as many tokens per second. "Long prompts" below explains why.
{{< /svgfig >}}

| Model | Scenario | TensorRT-LLM tok/s | vLLM tok/s | vLLM vs TRT-LLM | Mean TTFT, TRT-LLM / vLLM |
|---|---|---|---|---|---|
| 0.6B | 1k/1k c16 | 1,537 | 1,559 | +1% | **95** / 121 ms |
| 0.6B | 1k/1k c32 | **1,943** | 1,861 | −4% | **160** / 206 ms |
| 0.6B | 512/512 c16 | 2,056 | 2,172 | +6% | **68** / 79 ms |
| 0.6B | 512/512 c32 | **2,856** | 2,671 | −6% | **103** / 125 ms |
| 0.6B | 512/512 c64 | **3,591** | 3,438 | −4% | **158** / 196 ms |
| 0.6B | 32k/1k c2 | 69.6 | 75.7 | +9% | 3.9 / 4.6 s |
| 1.7B | 1k/1k c16 | 999 | **1,015** | +2% | **199** / 230 ms |
| 1.7B | 512/512 c16 | 1,202 | 1,234 | +3% | **135** / 151 ms |
| 1.7B | 512/512 c32 | 1,857 | 1,813 | −2% | **199** / 233 ms |
| 1.7B | 256/256 c64 | **3,343** | 3,212 | −4% | **208** / 228 ms |
| 1.7B | 32k/1k c1 | 24.1 | **49.8** | +107% | **2.6** / 3.7 s |

TTFT is time to first token. Bold marks a lead where the two engines' 3-run ranges don't overlap.

### Shared prompts: block reuse at work

Random prompts never share a prefix, so the scenarios above never exercise KV cache reuse. In this scenario every request starts with the same 1,536 tokens, like a long system prompt, followed by 256 unique tokens, and generates 256. Both engines reuse cached prefixes by default. To show what reuse is worth, I also ran TensorRT-LLM with `enable_block_reuse: false`.

{{< svgfig src="bench-prefix-ttft.svg" num="9" title="Time to first token with a 1,536-token shared prefix" >}}
**Reuse cuts time to first token by about two thirds**, because only the 256 unique tokens need prefill. Both engines get the benefit.
{{< /svgfig >}}

| Shared-prefix scenario | Output tok/s | Mean TTFT |
|---|---|---|
| Qwen3-0.6B, c32: TensorRT-LLM / no reuse / vLLM | 2,388 / 1,405 / **2,804** | 100 / 281 / 107 ms |
| Qwen3-1.7B, c16: TensorRT-LLM / no reuse / vLLM | 1,088 / 734 / **1,200** | **101** / 345 / 111 ms |

Block reuse raises TensorRT-LLM's throughput by 70% and 48%. vLLM still comes out 10–17% ahead here, mostly from faster decoding (10.7 vs 12.6 ms per token on Qwen3-0.6B).

### Long prompts: the attention kernel decides

The one large gap, Qwen3-1.7B with a single 32k-token prompt, is all in decoding: TensorRT-LLM takes 39 ms per output token, vLLM 16 ms. vLLM's log shows it uses FlashInfer for attention, so I ran TensorRT-LLM with the same library (`attn_backend: FLASHINFER`). I also tried the multi-block switches that `trtllm-bench` sets for its latency mode (`FORCE_MULTI_BLOCK_MODE=1`, `TRTLLM_MMHA_KERNEL_BLOCK_SIZE=256`, `TRTLLM_ENABLE_PDL=1`).

| Qwen3-1.7B, 32k in / 1k out, 1 request | Output tok/s | Mean TPOT | Mean TTFT |
|---|---|---|---|
| TensorRT-LLM, default attention | 24.1 | 39.0 ms | **2.6 s** |
| TensorRT-LLM, multi-block switches | 16.6 | 57.6 ms | **2.6 s** |
| TensorRT-LLM, `attn_backend: FLASHINFER` | **51.0** | **16.1 ms** | 3.6 s |
| vLLM (FlashInfer) | 49.8 | 16.4 ms | 3.7 s |

The multi-block switches also slowed Qwen3-0.6B with two 32k requests: 64.7 vs 69.6 tok/s, at 25.3 vs 23.7 ms per token.

With FlashInfer, TensorRT-LLM matches vLLM: 51.0 vs 49.8 tok/s at 32k, and 1,013 vs 1,015 at 1k/1k c16. The multi-block switches made decoding slower. FlashInfer isn't free, though. Its workspace shrank TensorRT-LLM's KV cache from 57,664 to 41,344 tokens, which on Qwen3-0.6B is too small to run both 32k requests of the c2 scenario at once. So I kept the default backend in the preset. For long prompts at low concurrency, FlashInfer is the better choice.

### What I take from it

- **On a small model and one consumer GPU, the two engines are close.** Most scenarios land within 6%, and each engine wins some. A 0.6B or 1.7B model is limited by memory bandwidth, not by kernel quality.
- **TensorRT-LLM returns the first token sooner**, by 7–30% on average in every scenario. Its prefill is faster.
- **TensorRT-LLM gains more from concurrency.** It leads at 32 and 64 concurrent requests on both models (by 2–6%), and vLLM leads at 16 (by 1–6%).
- **vLLM decodes long contexts and shared prefixes faster.** For long contexts that's the attention kernel: with FlashInfer, TensorRT-LLM catches up. I didn't trace the shared-prefix gap.
- **Block reuse is the biggest single feature here:** 48–70% more throughput on shared-prefix traffic, and time to first token cut to about a third.
- **Configuration matters more than the engine.** Fitting the server inside real VRAM gained 22–32%, and the attention backend doubled long-context throughput. Both are larger than most gaps between the engines.

**Caveats.**

- One GPU under WSL2, two small models, 3 runs per scenario. The 32k scenarios have only 4–8 requests per run, so they vary most.
- Random-token prompts: they exercise the kernels and scheduler, but say nothing about output quality.
- vLLM runs FP8 attention with an uncalibrated query scale of 1.0, because the checkpoint provides none. Its log warns that this "may cause accuracy issues". This benchmark doesn't measure accuracy, so that trade-off is invisible here.
- Larger models, multiple GPUs and real traffic could change the picture.

### Reproduce it

Everything is in [github.com/trandinhnguyen/trtllm-vs-vllm-bench](https://github.com/trandinhnguyen/trtllm-vs-vllm-bench): the quantization script, the server configs for both engines, the benchmark harness, the tuning experiments, and every raw result file. `bash bench/run_all.sh` reruns the whole comparison in about 2 hours on an RTX 4060 Ti.
