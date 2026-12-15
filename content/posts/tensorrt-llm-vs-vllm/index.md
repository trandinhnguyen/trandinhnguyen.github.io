---
title: "TensorRT-LLM: How It Works, and How It Compares with vLLM"
date: 2026-12-15T23:00:00+07:00
draft: false
description: "What NVIDIA's TensorRT-LLM is, what happens inside its runtime, the features that make it fast, and a like-for-like benchmark against vLLM on an RTX 4060 Ti."
summary: "A tour of TensorRT-LLM's runtime and key features, then a like-for-like serving benchmark against vLLM on a single 8 GB consumer GPU."
tags: ["llm-inference", "tensorrt-llm", "vllm", "benchmark", "gpu"]
categories: ["machine-learning"]
ShowToc: true
TocOpen: true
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
| Engines | TensorRT-LLM 1.3.0 (`nvcr.io/nvidia/tensorrt-llm/release:1.3.0`), vLLM 0.35.0 (`vllm/vllm-openai`) |
| Model | Qwen3-0.6B, FP8 weights + FP8 KV cache, quantized with Model Optimizer 0.46. The **same checkpoint** is served by both. |
| Client | `tensorrt_llm.serve.scripts.benchmark_serving` for both servers: random-token prompts, `--ignore-eos`, 4 × concurrency requests per scenario, streaming |
| Scenarios | 1k in / 1k out at 16 and 32 concurrent requests; 32k in / 1k out at 2 concurrent requests |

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

| Output tok/s | 1k/1k c16 | 1k/1k c32 | 32k/1k c2 |
|---|---|---|---|
| Defaults | 1,200 | 1,503 | 73.5 |
| Tuned preset | 1,458 (+22%) | 1,978 (+32%) | 72.9 |

Peak shared memory dropped from about 1.6 GB to about 0.3 GB. I tried three more variants, and none beat this preset:

- **Smaller KV fraction (0.65):** worse. The no-evict scheduler then couldn't admit all 32 requests, nor both 32k requests at once.
- **Streaming 8 tokens per message:** no change. The server is GPU-bound, not CPU-bound.
- **FlashInfer attention backend:** +4% at c16, but its larger workspace shrank the KV cache and hurt the other scenarios.

### Same settings on vLLM

vLLM got the same limits, mapped flag by flag:

| TensorRT-LLM preset | vLLM |
|---|---|
| `max_batch_size: 64` | `--max-num-seqs 64` |
| `max_num_tokens` 8,192 (default) | `--max-num-batched-tokens 8192` |
| `enable_chunked_prefill: true` | `--enable-chunked-prefill` |
| KV pool: 76,768 FP8 tokens | `--kv-cache-dtype fp8 --kv-cache-memory-bytes 4402184192` → 76,736 tokens |

One gotcha: vLLM refuses to start unless `--gpu-memory-utilization` (default 0.92) of the card is free at launch, and with the desktop holding about 1.2 GB it wasn't. Setting it to `0.80` passes the check. The KV cache size is still fixed by `--kv-cache-memory-bytes`.

### Results

{{< svgfig src="bench-throughput.svg" num="6" title="Output throughput, same checkpoint and settings" >}}
**Within ±7% everywhere.** vLLM leads at 16 concurrent requests, TensorRT-LLM at 32, and they tie on 32k-token prompts. Each panel has its own scale.
{{< /svgfig >}}

| Scenario | Engine | Output tok/s | Total tok/s | Mean TTFT | Mean TPOT |
|---|---|---|---|---|---|
| 1k/1k, c16 | TensorRT-LLM | 1,458 | 2,938 | **103 ms** | **9.79 ms** |
| | vLLM | **1,533** | **3,089** | 132 ms | 9.93 ms |
| 1k/1k, c32 | TensorRT-LLM | **1,978** | **3,944** | **167 ms** | **15.56 ms** |
| | vLLM | 1,850 | 3,690 | 212 ms | 16.65 ms |
| 32k/1k, c2 | TensorRT-LLM | 72.9 | 2,533 | **3.65 s** | 23.20 ms |
| | vLLM | **73.0** | **2,535** | 5.08 s | **22.12 ms** |

TTFT is time to first token. TPOT is time per output token after the first.

### What I take from it

- **On this setup it's a tie on throughput.** A 0.6B model on one consumer GPU is limited by memory bandwidth, not by kernel quality. At 32 concurrent requests each decode step reads about 2.7 GB of KV cache plus the weights, which takes about 12 ms at the 4060 Ti's 288 GB/s, against a measured 15.6 ms per step.
- **TensorRT-LLM returns the first token 22–28% sooner in every scenario.** Its prefill is faster, including on the 34k-token prompts (3.7 s vs 5.1 s).
- **TensorRT-LLM gains more from extra concurrency.** Going from c16 to c32 raised its throughput by 36%, against vLLM's 21%.
- **vLLM decodes long contexts slightly faster** (22.1 vs 23.2 ms per token at 32k), but its slower prefill cancels that out end to end.
- **The biggest win was configuration, not the engine.** Fitting the server inside real VRAM gained 22–32%, several times the gap between the two engines.

**Caveats.** These numbers come from:

- one run per configuration
- one small model on one consumer GPU under WSL2
- random-token prompts, which never share a prefix, so block reuse is never exercised

Larger models, multi-GPU setups and real traffic with shared prompts could change the picture.
