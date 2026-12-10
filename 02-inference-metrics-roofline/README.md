# Inference Metrics &amp; the Roofline

> 🌐 **[Interactive page ↗](https://manujmehrotra.github.io/missing-concepts/02-inference-metrics-roofline/)** · 📓 **[Notebook](inference_metrics.ipynb)** · [Open in Colab ↗](https://colab.research.google.com/github/manujmehrotra/missing-concepts/blob/main/02-inference-metrics-roofline/inference_metrics.ipynb) · [← All concepts](../README.md)

TTFT and ITL are the *symptoms*. The roofline tells you which wall you hit and what the floor actually is — so you know whether a number is bad, or already optimal.

---

## 1 · TL;DR

- Every inference KPI reduces to one question: **is this kernel memory-bound or compute-bound?** Compare **arithmetic intensity** (FLOP per byte moved) to the GPU's **ridge point** ($\pi/\beta$). Below it you're memory-bound; above it, compute-bound.
- Report **MFU** (compute efficiency) for prefill and **MBU** (bandwidth efficiency) for decode. Quoting MFU on decode makes a perfectly-tuned server look 5%-efficient. `nvidia-smi` "GPU utilization" measures *neither* — it's a duty cycle that reads 100% while the SMs idle.
- Decode's intensity ceiling is **2N ÷ KV-bytes-per-request**. Past ~4k context that's below every GPU's ridge, so **no batch size** makes you compute-bound — which is why FlashAttention (traffic) beats fused GEMMs (FLOPs) for long context.

---

## 2 · Motivation — what led to this

A team reports "GPU utilization is 95%, buy more H100s." The number is real and nearly meaningless: **`GPU_UTIL` is the fraction of time *at least one* kernel was resident**. One tiny kernel pins it at 100%.

| Metric | Reads | What it actually answers |
|---|--:|---|
| `DCGM_FI_DEV_GPU_UTIL` | **100%** | Was *any* kernel resident? (duty cycle) |
| `DCGM_FI_PROF_SM_ACTIVE` | 18% | What fraction of SMs had a warp resident? (breadth) |
| `DCGM_FI_PROF_SM_OCCUPANCY` | 11% | How many warp slots were filled? (depth) |
| `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE` | **3%** | Were the tensor cores doing matmul? (**useful work**) |

*Illustrative shape of the pathology — measure your own values.* An SM counts as ACTIVE even when every warp on it is stalled waiting on HBM, which during decode is nearly all the time.

> ⚠️ **Self-reported numbers drift too.** A fleet study found a 288-GPU MoE job **reporting 54.27% MFU** that measured **25.58%** against hardware counters. If MFU comes from your own training-loop arithmetic rather than counters, treat it as a hypothesis.

So you need a model that says what the number *should* be. That model is the roofline.

---

## 3 · How it solves it — the roofline

Any kernel moves $Q$ bytes and does $W$ FLOPs. Its **arithmetic intensity** is

$$ I = \frac{W}{Q} \quad\left[\frac{\text{FLOP}}{\text{byte}}\right] $$

With peak compute $\pi$ (FLOP/s) and peak bandwidth $\beta$ (byte/s), the fastest it can possibly run is

$$ P_{\max}(I) = \min\big(\pi,\; \beta \cdot I\big) $$

The two regimes meet at the **ridge point** $I^{*} = \pi/\beta$:

| GPU | β (HBM) | π (dense bf16) | Ridge $I^*$ |
|---|--:|--:|--:|
| T4 | 320 GB/s | 65 TFLOP/s | 203 FLOP/B |
| A10 | 600 GB/s | 125 TFLOP/s | 208 FLOP/B |
| A100 80GB SXM | 2039 GB/s | 312 TFLOP/s | 153 FLOP/B |
| H100 SXM | 3350 GB/s | 989 TFLOP/s | 295 FLOP/B |

A kernel must do that many FLOPs **per byte** just to stop being memory-bound.

```mermaid
flowchart TD
    K["kernel:<br/>W FLOPs, Q bytes"] --> I["I = W / Q"]
    I --> C{"I vs ridge<br/>π / β ?"}
    C -->|"I &lt; ridge"| M["MEMORY-BOUND<br/>floor = Q / β<br/>report MBU<br/>fix: fewer bytes"]
    C -->|"I &gt; ridge"| P["COMPUTE-BOUND<br/>floor = W / π<br/>report MFU<br/>fix: better kernels"]
    M --> M2["quantise · GQA · FlashAttention<br/>fuse ops · smaller KV"]
    P --> P2["tensor cores · larger tiles<br/>better GEMM shapes"]
```

### Where prefill and decode land

| Phase | FLOPs per step | Bytes per step | Intensity | Regime |
|---|---|---|--:|---|
| **Prefill** | $2NS + 4LS^2h$ | $2N + \text{KV}$ | ~10³–10⁴ | compute-bound ✔ |
| **Decode** | $2NB + 4LSBh$ | $2N + B\cdot\text{KV}$ | ~1 at B=1 | memory-bound ✘ |

$N$ = params, $S$ = context, $L$ = layers, $h$ = hidden, $B$ = batch. The whole asymmetry: prefill multiplies FLOPs by $S$ while reading the weights **once**; decode reads the same weights for **one** token.

### The ceiling nobody mentions

"Just raise the batch size" has a hard limit. As $B \to \infty$ the weight term washes out:

$$ I_{\text{decode}}(B) = \frac{2NB}{2N + B\cdot \text{KV}} \quad\xrightarrow{\;B\to\infty\;}\quad I_{\max} = \frac{2N}{\text{KV}_{\text{per request}}} $$

> 💡 **Interview-grade.** **If $2N/\text{KV} < \pi/\beta$, no batch size will ever make decode compute-bound.**

Llama-3.1-70B (KV = 320 KiB/token):

| Context | Ceiling $2N/\text{KV}$ | Can *any* batch reach the compute roof? |
|--:|--:|---|
| 512 | 841 FLOP/B | yes, on all four GPUs |
| 1 024 | 420 FLOP/B | yes, on all four |
| 4 096 | 105 FLOP/B | **no** — under every ridge |
| 8 192 | 52.6 FLOP/B | **no** |
| 32 768 | 13.1 FLOP/B | **no** |

Long-context decode is permanently memory-bound, and that's a property of the *model shape*, not your scheduler.

### Where each metric lives on a request

```mermaid
gantt
    title One request, with the metrics marked
    dateFormat X
    axisFormat %s
    section Request
    queue (hides in TTFT)   :q, 0, 3
    prefill (compute-bound) :p, 3, 8
    decode steps (memory-bound) :d, 11, 18
```

```text
 arrival          first token                              last token
    |                  |                                        |
    |---- queue -------|------------ decode steps --------------|
    |--- prefill ------|
    |<---- TTFT ------>|<--------------- TPOT x N ------------->|
                       |<-ITL->|   (one gap; carry p99, not the mean)
    |<------------------- end-to-end latency ------------------>|
         MFU applies here          MBU applies here
```

**ITL** is one inter-token gap; **TPOT** is their mean. Reporting only TPOT hides the stalls users actually notice.

### The metric set worth memorising

| Metric | Definition | Why it matters |
|---|---|---|
| **TTFT** | arrival → first token | Perceived responsiveness. *Includes queueing*, so it degrades under load before anything else. |
| **ITL** | gap between consecutive tokens | Smoothness. Carry **p99**, not the mean. |
| **TPOT** | decode time ÷ output tokens | The mean ITL. Convenient; hides tail stalls. |
| **Throughput** | output tok/s, whole server | Cost per token. Trades directly against TTFT/ITL. |
| **Goodput** | req/s meeting *both* TTFT and TPOT SLOs | **The one that pays the bills.** |
| **MFU** | achieved model FLOP/s ÷ peak | Compute efficiency. Meaningful for **prefill**. |
| **HFU** | achieved *executed* FLOP/s ÷ peak | Counts recomputation. HFU > MFU = work the model didn't need. |
| **MBU** | achieved GB/s ÷ peak GB/s | Bandwidth efficiency. The right metric for **decode**. |
| **KV cache util** | used blocks ÷ total | Leading indicator of preemption. |
| **Arithmetic intensity** | FLOP ÷ bytes | Tells you which of the above to even look at. |

**Goodput** is the one most people miss: the maximum request rate sustained while TTFT and TPOT constraints hold for a target fraction (typically 90%) of requests. A server at 3000 tok/s with 40% of requests busting SLO has *lower* goodput than one at 2000 tok/s meeting all of them.

---

## 4 · Minimal production code — how it's actually measured

### Five layers, five tools

```mermaid
flowchart TD
    L1["1 · Service SLO<br/>goodput, p99 TTFT/ITL"] --> L2["2 · Server / scheduler<br/>queue depth, KV util, batch"]
    L2 --> L3["3 · Framework timeline<br/>which kernel, how long, gaps"]
    L3 --> L4["4 · Kernel counters<br/>roofline, SOL, occupancy"]
    L4 --> L5["5 · Fleet telemetry<br/>always-on, low overhead"]
    L1 -.-> T1["load gen: vllm bench serve,<br/>genai-perf · VENDOR-NEUTRAL"]
    L2 -.-> T2["Prometheus /metrics<br/>vLLM, SGLang, TGI · VENDOR-NEUTRAL"]
    L3 -.-> T3["torch.profiler (all vendors)<br/>nsys · rocprofv3 · XLA · Neuron"]
    L4 -.-> T4["ncu · rocprof-compute<br/>OFFLINE ONLY"]
    L5 -.-> T5["DCGM · amd-smi · xpu-smi<br/>neuron-monitor"]
```

Debug **top-down**: an SLO miss is a scheduler problem far more often than a kernel problem. Only reach layer 4 once 1–3 are clean.

### Layer 2 — server metrics (vendor-neutral)

```bash
# vLLM exposes Prometheus metrics on the OpenAI-API port.
curl -s http://localhost:8000/metrics | grep -E '^vllm:' | cut -d'{' -f1 | sort -u

# The ones that matter:
#   vllm:time_to_first_token_seconds        histogram -> p50/p95/p99 TTFT
#   vllm:inter_token_latency_seconds        histogram -> p99 ITL  (the tail!)
#   vllm:e2e_request_latency_seconds        histogram
#   vllm:num_requests_running / _waiting    gauge -> queue depth, leading indicator
#   vllm:kv_cache_usage_perc                gauge -> preemption risk
#   vllm:request_queue_time_seconds         histogram -> how much of TTFT is queueing
#   vllm:prompt_tokens_total / generation_tokens_total   counter
```

> ⚠️ **Renamed — dashboards break silently.** The `gpu_`-prefixed metrics were deprecated in vLLM **0.10.0** and hidden from **0.11.0**: `vllm:gpu_cache_usage_perc` is now `vllm:kv_cache_usage_perc`. A Grafana panel querying the old name shows *no data*, not an error. Confirm against your build's own `/metrics`.

```bash
# Layer 1 — measure goodput, not throughput.
vllm bench serve \
  --model meta-llama/Llama-3.1-70B-Instruct \
  --dataset-name sharegpt --num-prompts 1000 \
  --request-rate 8 \
  --percentile-metrics ttft,tpot,itl,e2el \
  --metric-percentiles 50,95,99 \
  --goodput ttft:1000 tpot:25          # ms thresholds -> req/s that MET both
```

### Computing MFU / MBU from what the server already reports

```python
def decode_efficiency(N, L, h, n_kv, head_dim, *, batch, ctx, tp,
                      itl_s, peak_flops, peak_bw, w_bytes=2):
    """
    MBU and MFU for one decode step. Everything here is countable from
    /metrics plus the model config -- no profiler needed.
    """
    kv_per_tok = 2 * L * n_kv * head_dim * w_bytes      # K and V
    bytes_moved = (N * w_bytes + kv_per_tok * ctx * batch) / tp
    flops       = (2 * N * batch + 4 * L * ctx * h * batch) / tp

    mbu = (bytes_moved / itl_s) / peak_bw               # the decode metric
    mfu = (flops       / itl_s) / peak_flops            # will look terrible. correctly.
    floor_s = max(bytes_moved / peak_bw, flops / peak_flops)
    return dict(mbu=mbu, mfu=mfu, floor_ms=floor_s * 1e3,
                headroom=itl_s / floor_s,
                bound="memory" if bytes_moved / peak_bw > flops / peak_flops else "compute")

# Llama-3.1-70B, TP=4 on H100, batch 32, 2048 ctx, measured ITL 15 ms
print(decode_efficiency(70.554e9, 80, 8192, 8, 128, batch=32, ctx=2048, tp=4,
                        itl_s=0.015, peak_flops=989e12, peak_bw=3350e9))
# -> mbu 0.81, mfu 0.079, floor_ms 12.13, headroom 1.24, bound 'memory'
#    MBU 81% means you are near the hardware limit. MFU 7.9% is NOT a bug.
```

### Layers 3–5 across vendors

| Vendor | Fleet telemetry (always-on) | Timeline | Kernel counters / roofline |
|---|---|---|---|
| **NVIDIA** | `dcgm-exporter` → Prometheus. Use `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE`, `..SM_ACTIVE`, `..SM_OCCUPANCY`, `..DRAM_ACTIVE` — *not* `DCGM_FI_DEV_GPU_UTIL`. | `nsys profile` | `ncu --set roofline`; Speed-of-Light gives % of peak per unit |
| **AMD** | `amd-smi` / `rocm-smi`; AMD SMI exporter | `rocprofv3 --kernel-trace --stats` | `rocprof-compute` (renamed from Omniperf in ROCm 6.3); `--roof-only` |
| **Intel** | `xpu-smi` (Data Center GPU); Gaudi has its own telemetry | `torch.profiler` with XPU backend | VTune / Intel Advisor (GPU roofline) |
| **Google TPU** | Cloud Monitoring TPU metrics | XLA profiler → TensorBoard trace viewer | XLA records `model_flops` in trace events → MFU falls out directly |
| **AWS Trainium** | `neuron-monitor`, `neuron-top` | Neuron Profile | Neuron Explorer reports **MFU/HFU and mean arithmetic intensity** natively |

**The portable subset:** layers 1–2 are pure software and identical everywhere; `torch.profiler` covers layer 3 on CUDA, ROCm and XPU with the same API. Only layers 4–5 are genuinely vendor-locked — so write your SLO and efficiency dashboards against layers 1–2 and you can change silicon without rewriting them.

---

## 5 · In practice — the pen-and-paper estimate

Before touching a profiler, predict the answer. Five lines gets you within ~20% on any dense decoder.

```text
STEP 1  Parameters            N  = L·(4h² + 3h·ffn)  + V·h        [GQA: 2h² + 2h·n_kv·d]
STEP 2  KV bytes per token     kv = 2 · L · n_kv · head_dim · bytes
STEP 3  Prefill FLOPs          2NS + 4LS²h            → TTFT = that ÷ (π · MFU)
STEP 4  Decode bytes per step  N·bytes + B·kv·S       → ITL  = that ÷ β        ← memory-bound
STEP 5  Intensity              I = FLOPs ÷ bytes      → compare to π/β
```

### Worked: Qwen2.5-1.5B, A100-80, batch 1, 1024 ctx

| Step | Arithmetic | Result |
|---|---|--:|
| Params | 28 · (4·1536² + 3·1536·8960) + 151936·1536, tied embeddings | 1.544 B |
| Weights (bf16) | 1.544e9 × 2 | 3.09 GB |
| KV / token | 2 · 28 · 2 · 128 · 2 B | 28 KiB |
| Bytes / decode step | 3.09 GB + 28 KiB · 1024 | 3.117 GB |
| FLOPs / decode step | 2·1.544e9 + 4·28·1024·1536 | 3.26 GFLOP |
| **Intensity** | 3.26e9 ÷ 3.117e9 | **1.05 FLOP/B** |
| vs ridge | 1.05 ≪ 153 | memory-bound, 146× |
| **ITL floor** | 3.117 GB ÷ 2039 GB/s | **1.53 ms** → 654 tok/s |
| If you measure 6 ms | MBU = 1.53/6; MFU = 3.26e9/6e-3/312e12 | MBU 25%, MFU 0.17% |

MBU 25% is the actionable number: you're leaving **4×** on the table and the cause is overhead (kernel launches, Python, no CUDA graph), not the hardware. MFU 0.17% is *correct* and tells you nothing.

### Worked: Llama-3.1-70B, TP=4 on H100, batch 32, 2048 ctx

| Quantity | Arithmetic | Result |
|---|---|--:|
| Params | 80 · (2·8192² + 2·8192·1024 + 3·8192·28672) + 2·128256·8192 | 70.55 B |
| Weights / GPU | 141.1 GB ÷ 4 | 35.3 GB |
| KV / token | 2 · 80 · 8 · 128 · 2 B | 320 KiB |
| KV / GPU | 320 KiB · 2048 · 32 ÷ 4 | 5.37 GB |
| Total / GPU | 35.3 + 5.4 | 40.7 GB of 80 |
| FLOPs / step / GPU | (2·70.55e9·32 + 4·80·2048·8192·32) ÷ 4 | 1.17 TFLOP |
| Memory time | 40.65 GB ÷ 3350 GB/s | 12.13 ms |
| Compute time | 1.17 TFLOP ÷ 989 TFLOP/s | 1.18 ms |
| **Bound by** | 12.13 > 1.18 | **memory, 10.2×** |
| **ITL floor** | max(12.13, 1.18) | **12.13 ms** |
| Throughput ceiling | 32 ÷ 12.13 ms | 2 638 tok/s |
| At the floor | — | MBU 100%, MFU 9.8% |

TTFT side, from $2NS + 4LS^2h$ over TP=4:

| Prompt | TFLOP / GPU | Ideal TTFT | @70% MFU | @50% MFU |
|--:|--:|--:|--:|--:|
| 512 | 18.2 | 18 ms | 26 ms | 37 ms |
| 2 048 | 75.0 | 76 ms | 108 ms | 152 ms |
| 8 192 | 333.0 | 337 ms | 481 ms | 673 ms |

Note the $S^2$: 4× the prompt costs 4.4× the TTFT at 2k, but 16× more attention FLOPs by 8k. That quadratic is what chunked prefill exists to schedule around.

---

## 6 · Expected improvement from each optimisation

An optimisation only pays if it attacks the axis you're actually bound on.

| Optimisation | Moves | Helps | Reported gain |
|---|---|---|---|
| **FlashAttention-2** | ↓ bytes (no S² matrix in HBM) | prefill & long ctx | Up to **230 TFLOP/s ≈ 73% of A100 peak**; 1.7–3.0× over FA1, 3–10× over naive. Only **35%** of peak on H100 — it predates Hopper. |
| **FlashAttention-3** | + async / warp-spec for Hopper | prefill on H100 | **1.5–2.0× over FA2**, 740 TFLOP/s ≈ 75% of H100 peak; ~1.2 PFLOP/s in FP8 |
| **Fused kernels** (RMSNorm+residual, SwiGLU, fused QKV) | ↓ bytes (no round-trip per op) | decode | Removes one HBM read+write per fused boundary. Small per-op, additive over dozens of layers. |
| **CUDA graphs** | ↓ launch overhead (neither axis) | decode, small batch | **~1.26×** measured at batch 1 on H100 (Qwen2.5-7B); ~20.6% of step time was launch overhead |
| **torch.compile** | fusion + launch overhead | both | ~**1.2–1.32×** TTFT at batch 1 depending on mode |
| **Quantisation** (FP8/INT4 weights) | ↓ bytes *directly* | **decode, most of all** | Halving weight bytes ≈ halves the decode floor. FP8 also ~2× compute peak on Hopper (1979 vs 989 TFLOP/s dense). |
| **GQA / MQA** | ↓ KV bytes | decode at long ctx | Llama-70B: 8× smaller KV (320 KiB vs 2560 KiB/token) — raises the intensity *ceiling* 8× |
| **Larger batch** | ↑ intensity | decode, short ctx only | Bounded by $2N/\text{KV}$ — see §3 |

### Why FlashAttention's gain is a formula, not a vibe

Naive attention materialises an $S \times S$ score matrix per head per layer in HBM. FlashAttention tiles it in SRAM and never writes it:

$$ \frac{\text{naive}}{\text{flash}} \;\approx\; \frac{2 L\, n_q S^2 b}{4 L S h\, b} \;=\; \frac{n_q S}{2h} \;=\; \frac{S}{2 d_{\text{head}}} $$

With $d_{\text{head}} = 128$ that's simply **$S/256$**:

| Context | Naive score traffic (70B) | Flash Q/K/V/O traffic | Reduction |
|--:|--:|--:|--:|
| 1 024 | 21.5 GB | 5.4 GB | 4× |
| 4 096 | 343.6 GB | 21.5 GB | 16× |
| 8 192 | 1 374 GB | 42.9 GB | 32× |
| 16 384 | 5 498 GB | 85.9 GB | 64× |

This is also the *memory* argument: on Qwen2.5-1.5B at 16k context, one layer's score matrix alone is **6.4 GB** — it doesn't fit a T4 beside the weights. FlashAttention turns attention from $O(S^2)$ memory into $O(S)$, which is why long context is possible at all, separately from being faster.

---

## 7 · When to use which metric — typical scale

| Situation | Primary metric | Why |
|---|---|---|
| Batch 1, local / edge | **MBU**, ITL | Pure bandwidth problem. MFU will read <1% and that is correct. |
| Interactive chat, batch 2–32 | **Goodput** + p99 ITL | You're trading latency for throughput; only goodput prices that trade. |
| Batch > 64, short prompts | **MFU** + tensor-pipe activity | High enough intensity that compute starts to matter. |
| Long context (> 8k) | **MBU** + KV util | KV traffic dominates; the intensity ceiling collapses. Watch preemption. |
| Prefill-heavy (RAG, summarise) | **MFU**, TTFT | Genuinely compute-bound — the one place MFU is the right number. |
| Fleet capacity planning | **Tensor-pipe activity**, goodput/$ | `GPU_UTIL` will tell you you're full when you're 20% used. |
| Kernel optimisation | **Roofline + SOL** | Only here do you need `ncu` / `rocprof-compute`. |

---

## 8 · Limitations and shortcomings

The roofline assumes a kernel is limited by either peak FLOP/s or peak HBM bandwidth, and that both are achievable. Neither holds exactly: it ignores cache hierarchy, occupancy, launch overhead and interconnect, so a kernel can sit far below both roofs while being bound by none of them — latency-bound, as small-batch decode often is. Treat it as an upper bound and a diagnosis of *which* resource to attack, never as a prediction of achieved time.

- **Peak numbers are marketing-adjacent.** Vendor TFLOPS usually quote *with sparsity* — H100's 3 958 FP8 TFLOPS is 1 979 dense. Using the sparse figure halves every MFU you report.
- **Counters are not free.** `ncu` serialises and replays kernels; it cannot run in production. DCGM profiling fields have real (if small) overhead and some are mutually exclusive on older drivers.
- **MFU is comparable only within a FLOP convention.** $2N$ per token, with or without attention, with or without embeddings — papers differ. State yours.
- **Non-NVIDIA roofline tooling lags.** MI300X roofline support in `rocprof-compute` has been intermittent across ROCm releases; check it works on your `gfx` target before planning around it.

---

## 9 · What's preferred instead and why

| Instead of… | Use | Because |
|---|---|---|
| `nvidia-smi` GPU util | `DCGM_FI_PROF_PIPE_TENSOR_ACTIVE` + `SM_OCCUPANCY` | Duty cycle vs actual work. 100% util at 3% tensor activity is routine. |
| Throughput | **Goodput** at a stated SLO | Throughput counts requests that already missed their deadline. |
| Mean ITL / TPOT | **p95 / p99 ITL** | Users feel stalls, not averages. A 12 ms mean with a 400 ms p99 reads as broken. |
| MFU on decode | **MBU** | Decode is memory-bound; MFU measures the resource you aren't using. |
| MFU alone on training | MFU *and* HFU | The gap is your recomputation overhead; HFU can rise while nothing gets faster. |
| Self-reported MFU | Counter-derived MFU | Reported 54% vs measured 26% is a real, documented gap. |
| Synthetic fixed-length benchmarks | Replayed production traces | Fixed 128/128 prompts hide the queueing and KV pressure that dominate real p99. |

---

## 10 · Interview Q&A

<details>
<summary><b>Your dashboard shows 100% GPU utilization. Are you out of GPU?</b></summary>

Almost certainly not. `DCGM_FI_DEV_GPU_UTIL` / `nvidia-smi` utilization is a *duty cycle*: the fraction of sampled time during which at least one kernel was resident. One tiny kernel pins it at 100%. Check `SM_ACTIVE` (how many SMs), `SM_OCCUPANCY` (how many warps per SM) and `PIPE_TENSOR_ACTIVE` (actual matmul). During decode it is normal to see 100% / 18% / 11% / 3% — the GPU is busy *waiting on HBM*, not computing.
</details>

<details>
<summary><b>Define MFU and MBU, and say which you'd report for a chat serving workload.</b></summary>

MFU = achieved model FLOP/s ÷ peak FLOP/s. MBU = achieved bytes/s ÷ peak bandwidth. For chat, decode dominates wall-clock and decode is memory-bound, so **MBU** is the efficiency number; MFU on decode will read low single digits no matter how good your server is. Report MFU for the prefill phase, where large GEMMs genuinely saturate the tensor cores. Best answer: report both, labelled by phase.
</details>

<details>
<summary><b>What's the ridge point, and what is it for an H100?</b></summary>

The arithmetic intensity at which the memory roof meets the compute roof: $I^* = \pi/\beta$. H100 SXM: 989 TFLOP/s ÷ 3350 GB/s ≈ **295 FLOP/byte**. A kernel below that is memory-bound. Batch-1 decode sits at ~1 FLOP/byte, i.e. ~300× below the ridge — which is why decode throughput tracks HBM bandwidth almost exactly and barely responds to a faster-compute GPU.
</details>

<details>
<summary><b>Can you always fix memory-bound decode by raising the batch size?</b></summary>

No, and this is the good answer. Intensity is $2NB/(2N + B\cdot\text{KV})$, which saturates at $2N/\text{KV}$ as $B\to\infty$ because KV traffic scales *with* the batch while the weight read is amortised. For Llama-70B at 8k context the ceiling is ~53 FLOP/byte, below every current ridge point — so no batch size reaches the compute roof. Fix it by shrinking bytes instead: GQA, quantised KV, or a shorter context.
</details>

<details>
<summary><b>Estimate the ITL floor for a 70B model on 4×H100, batch 32, 2k context.</b></summary>

Weights 70.5 B × 2 B = 141 GB, ÷4 = 35.3 GB/GPU. KV = 2·80·8·128·2 B = 320 KiB/token; ×2048×32÷4 = 5.4 GB/GPU. Total ≈ 40.7 GB per step. At 3350 GB/s that's **12.1 ms**. Compute is 1.17 TFLOP/GPU ÷ 989 TFLOP/s ≈ 1.2 ms, so memory dominates 10×. Floor ≈ 12 ms → ~2 600 tok/s aggregate. If you measure 15 ms you're at 81% MBU — close to optimal, stop tuning.
</details>

<details>
<summary><b>What's the difference between MFU and HFU?</b></summary>

MFU counts the FLOPs the *model definition* requires; HFU counts the FLOPs the hardware actually *executed*. They diverge when you recompute — activation checkpointing re-runs the forward pass, so hardware FLOPs exceed model FLOPs. Megatron reports e.g. 41.5% MFU vs 43.7% HFU for a 22B model. The gap is your recomputation tax: HFU can go up while training gets no faster, which is exactly why PaLM introduced MFU as the implementation-independent metric.
</details>

<details>
<summary><b>How would you measure all this on AMD or TPU?</b></summary>

Layers 1–2 are identical — the load generator and the server's Prometheus metrics are pure software. `torch.profiler` covers the timeline on CUDA, ROCm and XPU with one API. Only the bottom two layers differ: AMD uses `amd-smi`/`rocm-smi` for telemetry, `rocprofv3` for traces and `rocprof-compute` (ex-Omniperf, renamed in ROCm 6.3) for roofline; TPU uses the XLA profiler, which records `model_flops` in trace events so MFU falls out directly; Trainium's Neuron Explorer reports MFU/HFU and arithmetic intensity natively. The *arithmetic* — intensity vs ridge point — is vendor-independent.
</details>

<details>
<summary><b>You add FlashAttention and decode barely improves. Why?</b></summary>

FlashAttention removes the $S^2$ score-matrix traffic, and in *decode* there is no $S^2$ matrix — you attend one query against S keys, which is already $O(S)$. Decode time is dominated by streaming the weights (and the KV cache), which FlashAttention doesn't touch. Expect big prefill/TTFT wins and long-context memory wins, but for decode reach for quantisation, GQA or paged KV instead. The traffic ratio $S/2d_\text{head}$ is a *prefill* formula.
</details>

<details>
<summary><b>What is goodput and why prefer it to throughput?</b></summary>

Goodput is the maximum request rate sustained while *both* TTFT and TPOT SLOs hold for a target fraction of requests (typically 90%). Throughput counts tokens you emitted, including for requests that already blew their deadline and whose users left. Two servers at 3000 and 2000 tok/s can rank in the opposite order on goodput. It's also what makes the prefill/decode scheduling trade-off legible — it's the metric DistServe optimises.
</details>

<details>
<summary><b>Prefill FLOPs scale with S². When does the attention term actually matter?</b></summary>

Compare $4LS^2h$ to $2NS$: attention dominates once $S > N/(2Lh)$. For Llama-70B that's ~54k tokens, so at 8k attention is still only ~13% of prefill FLOPs. For Qwen2.5-1.5B it's ~18k, and at 8k attention is already 31%. Counter-intuitive consequence: **small models become attention-dominated at shorter contexts** than large ones, because they have fewer weight FLOPs to hide it behind.
</details>

---

## 11 · Cheat sheet

- **Ridge point** $= \pi/\beta$: T4 203, A10 208, A100 153, H100 295 FLOP/byte. Decode at batch 1 sits at ~1.
- **Prefill = compute-bound → MFU.** **Decode = memory-bound → MBU.** Quoting the wrong one makes a good server look broken.
- **Decode's intensity ceiling is $2N/\text{KV}$** — if that's under the ridge, no batch size saves you. Shrink bytes, don't add batch.
- **`GPU_UTIL` is a duty cycle.** Alert on `PIPE_TENSOR_ACTIVE`; 100%/18%/11%/3% across the four metrics is a normal decode profile.
- **FlashAttention's prefill traffic win is $S/2d_\text{head}$** (= S/256 at head_dim 128) — and it does roughly nothing for decode.
- **Optimise for goodput**, carry p99 ITL, and estimate the floor before you profile.

---

## Sources

- [Korthikanti et al. — Reducing Activation Recomputation (MFU vs HFU, arXiv:2205.05198)](https://arxiv.org/abs/2205.05198) · [PaLM (MFU, arXiv:2204.02311)](https://arxiv.org/abs/2204.02311)
- [DistServe — goodput (arXiv:2401.09670)](https://arxiv.org/abs/2401.09670) · [Revisiting SLO and Goodput Metrics (arXiv:2410.14257)](https://arxiv.org/abs/2410.14257)
- [FlashAttention-2 (arXiv:2307.08691)](https://arxiv.org/abs/2307.08691) · [FlashAttention-3 (PyTorch blog)](https://pytorch.org/blog/flashattention-3/)
- [Nsight Compute Profiling Guide (Speed of Light, roofline)](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) · [NVIDIA — Tensor FLOP utilization at scale](https://developer.nvidia.com/blog/measure-gpu-compute-efficiency-at-scale-with-nvidia-tensor-flop-utilization/)
- [rocprofiler-compute (ex-Omniperf)](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/) · [vLLM — Metrics design](https://docs.vllm.ai/en/latest/design/metrics/) · [Google — TPU microbenchmarks & MFU](https://developers.googleblog.com/how-to-use-google-microbenchmarks-for-evaluating-tpu-performance/)
- [NVIDIA H100 datasheet (peak FLOPS, "with sparsity" footnote)](https://www.nvidia.com/en-us/data-center/h100/) · [Fleet-scale GPU efficiency: reported vs counter-measured MFU (arXiv:2605.20799)](https://arxiv.org/abs/2605.20799)
