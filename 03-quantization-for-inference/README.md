# Quantisation for Inference

🌐 **[Interactive page ↗](https://manujmehrotra.github.io/missing-concepts/03-quantization-for-inference/)** · 📓 **[Notebook](quantization.ipynb)** · [Open in Colab ↗](https://colab.research.google.com/github/manujmehrotra/missing-concepts/blob/main/03-quantization-for-inference/quantization.ipynb) · [← All concepts](../README.md)

> Fewer bits per weight buys two different things — **capacity** and **bandwidth** — and only one
> scheme also buys **FLOPs**. Which one you want is decided entirely by batch size.

---

## 1 · TL;DR

- **Decode is memory-bound, so weight-only INT4 (W4A16) is a ~3.5× win — at small batch.** Prefill is
  compute-bound, where W4A16 buys *nothing*: the GEMM still runs in 16-bit. To cut FLOPs you need
  **W8A8** (FP8 or INT8), where the tensor cores themselves run at 8 bits.
- Accuracy is decided by **what shares a scale**. Weights are static → per-channel or per-group-of-128
  is cheap, and 4-bit weights lose almost nothing. Activations are produced at run time and have
  **persistent outlier channels** up to 62× the median → hence SmoothQuant or per-token scaling.
- **In W8A8, essentially all the error is on the activation side.** Measured on a real Qwen2.5 layer:
  INT8 weights alone cost 0.0086 relative output error; adding INT8 activations costs **7× more**.
- **Measure GPTQ out of sample or you will believe a fantasy.** Scored on its own calibration
  activations GPTQ + `act_order` looks **46.6×** better than round-to-nearest; held-out it is **2.13×**
  better — statistically tied with AWQ, which costs a fraction as much to produce. Most of its
  apparent edge is calibration-set fit.
- **On A100 and A10 there is no FP8 compute** — they are Ampere. An FP8 checkpoint loads and silently
  runs as W8A16: memory saved, 2× compute win lost. FP8 W8A8 needs Ada, Hopper or Blackwell.

---

## 2 · Motivation — what led to this

Llama-3.1-70B in bf16 is **141 GB of weights**. An 80 GB A100 cannot hold it, so you need two GPUs
just to *fit*. And because batch-1 decode streams every weight byte from HBM for each token, those
141 GB set a hard floor on inter-token latency:

$$\text{ITL}_{\min} = \frac{\text{weight bytes}}{\text{HBM bandwidth}}$$

| Llama-3.1-70B weights | Size | GPUs to fit (80 GB) | A100 ITL floor | tok/s ceiling |
|---|---|---|---|---|
| bf16 | 141.1 GB | 2 | 69.2 ms | 14.5 |
| INT8 / FP8 W8A8 | 72.7 GB | 1 | 35.6 ms | 28.1 |
| INT4 W4A16 g128 | 39.8 GB | 1 | 19.5 ms | 51.3 |

So quantisation is **two levers at once**: it changes what fits, and it changes the latency floor.
That is why it is almost always applied before kernel work or parallelism tuning.

> **The small-model trap.** Compression is *not* 16/4 = 4×. Quantisers touch the linear layers inside
> the decoder blocks and leave embeddings, the LM head and norms in 16-bit. For Llama-3.1-70B the
> linears are **97.0%** of parameters → INT4 gives **3.55×**. For Qwen2.5-1.5B they are only **84.9%**
> (the 152k-row embedding table is 15.1% of the model) → the same scheme gives just **2.69×**.
> Quantisation gets *better* as models get bigger.

```mermaid
flowchart TD
    A[Need the model smaller or faster] --> B{Does bf16 fit?}
    B -- no --> C[INT4 W4A16 g128<br/>only thing that fits]
    B -- yes --> D{Latency-first or throughput-first?}
    D -- "latency, small batch" --> E[W4A16<br/>memory-bound: traffic is the win]
    D -- "throughput, deep batch" --> F{FP8 tensor cores?<br/>sm_89 or newer}
    F -- "yes: Ada/Hopper/Blackwell" --> G[FP8 W8A8 dynamic<br/>~lossless, no calibration]
    F -- "no: Turing/Ampere" --> H[INT8 W8A8<br/>+ SmoothQuant]
    C --> I{Context > 8k?}
    E --> I
    G --> I
    H --> I
    I -- yes --> J[Also set --kv-cache-dtype fp8]
    I -- no --> K[Done]
```

---

## 3 · How it solves it

### 3.1 The affine map

Every integer scheme in production is the same two-parameter map:

$$q=\operatorname{clamp}\!\Big(\Big\lfloor \tfrac{w}{s}\Big\rceil + z,\;0,\;2^b-1\Big),\qquad \hat w=(q-z)\,s$$

$$\text{asym:}\; s=\frac{\max w-\min w}{2^b-1},\; z=\Big\lfloor\frac{-\min w}{s}\Big\rceil
\qquad\qquad \text{sym:}\; s=\frac{\max|w|}{2^{b-1}-1},\; z=0$$

The entire difficulty follows from one consequence: **$s$ is set by the largest magnitude in whatever
group shares it.** One big value spends the whole grid and every other value in the group pays.
Measured on random weights with a single ~150σ outlier, per-tensor INT4 MSE is **6.7×** the g128 MSE.

### 3.2 Granularity and effective bits

Every group stores its own scale (and usually a zero point) next to the payload:

$$b_{\text{eff}} = b + \frac{b_{\text{scale}} + b_{\text{zero}}}{g}$$

| Granularity | Scales per `[N,K]` | b_eff at 4 bit | Used by |
|---|---|---|---|
| Per-tensor | 1 | 4.00 | Nothing serious for 4-bit weights; fine for FP8 activations |
| Per-output-channel | N | 4.00 | INT8/FP8 weights — the standard |
| Per-group, g = 128 | N·K/128 | **4.156** | GPTQ, AWQ — the 4-bit default |
| Per-group, g = 32 | N·K/32 | 4.625 | +0.5 bit for a little accuracy |
| MXFP4, block 32, E8M0 scale | N·K/32 | 4.25 | OCP microscaling; Blackwell, GPT-OSS |
| NVFP4, block 16, E4M3 scale | N·K/16 | 4.50 | NVIDIA Blackwell |

The FP4 formats are block floating point: a 4-bit **E2M1** element (1 sign, 2 exponent, 1 mantissa)
plus one 8-bit scale per block. NVFP4's finer 16-element block and *floating-point* E4M3 scale beat
MXFP4's power-of-two E8M0 scale on accuracy, at 0.25 bit more — a power-of-two scale cannot normalise
a block's peak to the top of the E2M1 range.

Measured INT4 round-to-nearest relative weight error on the real Qwen2.5-1.5B checkpoint, averaged
over all 28 layers:

| Projection | Shape | per-tensor | g128 | g32 |
|---|---|---|---|---|
| `q_proj` | (1536, 1536) | 0.1464 | 0.1067 | 0.0834 |
| `k_proj` | (256, 1536) | 0.1479 | 0.1081 | 0.0839 |
| `v_proj` | (256, 1536) | 0.1596 | 0.1136 | 0.0860 |
| `o_proj` | (1536, 1536) | 0.1551 | 0.1026 | 0.0817 |
| `gate_proj` | (8960, 1536) | 0.1414 | 0.1046 | 0.0823 |
| `up_proj` | (8960, 1536) | 0.1397 | 0.1043 | 0.0823 |
| `down_proj` | (1536, 8960) | **0.1860** | 0.1068 | 0.0831 |

Note `down_proj`: by far the worst per-tensor (0.1860) and ordinary once grouped. Its input is the
8960-wide MLP intermediate, where the outliers live — which is exactly the layer every quantisation
paper singles out.

### 3.3 Why activations are the hard part

Weights are static: any granularity you like, computed once, offline. Activations are produced at run
time, so a per-input-channel scale would have to be known *before* the activation exists.

Measured per-input-channel `max|x|` on the real checkpoint over 512 tokens:

| Layer | Peak | Median | Peak ÷ median | Channels > 8× median |
|---|---|---|---|---|
| `layers.0.self_attn.q_proj` | 35.7 | 0.81 | 44.2× | 3 / 1536 |
| `layers.14.self_attn.q_proj` | 32.4 | 1.66 | 19.4× | 5 / 1536 |
| `layers.27.mlp.down_proj` | 78.9 | 1.12 | **70.6×** | 434 / 8960 |

Not a long tail — a *fixed set of channels*, in the same positions for every token, getting worse with
depth. A per-tensor INT8 scale fitted to layer 27's peak is $78.9/127 = 0.62$, so the median channel
(magnitude 1.12) gets **under 2 of the 127 positive levels**.

**SmoothQuant** moves that range into the weights for free, because a diagonal rescale cancels:

$$XW^\top = \big(X\,\mathrm{diag}(s)^{-1}\big)\big(W\,\mathrm{diag}(s)\big)^{\!\top},\qquad
s_j=\frac{\max|X_j|^{\alpha}}{\max|W_j|^{1-\alpha}}$$

```mermaid
flowchart LR
    subgraph before["BEFORE"]
        X1["X — outlier channels<br/>peak/median 62×"]
        W1["W — flat<br/>easy at any precision"]
    end
    subgraph after["AFTER  ÷s , ×s"]
        X2["X/s — now flat<br/>per-tensor INT8 viable"]
        W2["W·s — rougher<br/>per-channel scales absorb it"]
    end
    X1 -->|"divide by s"| X2
    W1 -->|"multiply by s"| W2
    X2 --> P["X@W.T is bit-exact<br/>asserted with torch.allclose"]
    W2 --> P
```

In practice **$s$ is folded into the preceding LayerNorm's weight**, so the division costs nothing at
run time. That is also why SmoothQuant mappings are per-architecture: the library must know which norm
feeds which projection.

Measured on the real `layers.27.mlp.down_proj`:

| Scheme (INT8) | Relative output error | × the W8A16 error |
|---|---|---|
| INT8 **weights only** (W8A16) | 0.0086 | 1.0× |
| W8A8, per-tensor activation scale | 0.0632 | **7.3×** |
| W8A8, per-token activation scale | 0.0450 | 5.2× |
| W8A8 + SmoothQuant α=0.5, per-tensor | 0.0263 | 3.0× |
| W8A8 + SmoothQuant α=0.75, per-tensor | 0.0137 | **1.6×** |
| W8A8 + SmoothQuant α=0.5, per-token | 0.0162 | 1.9× |

**Read the first two rows.** Quantising the *weights* to INT8 costs almost nothing. Adding 8-bit
*activations* costs 7× more. In W8A8 essentially all the error is on the activation side — which is
why W4A16 with 4-bit weights can be *more* accurate than W8A8 with 8-bit everything. α=0.75 beat α=0.5
by nearly 2×, which is why smoothing strength is tuned rather than fixed.

> **α = 0 is not "no smoothing".** With $s_j = \max|X_j|^{\alpha}/\max|W_j|^{1-\alpha}$, setting α=0
> gives $s_j = 1/\max|W_j|$ — it normalises the *weight* columns instead, which measured **0.2125**
> here, far worse than leaving everything alone (0.0632). The identity is $s=1$, which is no value of
> α at all. This catches people out when they sweep α from 0 and conclude smoothing hurts.

### 3.4 Error-aware rounding: GPTQ and AWQ

Round-to-nearest minimises $\lVert W-\hat W\rVert$. Nobody cares about the weights:

$$\hat W=\arg\min_{\hat W}\ \big\lVert XW^\top-X\hat W^\top\big\rVert_2^2$$

**GPTQ** quantises one column at a time and pushes each column's rounding error onto the columns not
yet quantised, weighted by the inverse Hessian $H=2X^\top X$ of that objective:

$$\delta_{\,>j} \;=\; -\,\frac{w_j-\hat w_j}{[H^{-1}]_{jj}}\;\cdot\;[H^{-1}]_{j,\,>j}$$

`act_order` additionally sorts columns by `diag(H)`, so the columns the activations excite most are
quantised while the error budget (the unquantised remainder) is largest.

**AWQ** attacks the same objective by changing the *scale* instead of the rounding: it searches a
per-input-channel factor $s=\overline{|X_j|}^{\;\alpha}$ over a grid of $\alpha$, protecting the
channels the activations actually excite. No Hessian, no sequential pass.

#### The measurement trap

GPTQ solves a least-squares problem **against the calibration activations**, so scoring it on those
same activations is an in-sample score. AWQ fits a single scalar and cannot meaningfully overfit. With
held-out activations from text in an unrelated domain:

| INT4 g128 on `layers.27.mlp.down_proj` | Weight err | Output, in-sample | Output, held-out | Held-out vs RTN | Degradation |
|---|---|---|---|---|---|
| Round-to-nearest | 0.1096 | 0.0714 | 0.0748 | 1.00× | 1.0× |
| AWQ (α = 0.40) | **0.1460** | 0.0261 | 0.0360 | **2.08×** | **1.4×** |
| GPTQ | 0.1271 | 0.0049 | 0.0417 | 1.80× | 8.5× |
| GPTQ + `act_order` | 0.1146 | **0.0015** | **0.0351** | **2.13×** | **22.9×** |

Two separate lessons:

1. Every error-aware method has **higher weight error** than plain rounding and **lower output error**.
   AWQ has the worst weights of all (0.1460) and the second-best held-out output. Weight MSE is the
   wrong yardstick — it would make you pick RTN.
2. GPTQ + `act_order`'s in-sample output error is **46.6× lower** than RTN's; held-out it is **2.13×**
   lower. It degrades **22.9×** off-calibration against **1.4×** for AWQ. **GPTQ is fitting $X$, not
   the layer.** On this layer that still leaves it level with AWQ; on others AWQ comes out ahead. That
   is why calibration-set size and diversity are the knobs that matter, and the honest explanation for
   why GPTQ and AWQ land statistically tied in published perplexity tables despite GPTQ's far more
   elaborate machinery.

Magnitudes are layer-dependent — on `layers.13.mlp.down_proj` the same experiment gives RTN 0.0891
held-out, AWQ 1.11× and GPTQ+`act_order` 1.19×, and on a `q_proj` AWQ 1.21× against GPTQ 1.07× — but
the *pattern* is not: GPTQ's in-sample score always flatters it by roughly an order of magnitude, and
AWQ's barely moves.

### 3.5 W4A16 vs W8A8 — what each actually saves

```mermaid
flowchart LR
    subgraph w4["W4A16 — weight-only (GPTQ/AWQ/Marlin)"]
        H1[HBM: 4-bit W] --> D1[dequant in registers] --> T1["16-bit tensor core<br/>FLOPs unchanged"] --> O1[fp16 out]
    end
    subgraph w8["W8A8 — FP8 E4M3 / INT8 + SmoothQuant"]
        H2[HBM: 8-bit W] --> Q2["quantise X<br/>per-token or static"] --> T2["8-bit tensor core<br/>2× peak, fp32 accum"] --> O2[rescale → fp16]
    end
    w4 --> R1["traffic ↓ 3.5–3.9×<br/>FLOPs ↓ 0× (slightly worse)"]
    w8 --> R2["traffic ↓ 2×<br/>FLOPs ↓ 2×"]
```

So **W4A16 wins where you are memory-bound** (batch-1 decode, latency-critical serving) and **W8A8
wins where you are compute-bound** (prefill, decode at large batch). The crossover is a batch size:

Llama-3.1-70B on H100, TP=1, decode speedup vs bf16 from $t=\max(\text{bytes}/\beta,\ \text{FLOPs}/\pi)$:

| Batch | W4A16 g128 | W8A8 | W4A16 bound by |
|---|---|---|---|
| 1 | 3.55× | 1.94× | memory |
| 8 | 3.55× | 1.94× | memory |
| 64 | 3.52× | 1.94× | memory |
| 128 | 3.46× | 1.94× | memory |
| 256 | 2.44× | 1.94× | **compute** |
| 512 | 1.22× | 1.94× | compute |
| 1024 | 1.00× | 1.94× | compute |

W8A8 overtakes W4A16 somewhere around **batch 300** on this configuration. W4A16's advantage is pure
bandwidth, so it decays to 1.0× once the GEMM is compute-bound; W8A8 keeps ~2× because its 8-bit
tensor-core peak is genuinely twice the 16-bit peak. (This model ignores dequantisation ALU cost, which
pushes real W4A16 slightly *below* 1.0× at large batch.)

> Use the **[interactive page ↗](https://manujmehrotra.github.io/missing-concepts/03-quantization-for-inference/)**
> to find the crossover for your own model, GPU and TP degree, and to see which kernels your GPU
> actually has.

### 3.6 Footprint and latency floors

Weight footprint and batch-1 decode ITL floor, embeddings kept at 16-bit:

| Scheme | b_eff | Qwen1.5B | L-8B | L-70B | L-70B on T4 | A10 | A100 | H100 |
|---|---|---|---|---|---|---|---|---|
| bf16 | 16.000 | 3.09 GB | 16.06 GB | 141.11 GB | 441.0 ms | 235.2 | 69.2 | 42.1 |
| INT8 / FP8 W8A8 | 8.000 | 1.78 | 9.08 | 72.66 | 227.1 | 121.1 | 35.6 | 21.7 |
| INT4 W4A16 g128 | 4.156 | 1.15 | 5.73 | 39.77 | 124.3 | 66.3 | 19.5 | 11.9 |
| INT4 W4A16 g32 | 4.625 | 1.22 | 6.14 | 43.78 | 136.8 | 73.0 | 21.5 | 13.1 |
| NVFP4 (block 16) | 4.500 | 1.20 | 6.03 | 42.71 | 133.5 | 71.2 | 21.0 | 12.8 |
| MXFP4 (block 32) | 4.250 | 1.16 | 5.81 | 40.57 | 126.8 | 67.6 | 19.9 | 12.1 |
| INT3 g128 | 3.156 | 0.98 | 4.86 | 31.21 | 97.5 | 52.0 | 15.3 | 9.3 |

Real compression ratio (whole model, vs bf16): Qwen2.5-1.5B **2.69×**, Llama-3.1-8B **2.80×**,
Llama-3.1-70B **3.55×**.

### 3.7 KV cache quantisation is a separate lever

Weight quantisation does nothing for the KV cache, and at long context the KV cache is the binding
constraint. Separate flag (`--kv-cache-dtype fp8`), and a much easier problem — KV tensors are
per-token, so a per-token scale is natural.

KV bytes per token $=2\cdot L\cdot n_{kv}\cdot d_{head}\cdot b$:

| Model | KV dtype | KiB / token | 32k ctx / request | Concurrent 32k requests in 60 GB |
|---|---|---|---|---|
| Qwen2.5-1.5B | fp16 | 28.0 | 0.94 GB | 63 |
| Qwen2.5-1.5B | fp8 | 14.0 | 0.47 GB | 127 |
| Llama-3.1-70B | fp16 | 320.0 | 10.74 GB | 5 |
| Llama-3.1-70B | fp8 | 160.0 | 5.37 GB | 11 |

---

## 4 · Minimal production code

Nobody writes quantisation kernels. You either pull a pre-quantised checkpoint or run a one-shot
recipe, then serve it.

### 4.1 Serving (vLLM 0.35)

```bash
# vLLM reads the scheme from the checkpoint; --quantization only overrides the
# kernel backend. This is the whole deployment step.
vllm serve RedHatAI/Meta-Llama-3.1-70B-Instruct-quantized.w4a16 \
  --max-model-len 8192 \
  --kv-cache-dtype fp8 \
  --gpu-memory-utilization 0.92

# Same model, FP8 W8A8 -- but check the GPU first. On an A100 this still runs,
# silently falling back to weight-only W8A16: memory saved, compute win lost.
vllm serve RedHatAI/Meta-Llama-3.1-70B-Instruct-FP8 --tensor-parallel-size 2
```

### 4.2 Producing one (`llm-compressor` 0.15.0)

```python
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier
from datasets import load_dataset

oneshot(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    dataset=load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft[:512]"),
    recipe=GPTQModifier(
        targets="Linear",
        scheme="W4A16",            # 4-bit weights, 16-bit activations, g128
        ignore=["lm_head"],        # never quantise the head: it is the logits
        dampening_frac=0.01,
    ),
    max_seq_length=2048,
    num_calibration_samples=512,   # 128 works; 512 is the safe default
    output_dir="Qwen2.5-1.5B-Instruct-W4A16",
)
```

Swap one line for a different scheme:

```python
from llmcompressor.modifiers.quantization import QuantizationModifier
from llmcompressor.modifiers.smoothquant import SmoothQuantModifier

# FP8 dynamic: no calibration data at all (per-token activation scales).
recipe = QuantizationModifier(targets="Linear", scheme="FP8_DYNAMIC", ignore=["lm_head"])

# INT8 W8A8 for Ampere, where FP8 compute does not exist. Order matters: the
# migration has to happen before the scales are fitted.
recipe = [
    SmoothQuantModifier(smoothing_strength=0.8),
    GPTQModifier(targets="Linear", scheme="W8A8", ignore=["lm_head"]),
]
```

### 4.3 From scratch, for understanding

```python
import torch, torch.nn as nn

class QuantLinear(nn.Module):
    """Group-wise affine weight quantisation, dequantised on the fly (W4A16)."""
    def __init__(self, lin: nn.Linear, bits=4, group=128):
        super().__init__()
        W = lin.weight.data                      # [out, in]
        N, K = W.shape
        assert K % group == 0
        wg = W.reshape(-1, group).float()
        lo, hi = wg.amin(1, keepdim=True), wg.amax(1, keepdim=True)
        qmax = 2 ** bits - 1
        scale = ((hi - lo) / qmax).clamp(min=1e-12)
        zero = torch.round(-lo / scale)
        q = torch.round(wg / scale + zero).clamp(0, qmax)

        self.register_buffer("q", q.to(torch.uint8))     # real kernels pack 2/byte
        self.register_buffer("scale", scale.half())
        self.register_buffer("zero", zero.to(torch.uint8))
        self.bias, self.shape, self.group = lin.bias, (N, K), group

    def forward(self, x):
        W = (self.q.float() - self.zero.float()) * self.scale.float()
        return nn.functional.linear(x, W.reshape(self.shape).to(x.dtype), self.bias)
```

The [notebook](quantization.ipynb) also builds the **packed** version (two 4-bit values per byte) and
asserts it measures exactly 4.156 bits per weight. The only thing a production kernel adds is fusing
that unpack into the GEMM prologue.

---

## 5 · In practice / production

| Combined with | What you have to know |
|---|---|
| **Tensor parallelism** | Weights are sharded along the same axis the groups run along, so **`K / TP` must be a multiple of `group_size`**. This is the usual cause of "works at TP=2, fails at TP=8", and why some 4-bit checkpoints refuse high TP degrees. |
| **Continuous batching** | Decides the whole scheme choice. Latency-first / low QPS stays memory-bound → **W4A16**. Throughput-first with deep batches becomes compute-bound → **W8A8**. This is also the published conclusion of the Llama-3.1 quantisation study, not just a roofline prediction. |
| **KV cache quantisation** | Orthogonal flag, orthogonal win. Weight quant buys capacity + latency; FP8 KV buys concurrency at long context. Production runs both. |
| **Speculative decoding** | Compounds cleanly — quantisation lowers the per-step floor, speculation amortises steps — but both pay off in the *memory-bound* regime, so their gains partly overlap rather than multiply (concept 01). A quantised drafter is near-free. |
| **MoE** | Experts get per-expert scales; the router stays high precision. A 4-bit router changes *which experts fire*, a far worse failure than a small output error. GPT-OSS ships MXFP4 experts for exactly this split. |
| **LoRA / QLoRA** | Training-time cousin: frozen NF4 base + bf16 adapters. For *inference* quantise the merged model with GPTQ/AWQ instead — bitsandbytes NF4 optimises fine-tuning memory, not serving throughput. |
| **FlashAttention / fused kernels** | Independent. Quantisation shrinks GEMM traffic, FlashAttention shrinks attention traffic. At long context you need both; attention quantisation (FP8 QKᵀ) is the newer frontier. |

### Who ships what

| Model / stack | Native or shipped precision |
|---|---|
| DeepSeek-V3 / R1 | Trained in **FP8** — the released weights *are* the quantised model, no PTQ step. `config.json` carries `quant_method: "fp8"`, `fmt: "e4m3"`, `weight_block_size: [128, 128]`, `activation_scheme: "dynamic"` |
| GPT-OSS 120B / 20B | **MXFP4** MoE experts; that is what makes 120B fit on one 80 GB card |
| Llama-3.1 / 3.3 | Official **FP8** plus community **W4A16 / W8A8** checkpoints |
| Qwen2.5 / Qwen3 | First-party **AWQ** and **GPTQ-Int4/Int8** variants per size |
| vLLM 0.35 | compressed-tensors, GPTQModel, AutoAWQ, bitsandbytes, GGUF, AMD Quark, NVIDIA ModelOpt; `torchao` marked **deprecated** |
| TensorRT-LLM / ModelOpt | FP8 and NVFP4, calibration baked into the engine build |

### Kernel support — vLLM 0.35, from its own matrix

| Implementation | Volta | Turing | Ampere | Ada | Hopper | AMD | Intel GPU | x86 CPU |
|---|---|---|---|---|---|---|---|---|
| AWQ | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ |
| GPTQ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ |
| Marlin (GPTQ/AWQ/FP8/FP4) | ✗ | ✓* | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ |
| llm-compressor INT8 (W8A8) | ✗ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✓ |
| **llm-compressor FP8 (W8A8)** | ✗ | **✗** | **✗** | ✓ | ✓ | ✓ | ✗ | ✗ |
| bitsandbytes | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ | ✗ |
| GGUF | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✗ |

\* Turing does not support Marlin MXFP4. Volta = SM 7.0, Turing = 7.5, Ampere = 8.0/8.6, Ada = 8.9,
Hopper = 9.0. **The row to memorise is FP8 W8A8: not on Ampere, so not on A100 or A10.**

When the activation kernel is missing, vLLM does not error — it falls back to a weight-only kernel
with 16-bit activations, so W8A8 runs as W8A16 and W4A4 as W4A16. Also note: Marlin no longer
quantises activations at all (`VLLM_MARLIN_INPUT_DTYPE` was removed); 8-bit activations with 4-bit
weights now need the `humming` backend, and the documented `llm-compressor INT8 (W4A8)` hardware row
lists only Arm CPU.

---

## 6 · When to use it — typical scale

| Model size | Hardware | Recommended | Why |
|---|---|---|---|
| < 3B | Any single GPU | **Usually skip**, or FP8 if free | Already fits; the embedding table caps compression at ~2.7×, so 4-bit accuracy risk buys little |
| 7–14B | T4 16 GB / A10 24 GB | **W4A16 g128** | 8B bf16 is 16.1 GB — does not fit a T4 at all. W4A16 is 5.7 GB, leaving room for a real KV cache |
| 7–14B | A100 / H100, high QPS | **FP8 W8A8** (Hopper) / INT8 (Ampere) | Fits anyway; you want the compute win at batch, and FP8 is near-lossless |
| 30–70B | 1× 80 GB | **W4A16** — mandatory | 70B bf16 needs 141 GB; W4A16's 39.8 GB is the only way onto one GPU |
| 30–70B | 2–4× 80 GB, throughput-first | **FP8 W8A8** + TP | 72.7 GB over TP=2 is comfortable, and deep batches are compute-bound |
| 100B+ / MoE | 8× 80 GB+ | **FP8**, or **MXFP4/NVFP4** on Blackwell | At this size weights dominate everything; FP4 is the current frontier |
| Any | Long context (> 8k) | Add **FP8 KV cache** | Weight quantisation does nothing for the KV cache, which is now the real limit |

---

## 7 · Limitations and shortcomings

The constraint that bites most often is not accuracy, it is kernel coverage. **FP8 W8A8 runs only on
Ada, Hopper, Blackwell and AMD**, because 8-bit float tensor-core instructions were introduced with
Ada's SM 8.9 — Ampere's SM 8.0/8.6 cores have INT8 but no FP8 path. So on an A100 an FP8 checkpoint
loads and silently degrades to weight-only W8A16: the memory saving survives, the 2× compute win does
not.

| Shortcoming | Why it exists |
|---|---|
| W4A16 gives back its win at large batch | The saving is bandwidth, and bandwidth stops being the bottleneck past the ridge point. Dequantisation ALU work then makes it a net loss. |
| Weight-only does nothing for prefill | Prefill is compute-bound; the GEMM still executes in 16-bit. TTFT unchanged or slightly worse. |
| Small models compress poorly | Embedding and LM-head tables stay 16-bit and are 13–15% of a 1.5–8B model, capping real compression near 2.7×. |
| Calibration data shifts the result | GPTQ/AWQ fit $H$ or $s$ to whatever you calibrate on — and §3.4 shows GPTQ + `act_order`'s error grows 22.9× off-calibration. Calibrate on English chat, serve code, and the error lands where you did not look. |
| Long-context and reasoning degrade first | Errors compound along the sequence and across chain-of-thought steps, so a model that looks lossless on short QA can lose measurably on long reasoning traces. |
| INT3 and below need training | Below ~3.5 effective bits post-training rounding cannot recover; you need QAT or distillation. |
| Group boundaries constrain parallelism | `K / TP` must be divisible by `group_size`, so a g128 checkpoint can refuse high TP degrees on narrow layers. |

### How much accuracy do you actually lose?

Measured here on **Qwen2.5-1.5B-Instruct**, all 196 block linears fake-quantised in place with plain
**round-to-nearest**, perplexity on 8 × 1024 tokens of wikitext-2 test. §7 of
[the notebook](quantization.ipynb) recomputes this table; run it on CPU and you get these digits
exactly, on a GPU the model runs in bf16/fp16 and the absolute values shift by under 1%:

| Scheme | b_eff | Perplexity | × baseline |
|---|---|---|---|
| baseline (fp32) | 16.000 | 12.476 | 1.000 |
| INT8 per-channel | 8.000 | 12.514 | **1.003** |
| INT4 per-tensor | 4.000 | 20.041 | 1.606 |
| INT4 g128 | 4.156 | 14.043 | 1.126 |
| INT4 g32 | 4.625 | 13.469 | 1.080 |
| INT3 g128 | 3.156 | 34.123 | 2.735 |
| INT2 g128 | 2.156 | 1 830 642 | 146 738 |

Four things worth taking from this sweep:

- **INT8 is free** (+0.3%). It is the no-brainer that needs no justification.
- **Grouping is what makes 4-bit viable at all**: per-tensor INT4 costs +61%, g128 only +12.6%.
- **INT2 does not degrade, it collapses** — six figures. The cliff is just below ~3.5 effective bits,
  which is why INT3 and below need QAT rather than better rounding.
- **g32 really does beat g128 here** (+8.0% vs +12.6% over baseline), which contradicts the usual
  "it's within noise" claim — on a model this small, with naive rounding, the extra 0.47 bit/weight
  buys 0.57 perplexity points, **4.1% lower** than g128. The reason g128 remains the default is that the gap narrows once you use
  GPTQ/AWQ instead of RTN and move to 8B+ models, while the memory cost stays real (4 GB on a 70B).

> **Calibrate your expectations.** +12.6% perplexity for INT4 g128 looks far worse than the "~99.4%
> recovery" headline below. Three reasons, all of which matter in practice: this is **naive
> round-to-nearest**, not GPTQ or AWQ; **1.5B models are much more fragile** than the 8B–405B the paper
> measured; and **perplexity amplifies** differences that downstream task accuracy mostly absorbs. The
> lesson is not that INT4 is bad — it is that *the method and the model size do most of the work*, so
> never quote a 4-bit accuracy number without both.

The broadest public evaluation measured the whole Llama-3.1 family (8B / 70B / 405B):

| Scheme | Average recovery vs bf16 | Notes |
|---|---|---|
| FP8 W8A8 (dynamic) | ~100% | Effectively lossless at every size; the default if your GPU supports it |
| INT8 W8A8 (tuned) | ~99.75% | 1–3% degradation if *not* tuned — the tuning is the whole job |
| INT4 W4A16 g128 | ~99.4% | Worst single task ~96.9%; stayed above 96% even at 405B |

Kurtic et al., *"Give Me BF16 or Give Me Death"? Accuracy-Performance Trade-offs in LLM Quantization*
(ACL 2025, [arXiv:2411.02355](https://arxiv.org/abs/2411.02355)). Vendor-adjacent (Neural Magic /
Red Hat AI), but it is the broadest evaluation published, and its deployment conclusion — W4A16 for
synchronous serving, W8A8 for continuous batching — is exactly the roofline crossover in §3.5.

---

## 8 · What's preferred instead and why

| Alternative | When it wins | Trade-off |
|---|---|---|
| **FP8 (over INT4)** | Hopper/Ada/Blackwell, throughput-first, accuracy-critical | Only 2× compression — won't fit 70B on one GPU; useless on Ampere |
| **INT4 W4A16 (over FP8)** | Must fit on fewer GPUs; batch-1 latency; Ampere and Turing | No FLOP saving; evaporates at large batch; needs calibration |
| **A smaller model** | When an 8B at bf16 beats a 70B at INT3 — it usually does | Distillation effort; capability ceiling genuinely lower |
| **Distillation** | You control training and want a permanently cheaper model | Expensive, needs data, weeks not hours; composes *with* quantisation |
| **Structured sparsity (2:4)** | Ampere+ with sparse tensor cores, combined with quantisation | Real speedup well below the 2× spec; usually needs retraining |
| **MoE** | Cut active FLOPs rather than bytes per weight | Total memory goes *up*; routing adds latency variance |
| **Speculative decoding** | Latency-bound decode, small batch — same regime as W4A16 | Overlapping win, not additive; collapses at high batch (concept 01) |
| **KV quantisation** | Long context, concurrency-bound | Does nothing for weights or single-stream latency |
| **GPTQ vs AWQ** | GPTQ with diverse calibration data; AWQ when it is thin or you want speed | Held-out, within a few percent of each other (GPTQ+`act_order` 2.13× vs AWQ 2.08× over RTN) despite GPTQ's in-sample score looking 46.6× better |

### Which library, as of December 2026

| Library | Latest | Status |
|---|---|---|
| `llmcompressor` | 0.15.0 | **The default path** for vLLM-ready checkpoints (GPTQ, AWQ, SmoothQuant, FP8, NVFP4/MXFP4) |
| `compressed-tensors` | 0.20.1 | The checkpoint format llm-compressor emits and vLLM/transformers read |
| `gptqmodel` | 7.14.0 | Actively maintained GPTQ; successor to `auto-gptq` |
| `bitsandbytes` | 0.50.2 | NF4/INT8 for *fine-tuning* memory; not a serving-throughput choice |
| `auto-gptq` | 0.7.1 | **Unmaintained** — last release March 2024. Use `gptqmodel` |
| `autoawq` | 0.2.9 | **Stale** — last release May 2025. AWQ lives on inside llm-compressor |
| `torchao` | 0.18.0 | Fine for PyTorch-native work, but **deprecated as a vLLM backend** |

Versions read from PyPI on 2026-12-10. The tell in an interview: naming `auto-gptq` or `autoawq` as
the tool you'd reach for dates your knowledge by about two years.

---

## 9 · Interview Q&A

<details>
<summary>Why does INT4 speed up decode but not prefill?</summary>

Decode at modest batch is memory-bound: step time is weight-bytes ÷ bandwidth, so cutting bytes ~3.9×
cuts time ~3.9×. Prefill is compute-bound, and W4A16 dequantises to 16-bit before the GEMM — identical
FLOPs on the same tensor cores. You get zero, minus the dequantisation ALU overhead. To speed up
prefill you must quantise the *activations* so the GEMM itself runs on 8-bit tensor cores.
</details>

<details>
<summary>Our A100 fleet runs an FP8 checkpoint and we measured no speedup. Why?</summary>

A100 is Ampere (SM 8.0); FP8 tensor-core instructions start with Ada (SM 8.9). vLLM does not error —
it falls back to a weight-only kernel with 16-bit activations, so you get the 2× memory saving and none
of the compute win. Fix: INT8 W8A8, which Ampere does support, or Ada/Hopper hardware. Always confirm
which *kernel* was selected, not just that the checkpoint loaded.
</details>

<details>
<summary>Why can weights use per-channel scales but activations can't?</summary>

Weights are static, so any scale can be computed offline and stored. Activations are produced at run
time; a per-input-channel scale would have to be known before the activation exists, and the reduction
needed does not fuse into the GEMM's K-dimension layout. The two real answers are **per-token dynamic**
scaling (a row-wise reduction that *does* fuse) and **SmoothQuant**, which moves the per-channel range
into the weights where scales are free.
</details>

<details>
<summary>GPTQ produces weights with higher error than round-to-nearest. Is it broken?</summary>

No — that is the design. GPTQ minimises output error $\lVert XW^\top - X\hat W^\top\rVert$, not weight
error, and deliberately moves error into directions the calibration activations barely excite. Measured
on a real Qwen2.5 projection its weight error is 1.16× worse than RTN while its held-out output error is
1.8× better. Judging a quantiser by weight MSE will make you pick the worse method.
</details>

<details>
<summary>How would you tell whether a quantisation recipe is actually working?</summary>

Not on the calibration set. GPTQ least-squares against the calibration activations, so an in-sample
output error is close to meaningless — measured on a real Qwen2.5 layer GPTQ+`act_order` reads 46.6× better than RTN
in sample and 2.13× better held-out — a 22.9× degradation off-calibration. AWQ, which fits one scalar,
degrades only 1.4×. So: evaluate on held-out data in the domain you will serve, use downstream task
metrics rather than proxy loss, and treat calibration-set size and diversity as the real
hyperparameters. This is also the honest explanation for why GPTQ and AWQ tie in published tables.
</details>

<details>
<summary>What does <code>group_size=128</code> actually cost, and why not 32 everywhere?</summary>

Each group stores an fp16 scale and a 4-bit zero point, so $b_{\text{eff}} = 4 + 20/128 = 4.156$ bits.
At g=32 that becomes 4.625 bits — a further 11% of memory, 4 GB on a 70B model. The honest answer about
the accuracy it buys is "it depends": the §7 sweep on Qwen2.5-1.5B with round-to-nearest shows g32
genuinely ahead (+8.0% vs +12.6% perplexity), but that gap narrows with GPTQ/AWQ and with larger
models, where g128 is already on the flat part of the curve. Smaller groups also mean more scale
lookups per GEMM tile and a slower kernel. So g128 is the default because it is where accuracy has
*usually* flattened while metadata is still cheap — and g32 is a real option when a small model with a
cheap recipe is not recovering.
</details>

<details>
<summary>Difference between NVFP4 and MXFP4?</summary>

Same 4-bit element (E2M1: 1 sign, 2 exponent, 1 mantissa), different blocking. MXFP4 uses 32-element
blocks with a power-of-two E8M0 scale → 4.25 effective bits. NVFP4 uses 16-element blocks with a
floating-point E4M3 scale (plus an FP32 per-tensor scale) → 4.5 effective bits. NVFP4 is more accurate
because a finer block tracks local range better and an E4M3 scale can normalise a block's peak to the
top of the E2M1 range, which a power-of-two scale cannot. Both need Blackwell tensor cores; on older
GPUs they fall back to weight-only W4A16.
</details>

<details>
<summary>Why is <code>lm_head</code> almost always excluded?</summary>

It produces the logits directly, so its error is not attenuated by any downstream layer — it lands
straight in the sampling distribution, and the gap between the top two logits is often small. It is
also big and tied to the embedding in many models, so quantising it risks both the sampling behaviour
and the embedding lookup. The memory saved is modest; the risk is not.
</details>

<details>
<summary>When would you choose W8A8 over W4A16 for the same model?</summary>

When you are throughput-first and the model already fits. Deep continuous batching pushes decode past
the ridge point into compute-bound territory, where W4A16's bandwidth saving is worth nothing and
W8A8's 8-bit tensor cores give a real ~2×. The crossover is computable: for 70B on an H100 at TP=1 it
is around batch 300 (§3.5).
</details>

<details>
<summary>Can you quantise the KV cache to 4 bits as well?</summary>

FP8 KV is routine and close to free; INT4 KV is not production-standard. The KV cache is read by
attention with no opportunity to re-fit scales per group the way weights allow, and errors there
compound over the whole sequence — a corrupted early key degrades every later token. FP8 keeps enough
exponent range to be safe; 4-bit KV generally needs per-channel keys, per-token values and careful
handling of the attention sink, which is still active research.
</details>

<details>
<summary>Is quantisation-aware training worth it for inference?</summary>

Not at 8 or 4 bits — PTQ already recovers ~99–100% and takes minutes against days for QAT. QAT earns
its cost below about 3.5 effective bits, where rounding alone cannot recover (see the INT2 collapse in
§7), and in models that are already quantisation-hostile. Practical order: PTQ first, measure, reach
for QAT only if 4-bit genuinely fails your evals.
</details>

---

## 10 · Cheat sheet

| Remember | Because |
|---|---|
| **W4A16 cuts bytes; W8A8 cuts bytes *and* FLOPs** | Weight-only dequantises to 16-bit before the GEMM, so prefill and large-batch decode see nothing |
| $b_{\text{eff}} = b + (b_s+b_z)/g$ | g128 asymmetric INT4 is **4.156** bits — and real compression is lower still, because embeddings stay 16-bit |
| Scales are set by the **group maximum** | Weights: per-channel/per-group is free. Activations: outliers up to 62× the median and no offline scale → SmoothQuant or per-token dynamic |
| In W8A8 the error is **all on the activation side** | INT8 weights alone: 0.0086. Add INT8 activations: 0.0632 — 7× worse |
| **GPTQ/AWQ optimise output error**, and must be measured **held-out** | In-sample GPTQ+`act_order` looks 46.6× better than RTN; held-out, 2.13× — level with far-cheaper AWQ. Weight MSE is the wrong yardstick and in-sample output error is a trap |
| **FP8 compute needs Ada / Hopper / Blackwell** | Ampere (A100, A10) has INT8 tensor cores only — an FP8 checkpoint there quietly becomes W8A16 |
| Exclude `lm_head`; quantise the KV cache separately | Head error lands straight in the logits; KV is a different flag (`--kv-cache-dtype fp8`) and a different win |

**Interview one-liner:** *"Quantisation is a bandwidth play at small batch and a FLOPs play at large
batch — which is why the right answer is W4A16 for latency-first serving and FP8/INT8 W8A8 for
throughput-first, and why you have to check the GPU architecture before you pick."*
