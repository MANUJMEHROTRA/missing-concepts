# Speculative Decoding

> 🌐 **[Interactive page ↗](https://manujmehrotra.github.io/missing-concepts/01-speculative-decoding/)** · 📓 **[Notebook](speculative_decoding.ipynb)** · [Open in Colab ↗](https://colab.research.google.com/github/manujmehrotra/missing-concepts/blob/main/01-speculative-decoding/speculative_decoding.ipynb) · [← All concepts](../README.md)

Guess several tokens cheaply, check them all in one expensive forward pass, keep the longest correct prefix. The output distribution is **provably unchanged**.

---

## 1 · TL;DR

- Decoding one token at batch 1 is **memory-bandwidth bound**: you read every weight from HBM to do ~1 FLOP per byte, while a T4 wants 203. The math units sit ~99.5% idle.
- So a forward pass on *k+1* tokens costs almost the same as on 1. Let a cheap **drafter** propose *k* tokens, **verify** them in one target pass, accept the longest prefix that passes a rejection-sampling test.
- The ladder: **n-gram** (free) → **draft model** (generic) → **Medusa** heads (parallel; removed from vLLM) → **EAGLE-3** (feature-level, current default) → **DFlash** (diffusion block). Gains **collapse as batch size grows** — above ~batch 32 it usually loses.

---

## 2 · Motivation — what led to this

Autoregressive decode is **one token per full read of the weights**. For `Qwen/Qwen2.5-1.5B-Instruct` (1.54 B params, bf16 → 3.09 GB):

| GPU | HBM BW | Time to read 3.09 GB | Token ceiling | Dense bf16 | Ridge point |
|---|--:|--:|--:|--:|--:|
| T4 (16 GB) | 320 GB/s | 9.7 ms | ~104 tok/s | 65 TFLOP/s | 203 FLOP/B |
| A10 (24 GB) | 600 GB/s | 5.2 ms | ~194 tok/s | 125 TFLOP/s | 208 FLOP/B |
| A100 80 GB SXM | 2039 GB/s | 1.5 ms | ~660 tok/s | 312 TFLOP/s | 153 FLOP/B |
| H100 SXM | 3350 GB/s | 0.9 ms | ~1085 tok/s | 989 TFLOP/s | 295 FLOP/B |

**The number that matters.** One decode step does **2 FLOP per parameter** and reads **2 bytes per parameter** → arithmetic intensity ≈ **1 FLOP/byte**. A T4 needs **203** to saturate. You are using **0.5% of the GPU's math**. Verifying 8 extra tokens costs 8 × 0.047 ms = 0.38 ms of compute against a 9.7 ms memory read — *effectively free*.

That idle headroom is the whole opportunity.

---

## 3 · How it solves it

One **cycle**: the drafter proposes $\gamma$ tokens, the target scores all $\gamma+1$ positions in a single batched forward pass, and a rejection test decides how many survive.

```mermaid
flowchart LR
    A["context<br/>[B, T]"] --> B{"drafter<br/>γ cheap steps"}
    B -->|"draft ids [B, γ]<br/>+ each q"| C["target: ONE pass<br/>[B, T+γ] → logits"]
    C -->|"p for γ+1 positions"| D{"accept?<br/>min(1, p/q)"}
    D -->|"yes"| E["keep token<br/>move to next"]
    E --> D
    D -->|"no — first reject"| F["resample from<br/>p' ∝ [p−q]₊"]
    D -->|"all γ accepted"| G["+ BONUS token<br/>from p at γ+1"]
    F --> H["emit n+1 tokens<br/>TRUNCATE KV to T+n+1"]
    G --> H
    H --> A
```

A cycle always makes **at least 1 token** of progress: even on an immediate rejection, the residual resample yields one correct token from the target.

### The acceptance test (why it's lossless)

For draft distribution $q$ and target $p$ at a position, accept the drafted token $x \sim q$ with probability

$$ \Pr[\text{accept } x] = \min\left(1, \frac{p(x)}{q(x)}\right) $$

On rejection, resample from the **residual** distribution

$$ p'(v) = \frac{\big[\,p(v) - q(v)\,\big]_+}{\sum_{v'} \big[\,p(v') - q(v')\,\big]_+} $$

The two branches recombine to exactly $p$ — that is the losslessness proof (Leviathan et al. 2023; Chen et al. 2023). Greedy decoding is the degenerate case: accept iff the draft token equals $\arg\max p$.

The per-token **acceptance rate** is one minus the total variation distance:

$$ \alpha = \sum_v \min\big(p(v), q(v)\big) = 1 - \mathrm{TV}(p, q) $$

and for draft length $\gamma$, the expected tokens per cycle (including the bonus token) is a geometric sum:

$$ \mathbb{E}[\text{tokens}] = \frac{1 - \alpha^{\gamma+1}}{1 - \alpha} \qquad\Longrightarrow\qquad \text{speedup} = \frac{1}{1 + \gamma c}\cdot\frac{1 - \alpha^{\gamma+1}}{1 - \alpha} $$

where $c$ is the drafter's cost as a fraction of one target pass.

**Both terms matter.** Raising $\gamma$ grows the numerator sub-linearly but the denominator linearly, so there is a finite optimal $\gamma$:

| α | γ=2 | γ=4 | γ=8 | ceiling $1/(1-α)$ |
|--:|--:|--:|--:|--:|
| 0.50 | 1.75 | 1.94 | 2.00 | 2.0 |
| 0.60 | 1.96 | 2.31 | 2.47 | 2.5 |
| 0.70 | 2.19 | 2.77 | 3.20 | 3.3 |
| 0.80 | 2.44 | 3.36 | 4.33 | 5.0 |
| 0.90 | 2.71 | 4.10 | 6.13 | 10.0 |
| 0.95 | 2.85 | 4.52 | 7.40 | 20.0 |

> **Read the ceiling column.** At α = 0.8 you can never average more than 5 tokens per cycle however long you draft. **Invest in acceptance, not length.** The [interactive page](https://manujmehrotra.github.io/missing-concepts/01-speculative-decoding/) has sliders for α, c and γ.

### Tensor shapes in one cycle

```text
context        ids   [B, T]
draft tokens   ids   [B, γ]                     ← from drafter
───────────────────────────────────────────────────────────────
target input   ids   [B, T+γ]                   ← ONE forward pass
target logits        [B, T+γ, V]  V = 151936
   positions of interest: logits[:, T-1 : T+γ, :]   → [B, γ+1, V]
   p[i] scores the token the draft put at position T+i
───────────────────────────────────────────────────────────────
accepted             n ∈ [0, γ]
emitted              n + 1 tokens  (n accepted + 1 from target)
KV cache             roll back to T + n + 1      ← must truncate!
```

> ⚠️ **The bug everyone hits.** The target pass writes KV entries for all $\gamma$ draft positions. When only *n* are accepted you must **truncate the cache to `T+n+1`**. Forget it and the model silently conditions on tokens it never emitted — output degrades but nothing crashes.

### The drafter ladder

Everything above is independent of *where the draft comes from*. That choice is the entire design space.

#### a. n-gram / prompt lookup — zero parameters

No model at all. Take the last *n* tokens, search the context for an earlier occurrence, copy whatever followed it.

```mermaid
flowchart LR
    subgraph ctx["context"]
        M1["def load_cfg("] --> M2["path): return json"]
        DOTS["..."] --> CUR["def load_cfg(<br/>▌ cursor"]
    end
    M2 -.->|"copy 4 tokens as the draft<br/>no forward pass at all"| CUR
```

$c \approx 0$ (a string search), so even α ≈ 0.3 is profitable. Useless for open-ended generation, where nothing repeats. vLLM: `method: "ngram"`. 🤗: `prompt_lookup_num_tokens`.

#### b. Draft model — a small LLM of the same family

Run a genuinely smaller model autoregressively for $\gamma$ steps. `Qwen2.5-0.5B-Instruct` drafting for `Qwen2.5-1.5B-Instruct`, or 1B for 70B. **Tokenizers must match** (or use universal assisted decoding). Needs no training, but $c$ is large — the drafter is a real model and you pay $\gamma$ sequential passes of it.

#### c. Medusa — K parallel heads, one pass

Kill the sequential drafting cost: bolt *K* extra LM heads onto the target's own last hidden state, head *k* trained to predict position $t{+}k{+}1$. All *K* drafts come out of **one** forward pass, so $c \approx 0$.

```mermaid
flowchart LR
    BB["target backbone<br/>28 layers<br/>Medusa-1: frozen"] -->|"h [B,1,1536]"| H0["orig LM head → t+1"]
    BB --> H1["medusa head 1 → t+2"]
    BB --> H2["medusa head 2 → t+3"]
    BB --> H3["medusa head 3 → t+4"]
    H0 --> TREE["candidate tree<br/>top-s per head<br/>7 nodes = 7 positions"]
    H1 --> TREE
    H2 --> TREE
    H3 --> TREE
    TREE --> VER["ONE target pass<br/>with TREE attention mask"]
```

Each head is `Linear + SiLU` as a residual block, then the tied vocab projection. All evaluated in parallel → $c \approx 0$.

**Tree attention — why the mask is not lower-triangular.** Each head takes top-*s* candidates and the Cartesian product is verified as a tree in a single target pass. Tree siblings are **mutually exclusive futures**:

```text
tree:              mask (filled = may attend):
      r                  r a b c d e f
     / \              r  ■ · · · · · ·
    a   b             a  ■ ■ · · · · ·
   / \ / \            b  ■ · ■ · · · ·
  c  d e  f           c  ■ ■ · ■ · · ·
                      d  ■ ■ · · ■ · ·
                      e  ■ · ■ · · ■ ·
                      f  ■ · ■ · · · ■
```

Node `d` must see `r,a` but must **not** see `b` — `b` is an alternative to its own parent. So the mask is the tree's **ancestor matrix**, and position ids are tree **depth**, not sequence index: `c,d,e,f` all sit at depth 3. Build either wrong and the model reads nonsense. Verification walks root→leaf, taking the longest path whose every node passes the test.

Medusa also offers **typical acceptance** instead of rejection sampling — it uses temperature as a deviation threshold. Faster, but **no longer distribution-preserving**.

> 🚨 **Status:** vLLM removed Medusa and MLP-speculator in **v0.33.0** ([PR #61701](https://github.com/vllm-project/vllm/pull/61701)). Learn it for the tree-attention idea, which EAGLE-2/3 reuse.

#### d. EAGLE 1/2/3 — draft in feature space

EAGLE's insight: Medusa's heads are independent, which is why they degrade with depth. Instead run **one small autoregressive decoder layer** over the target's own *hidden states*, conditioned on the already-drafted token. Uncertainty gets resolved instead of ignored.

```mermaid
flowchart LR
    BB["target backbone<br/>EAGLE-3: fuse low+mid+high layers<br/>runs once per cycle"] -->|"feature f"| DL["EAGLE draft layer<br/>1 decoder block"]
    EMB["emb(token t+k)<br/>shifted by one"] --> DL
    DL --> LM["LM head<br/>(reused)"]
    LM --> TOK["draft token t+k+1<br/>+ its feature"]
    TOK -.->|"autoregressive in feature space, γ times<br/>cheap: 1 layer, not 28"| DL
```

The shifted token embedding is **exactly what Medusa heads lack**. Medusa is parallel-but-blind; EAGLE is sequential-but-informed, and its layer is cheap enough that the sequential cost doesn't matter.

| Version | What changed |
|---|---|
| **EAGLE-1** | Predict the next *feature*, then decode it to a token. Static draft tree. |
| **EAGLE-2** | Same drafter, but the tree is built **dynamically** from the drafter's own confidence — deeper where it is sure. |
| **EAGLE-3** | Drops feature prediction, predicts **tokens** directly, fuses low/mid/high backbone layers, trains with multi-step simulation ("training-time test") so train and inference match. Removing the feature constraint is what lets it **scale with data**. |

EAGLE-3 ([arXiv:2503.01840](https://arxiv.org/abs/2503.01840), NeurIPS 2025) reports up to **6.5×** over vanilla AR and ~**1.4×** over EAGLE-2 at batch 1 — the paper's own numbers at batch 1; see §7.

#### e. Current state of the art

| Method | Drafter | Trained? | Status (Dec 2026) |
|---|---|---|---|
| **n-gram / suffix** | string match on context | no | `ngram`, `ngram_gpu`, `suffix` in vLLM. Free; best for echo-heavy work. |
| **Draft model** | small LLM, same tokenizer | no | `draft_model`. Baseline everyone starts from. |
| **Medusa** | K parallel heads | yes (heads only) | **Removed from vLLM in v0.33.0.** Historical. |
| **MTP** | extra heads trained into the base model | yes (pretrain) | `mtp`. Ships with the weights (DeepSeek-style). |
| **EAGLE-3** | 1 decoder layer over fused features | yes (small, ~hours) | `eagle3`. The practical default; many released checkpoints. |
| **DFlash** | diffusion LM, non-causal, whole block in 1 pass | yes | `dflash` (vLLM ≥ 0.20, PR #38300). Claims 2–3× larger speedups than EAGLE-3 on synchronous requests. |

Direction of travel: **drafting is getting cheaper per proposed token** (γ sequential passes → 1 parallel pass → 1 block pass) while **acceptance is getting higher** (independent heads → feature-autoregressive → token-direct with fused features). Both terms of the formula, attacked separately.

---

## 4 · Minimal production code

### vLLM — what you actually ship

```python
from vllm import LLM, SamplingParams

# EAGLE-3: the practical default when a checkpoint exists for your target.
llm = LLM(
    model="meta-llama/Llama-3.1-8B-Instruct",
    speculative_config={
        "method": "eagle3",
        "model": "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
        "num_speculative_tokens": 5,
    },
    max_model_len=4096,
)

# n-gram: zero extra weights, great for summarisation / RAG / code edits
#   "method": "ngram", "num_speculative_tokens": 5,
#   "prompt_lookup_min": 2, "prompt_lookup_max": 5,
#
# Other current methods: draft_model | ngram_gpu | suffix | mtp | dflash
# (medusa and mlp_speculator were REMOVED in v0.33.0)
```

```bash
# Same thing as a server flag — JSON, not Python
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --speculative-config '{"method":"eagle3",
                         "model":"yuhuili/EAGLE3-LLaMA3.1-Instruct-8B",
                         "num_speculative_tokens":5}'

# Then watch these in /metrics — they decide whether to keep it on:
#   vllm:spec_decode_draft_acceptance_rate   (your α)
#   vllm:spec_decode_num_accepted_tokens     (per step)
```

> 💡 **Interview-grade detail.** Always quote the **acceptance rate** as the thing you monitor. Speculative decoding is the one optimisation that can make you *slower*, and α tells you which side of break-even you're on. Tie it to the formula: you need $\mathbb{E}[\text{tokens}] > 1 + \gamma c$.

### 🤗 transformers — one keyword

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

tok    = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct")
target = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-1.5B-Instruct",
                                              torch_dtype="auto", device_map="cuda")
draft  = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct",
                                              torch_dtype="auto", device_map="cuda")

ids = tok("Explain speculative decoding.", return_tensors="pt").to("cuda")

out = target.generate(**ids, max_new_tokens=128,
                      assistant_model=draft)      # ← speculative decoding

# No draft model? n-gram / prompt lookup instead:
out = target.generate(**ids, max_new_tokens=128,
                      prompt_lookup_num_tokens=5)

# Mismatched tokenizers → universal assisted decoding:
#   target.generate(**ids, assistant_model=other_family,
#                   tokenizer=tok, assistant_tokenizer=other_tok)
```

Assisted generation supports **greedy and sampling only** — not beam search. It is a latency optimisation for batch 1; `transformers` is not where you serve this at scale.

### From scratch — the loop that is actually asked for

```python
@torch.no_grad()
def speculative_step(target, draft, ids, gamma=4, temperature=1.0):
    """One draft-verify cycle. Returns the accepted tokens (>= 1)."""
    # 1. DRAFT: gamma cheap autoregressive steps, keeping each q
    cur, qs, proposed = ids, [], []
    for _ in range(gamma):
        q = softmax_t(draft(cur).logits[:, -1], temperature)   # [B, V]
        t = torch.multinomial(q, 1)                            # [B, 1]
        qs.append(q); proposed.append(t)
        cur = torch.cat([cur, t], dim=-1)

    # 2. VERIFY: ONE target pass over context + all gamma drafts
    logits = target(cur).logits                                # [B, T+gamma, V]
    T = ids.shape[1]
    ps = [softmax_t(logits[:, T - 1 + i], temperature) for i in range(gamma + 1)]

    # 3. ACCEPT: modified rejection sampling, left to right
    out = []
    for i in range(gamma):
        x = proposed[i]
        p_x, q_x = ps[i].gather(-1, x), qs[i].gather(-1, x)
        if torch.rand_like(p_x) < (p_x / q_x).clamp(max=1.0):
            out.append(x)                                      # accepted
        else:
            resid = (ps[i] - qs[i]).clamp(min=0)                # residual p'
            out.append(torch.multinomial(resid / resid.sum(-1, keepdim=True), 1))
            return torch.cat(out, dim=-1)                      # reject -> stop
    out.append(torch.multinomial(ps[gamma], 1))                # BONUS token
    return torch.cat(out, dim=-1)
```

The [notebook](speculative_decoding.ipynb) runs this against `Qwen2.5-1.5B-Instruct`, asserts the output distribution matches plain sampling with a chi-square test, and benchmarks it — plus `MedusaHead` and `EagleHead` as real `nn.Module`s with their training objectives.

---

## 5 · In practice / production

Speculative decoding is a **decode-time latency** optimisation, and it composes with the rest of the stack along a different axis than the parallelism techniques:

| Combined with | How they interact |
|---|---|
| **Continuous batching** | *Tension.* Batching fills the idle FLOPs that speculation wants to spend. They compete for the same resource — see §7. |
| **Paged KV cache** | Must support **rollback**: rejected draft positions have to be freed. This is why speculation is a core server feature, not a wrapper. |
| **Tensor parallelism** | Orthogonal and complementary. The drafter is usually small enough to replicate on every rank rather than shard; EAGLE's single layer is TP-sharded with the target. |
| **Quantisation (AWQ/GPTQ/FP8)** | Stacks well, and *raises* the benefit: fewer weight bytes shortens the memory read, so verification is an even larger share of a cheaper pass. Quantise the drafter too. |
| **Chunked prefill** | Independent — prefill is already compute-bound, so there is nothing to speculate on. |
| **FlashAttention / paged attention** | Needs a kernel that accepts an **arbitrary mask** for tree verification, not just causal. The main reason tree methods land in servers slowly. |

**Who uses it:** vLLM, SGLang and TensorRT-LLM all ship it; NVIDIA NIM exposes it as a deployment option. DeepSeek-V3-style **MTP** heads bake the drafter into pretraining, so the model arrives speculation-ready. Local runtimes (llama.cpp, Ollama) use draft models, where batch 1 is the normal case and gains are largest.

---

## 6 · When to use it — typical scale

Unusually among inference optimisations, the deciding axis is **not model size — it is batch size**.

| Regime | Concurrency | Verdict | Setting |
|---|---|---|---|
| Local / single user | batch 1 | **Always on.** The textbook case; the GPU is ~99% idle on math. | EAGLE-3 if a checkpoint exists, else 0.5–1B draft model, γ=4–8 |
| Interactive, latency-SLO | batch 2–8 | **Yes.** Still clearly profitable. | EAGLE-3, γ=3–5 |
| Moderate load | batch 8–32 | **Measure.** Benefit shrinking; needs dynamic γ. | γ=1–3, or disable above a queue-depth threshold |
| Throughput serving | batch ≳ 32 | **Usually off.** Reported to drop *below* 1.0× — you pay for rejected drafts with no idle FLOPs left to absorb them. | disable; batching already saturates the GPU |
| Echo-heavy workloads | any | **n-gram, always.** Summarisation, RAG, code edit, JSON rewrite — α is high and c ≈ 0. | `method: "ngram"` |
| Long-context prefill | any | **No effect.** Prefill is compute-bound already. | — |

Model size matters only through $c$: the bigger the target, the cheaper a fixed drafter looks in relative terms. A 1B drafter for a 70B target is $c \approx 0.014$ — nearly free. The same 1B drafting for a 1.5B target is $c \approx 0.7$ and loses. **Big targets make speculation easier, not harder.**

---

## 7 · Limitations and shortcomings

Speculative decoding spends idle FLOPs, so it only pays while FLOPs *are* idle. Continuous batching spends the same headroom on other users' tokens, and at high concurrency the GPU is already compute-bound — verification stops being free, and every rejected draft becomes pure waste. Reported speedups therefore decay from ~1.8× at batch 1 toward 1.3–1.4× by batch 64, and older drafters fall below 1.0× (slower than no speculation) around batch 24.

> 🚨 **Measured regressions, not hypotheticals.** A 2026 vLLM evaluation on AMD GPUs reports EAGLE-3 at **0.44× of baseline** on Qwen3-8B in a one-drafted-token configuration, and an independent H100 run on Qwen3-VL-8B measured **1.23–1.26×** where the paper's headline is 3–6.5×. Paper numbers are batch 1, best-case checkpoints, specific hardware. **Always measure on your own traffic.**

Three more constraints worth naming:

- **Tokenizer coupling.** Draft and target must share a vocabulary, or you need universal assisted decoding, which adds per-step detokenise/retokenise cost.
- **Trained drafters are per-target.** An EAGLE-3 head is trained against *one* backbone. Fine-tune your model and the drafter's α drifts; you retrain it.
- **Lossless only with the right test.** Rejection sampling preserves $p$ exactly. Medusa's "typical acceptance" deliberately relaxes this, using temperature as a deviation threshold — faster, but no longer distribution-preserving. Know which one you are running.

---

## 8 · What's preferred instead and why

| Technique | Attacks | Wins when | Trade-off |
|---|---|---|---|
| **Continuous batching** | throughput | Many concurrent users. *First* thing to reach for. | Raises per-user latency; directly competes with speculation. |
| **Quantisation (FP8/AWQ/INT4)** | the memory read itself | Almost always. Shrinks the bytes rather than amortising them. | Small quality loss; needs calibration + kernel support. |
| **GQA / MQA, paged KV** | KV cache bandwidth | Long contexts, large batches. | Architectural — decided at pretraining. |
| **MTP (heads in pretraining)** | same as speculation | You control pretraining, or the model ships with them. | Can't retrofit to an existing checkpoint. |
| **Smaller / distilled model** | everything | The small model is good enough. | Real quality loss — speculation's whole point is keeping the big model's distribution. |
| **Prefix / KV caching** | prefill, repeated prompts | Shared system prompts, multi-turn chat. | Nothing for decode of novel text. |

**The honest ordering for a latency problem:** quantise first (shrinks the bottleneck), then speculate (amortises what's left), then tune batching to taste. For a *throughput* problem, batch first and leave speculation off.

---

## 9 · Interview Q&A

<details>
<summary><b>Why is speculative decoding lossless? Prove it in one line.</b></summary>

Accept with $\min(1, p/q)$; on rejection sample from $p' \propto [p-q]_+$. Summing the accept and reject branches gives $q(x)\min(1,p(x)/q(x)) + (1-\beta)p'(x) = p(x)$ for every token. The marginal is exactly the target's — so it is the same distribution, not an approximation.
</details>

<details>
<summary><b>Where does the free lunch come from? Why isn't verifying γ+1 tokens γ+1 times the work?</b></summary>

Batch-1 decode is memory-bandwidth bound: the cost is dominated by streaming the weights from HBM, which happens once per pass regardless of sequence length. Arithmetic intensity is ~1 FLOP/byte against a T4's ridge point of 203, so there is ~200× FLOP headroom. The extra γ positions consume idle math units, not extra bandwidth.
</details>

<details>
<summary><b>Your acceptance rate is 0.85 but you measured a slowdown. What happened?</b></summary>

Three usual suspects. (1) **γ too large**: the $1+\gamma c$ denominator grows linearly while accepted tokens saturate — try a smaller γ. (2) **Batch too large**: at high concurrency the GPU is compute-bound, so verification is no longer free and rejects are pure loss. (3) **Drafter too expensive**: c is high — a 1B drafter for a 7B target is marginal. Also check the drafter isn't competing with the target for the same SMs.
</details>

<details>
<summary><b>Medusa vs EAGLE — what is the actual architectural difference?</b></summary>

Medusa adds *K independent* heads on the final hidden state; head *k* predicts position $t{+}k{+}1$ without seeing head $k{-}1$'s output, so accuracy decays with depth. EAGLE runs *one* small decoder layer **autoregressively**, feeding back both the hidden feature and the embedding of the token just drafted — uncertainty gets resolved instead of ignored. Medusa is parallel-but-blind; EAGLE is sequential-but-informed, and its layer is cheap enough that the sequential cost doesn't matter.
</details>

<details>
<summary><b>Why can't the tree verification mask be lower-triangular?</b></summary>

Tree siblings are mutually exclusive futures. A node must attend to its *ancestors* only — never to a sibling of its parent, which represents a different continuation. So the mask is the tree's ancestor matrix, and position ids must encode tree **depth**, not index in the flattened buffer. Get either wrong and the model conditions on contradictory tokens.
</details>

<details>
<summary><b>When would you pick n-gram drafting over a trained EAGLE head?</b></summary>

When output heavily echoes input: summarisation, RAG with quoting, code editing, JSON/schema rewriting, translation of boilerplate. The drafter cost is a string search (c ≈ 0), so even a 30% hit rate pays, and there is nothing to train or keep in sync with the target. It is also the only option when you can't train anything or no checkpoint exists for your model.
</details>

<details>
<summary><b>How does speculative decoding interact with continuous batching?</b></summary>

They compete for the same idle FLOPs. Batching fills them with other users' tokens; speculation fills them with guesses. At batch 1 speculation wins outright; past roughly batch 32 reported speedups fall below 1.0×. Mature servers therefore make γ dynamic — speculate aggressively when the queue is shallow, back off or disable as it fills.
</details>

<details>
<summary><b>What's the expected number of tokens per cycle, and what does it imply about γ?</b></summary>

$\mathbb{E}[\text{tokens}] = (1-\alpha^{\gamma+1})/(1-\alpha)$, which saturates at $1/(1-\alpha)$ as $\gamma \to \infty$. So α alone caps you: at α = 0.8 you can never average more than 5 tokens per cycle however long you draft. Since cost grows linearly as $1+\gamma c$, the optimum is finite and modest — typically γ = 3–8. **Invest in acceptance, not length.**
</details>

<details>
<summary><b>What has to change in the KV cache to support this?</b></summary>

It needs cheap **rollback**. The verification pass writes KV for all γ draft positions; if only *n* are accepted, entries past $T{+}n{+}1$ must be discarded. With a paged cache that's dropping block references. Tree verification is harder still: it needs an arbitrary (ancestor) attention mask rather than a causal one, which is why tree methods reach production servers slowly.
</details>

<details>
<summary><b>Is the drafter's temperature the same as the target's?</b></summary>

It doesn't have to be, and matching the target's isn't always best — losslessness holds for *any* proposal q, since the correction only depends on the measured p and q. But α = 1 − TV(p,q) is maximised by making q close to p, so you usually sample the drafter at the target's temperature. A common trick is drafting slightly greedier than the target: it lowers draft entropy and raises hit rate on the easy, low-entropy positions where most acceptance comes from.
</details>

---

## 10 · Cheat sheet

- **The whole idea:** batch-1 decode wastes ~99.5% of the GPU's math, so verifying *k+1* tokens costs the same as 1. Guess, verify, keep the correct prefix.
- **The formula:** $\text{speedup} = \frac{1}{1+\gamma c} \cdot \frac{1-\alpha^{\gamma+1}}{1-\alpha}$ — acceptance in the numerator, drafter cost in the denominator. Both must be right.
- **Lossless:** accept at $\min(1, p/q)$, resample from $[p-q]_+$. Same distribution, provably. And $\alpha = 1 - \mathrm{TV}(p,q)$.
- **The ladder:** n-gram (free) → draft model (easy) → Medusa (parallel heads, dropped by vLLM) → EAGLE-3 (feature-level, the default) → DFlash (diffusion block).
- **The catch:** it is a *latency* win, not throughput. Gains shrink with batch size and can go below 1.0× past ~batch 32. Monitor α; make γ dynamic.

---

## Sources

- [Leviathan et al. — Fast Inference from Transformers via Speculative Decoding (arXiv:2211.17192)](https://arxiv.org/abs/2211.17192) · [Chen et al. (arXiv:2302.01318)](https://arxiv.org/abs/2302.01318)
- [Medusa: Multiple Decoding Heads (arXiv:2401.10774)](https://arxiv.org/abs/2401.10774) · [EAGLE-3 (arXiv:2503.01840)](https://arxiv.org/abs/2503.01840)
- [vLLM — Speculative Decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/) · [vLLM — EAGLE draft models](https://docs.vllm.ai/en/latest/features/speculative_decoding/eagle/) · [PR #61701 — remove Medusa](https://github.com/vllm-project/vllm/pull/61701)
- [vLLM Speculators — DFlash](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dflash/) · [vLLM — Speculative decoding on AMD GPUs (regression data)](https://vllm.ai/blog/2026-08-23-speculative-decoding-amd-gpus)
- [🤗 transformers — Assisted decoding](https://huggingface.co/docs/transformers/en/assisted_decoding) · [NVIDIA A100 datasheet](https://www.nvidia.com/content/dam/en-zz/Solutions/Data-Center/a100/pdf/a100-80gb-datasheet-update-a4-nvidia-1485612-r12-web.pdf)
