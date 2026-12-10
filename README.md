# DL / LLM Interview Revision

🌐 Site: https://manujmehrotra.github.io/missing-concepts/

Deep Learning / Language Model internals, one folder per concept. **Notes, not a course** — charts, tables and live parameters instead of prose. Every concept answers the same ten questions, so revision is always the same shape.

| # | Concept | What it covers | Page | Notes | Notebook |
|---|---|---|---|---|---|
| 01 | Speculative Decoding | • Draft *k* tokens cheaply, verify them in one target forward pass, keep the longest correct prefix — output distribution provably unchanged<br>• n-gram → draft model → Medusa → EAGLE-3 → DFlash; a latency win at batch 1 that collapses past ~batch 32 | [Open ↗](https://manujmehrotra.github.io/missing-concepts/01-speculative-decoding/) | [md](01-speculative-decoding/README.md) | [ipynb](01-speculative-decoding/speculative_decoding.ipynb) |
| 02 | Inference Metrics &amp; Roofline | • Beyond TTFT/ITL: arithmetic intensity vs ridge point decides everything — MFU for prefill, MBU for decode, goodput for the SLO<br>• Pen-and-paper floors for any model, why `nvidia-smi` lies, and measurement on NVIDIA / AMD / Intel / TPU / Trainium | [Open ↗](https://manujmehrotra.github.io/missing-concepts/02-inference-metrics-roofline/) | [md](02-inference-metrics-roofline/README.md) | [ipynb](02-inference-metrics-roofline/inference_metrics.ipynb) |

## The spine

Every concept, in this order:

1. **TL;DR** — the 20-second interview answer
2. **Motivation** — the bottleneck before it existed, with a number that makes the pain concrete
3. **How it solves it** — mechanism, diagram, equations, tensor shapes
4. **Minimal production code** — the 5–20 lines real stacks actually use
5. **In practice** — how it combines with other techniques
6. **When to use it** — the scale at which it starts to matter
7. **Limitations** — the main constraint and *why* it exists
8. **What's preferred instead** — alternatives, when each wins, the trade-off
9. **Interview Q&A** — 6–10 questions with collapsible answers
10. **Cheat sheet** — 3–5 one-liners

## Defaults

- **Model:** `Qwen/Qwen2.5-1.5B-Instruct` (28 layers, hidden 1536, 12 Q / 2 KV heads, vocab 151936 — checked with `AutoConfig`)
- **Hardware:** no local GPU; notebooks target **T4 / A10 / A100** and auto-pick dtype + attention implementation. Concepts needing bigger hardware say so.
- **Stack:** PyTorch + 🤗 transformers, plus vLLM / peft / trl / DeepSpeed only where the concept is about them.

---

*Enable Pages: Settings → Pages → Deploy from branch → main / (root).*
