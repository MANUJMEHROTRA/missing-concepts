---
name: "concept-revision-builder"
description: "Use when the user names a Deep Learning / LLM concept for their interview revision repo: asks output options, then builds a per-concept folder (notebook, markdown, minimal docs-style github.io page) and updates README."
---
 
# Concept Revision Builder
 
The user is preparing for interviews. They know the gist of most concepts but forget the details quickly. Each concept they name goes into its own folder in a **revision repo** hosted on GitHub Pages. These are **notes, not a course**: keep everything minimal and easy to scan. Prefer **charts, tables and interactive parameters** over long prose.
 
Unless the user says otherwise, the domain is **Deep Learning / Language Models**.
 
---
 
## Step 1 — Ask which outputs to build (always)
 
Ask with `AskUserQuestion`, **multiSelect: true**:
> Which outputs do you want for **<Concept>**?
> 1. **Jupyter notebook**: runnable on T4/A10/A100
> 2. **Markdown notes**: a `README.md` in the concept folder
> 3. **github.io page**: a minimal docs-style interactive page
 
If the user already said which ones, skip the question. If nobody answers, build all three. Ask at most one round of questions.
 
## Step 2 — Defaults
- **Model:** `Qwen/Qwen2.5-1.5B-Instruct`. Change it only if the user names another model. Use real config numbers in examples (28 layers, hidden 1536, 12 Q heads / 2 KV heads, vocab ~151k), and check them with `AutoConfig`.
- **Hardware:** the user has **no local GPU** and runs on **T4, A10 or A100**. When a concept needs bigger hardware (H100/B200, multi-node), say so clearly.
- **Stack:** PyTorch + 🤗 transformers. Add peft/trl/vLLM/DeepSpeed/Megatron/FSDP only when the concept is about them.
 
---
 
## Step 3 — Content spine (the same order in every output)
 
Every concept answers these questions **in this order**. They are the key ideas to deliver.
 
1. **TL;DR**: 2–3 bullets, the answer you'd give in 20 seconds in an interview.
2. **Motivation — what led to this**: the problem or bottleneck before it existed, with a number that makes the pain concrete (memory, FLOPs, latency, bandwidth).
3. **How it solves it**: the core mechanism. Use a small diagram/SVG plus the key equation(s) and tensor shapes.
4. **Minimal production code**: how it actually looks in real stacks. Show the 5–20 lines that are used in practice (for example a `vLLM`/`transformers`/`torch.distributed`/`Megatron`/`DeepSpeed` config or call), not a toy. Optionally add a short from-scratch version for understanding.
5. **In practice / production**: how it is **combined with other techniques**. *Example: Tensor Parallelism is used together with Pipeline, Data (FSDP/ZeRO), Context and Sequence Parallelism (3D/4D parallelism). TP usually stays within a node over NVLink, PP goes across nodes, and DP is the outermost layer.* Name the frameworks and real models that use it.
6. **When to use it — typical scale**: a table of the **model-size range / sequence length / GPU count** at which this concept becomes necessary or worth it (for example <7B: not needed; 7–70B: TP=2–8; 70B+: TP+PP+DP).
7. **Limitations and shortcomings**: always include **one paragraph of 40–50 words** explaining the main constraint and *why* it exists. *Example: FlashAttention-4 targets Hopper/Blackwell-class GPUs only, because it relies on their specific hardware features (TMA, warp-specialised async pipelines, new tensor-core instructions), so it doesn't run on T4/A10/A100.* Check hardware and version claims with a quick web search; don't rely on memory.
8. **What's preferred instead and why**: a comparison table of the alternatives, with columns for when each one wins and its trade-off.
9. **Interview Q&A**: 6–10 questions, with collapsible answers.
10. **Cheat sheet**: 3–5 one-liners to remember.
 
Keep each section short. Use a table or chart whenever one would replace a paragraph.
 
---
 
## Step 4 — Folder layout
 
```
<repo>/
├── index.html            # landing page: concept cards
├── concepts.json         # manifest: [{id, title, folder, bullets:[..], outputs:{page,md,nb}}]
├── assets/
│   ├── docs.css          # shared minimal styling
│   └── docs.js           # builds the left nav from concepts.json and the right TOC from headings, plus scroll-spy
├── README.md             # repo index table
├── .nojekyll
└── 01-tensor-parallelism/
    ├── index.html        # option 3
    ├── README.md         # option 2
    └── tensor_parallelism.ipynb   # option 1
```
- Name folders `NN-kebab-name`, using the next free number. If the concept already exists, **update** that folder instead of duplicating it.
- Work out `<user>/<repo>` from `git remote get-url origin`. If there's no remote, use the placeholders `{GH_USER}`/`{REPO}` and tell the user.
- Create `assets/` and `.nojekyll` on the first run, and reuse them after that.
 
---
 
## Step 5 — Outputs
 
### Option 3: minimal docs-style github.io page
The layout copies GitHub/Docusaurus-style docs, as **three columns**:
 
```
| Left sidebar (240px)   | Main content (max ~760px)   | Right sidebar (200px)      |
| All concepts (from     | Spine sections 1–10         | "On this page" TOC built   |
| concepts.json), active | as <h2 id>                  | from h2/h3, scroll-spy     |
| one highlighted        |                             | highlights current section |
```
- Both sidebars are sticky and scroll independently. On mobile, the left sidebar collapses behind a ☰ button and the right TOC is hidden.
- **Minimal look:** system font stack, one accent colour, lots of white space, light/dark following `prefers-color-scheme`, no heavy frameworks. Each page HTML holds only its content and links `../assets/docs.css` and `../assets/docs.js`.
- **CDN only** (jsDelivr/cdnjs): KaTeX for math, Chart.js for charts, highlight.js for code. Draw diagrams in inline SVG.
- **Build intuition with interactivity.** Add at least one live control on every page, for example:
  - sliders/inputs (model size, TP degree, seq len, batch, GPU type) that recompute a **table and chart** live, such as memory per GPU or communication volume,
  - a GPU picker (T4/A10/A100/H100) that shows whether the technique is supported or fits,
  - toggles to compare it before and after the technique, or against an alternative.
- Code blocks have a copy button. Q&A uses `<details>`.
- The header shows a ← Home link and links to the notebook (with its Colab link) and the markdown notes.
- Use `localStorage` only for nice-to-haves, wrapped in try/catch.
 
### Option 2: Markdown notes (`<folder>/README.md`)
Use the same spine and headings. Use Mermaid for diagrams, `$$` for math, tables, and `<details>` for answers. Link to the page and the notebook at the top.
 
### Option 1: Jupyter notebook
- Build it with `nbformat`. Include a Colab badge, a GPU requirements table (T4/A10/A100: fits? dtype? VRAM?), and a pinned pip install.
- Add an auto-config cell: bf16 + FlashAttention-2 when compute capability is 8 or higher (A10/A100), otherwise fp16 + sdpa (T4), with a CPU fallback.
- Follow the spine: show the motivation numerically, then a from-scratch version, then the production API version, a benchmark (time/memory), and plots.
- Check correctness with `assert torch.allclose`. Add a tiny CPU smoke path. Keep runtime under about 10 minutes on a T4.
- For multi-GPU concepts (TP/PP/FSDP), simulate them on a single GPU or CPU (for example with `torch.distributed` gloo and 2 processes, or with manual sharding math), and show the real multi-GPU launch command in markdown.
 
---
 
## Step 6 — Update the indexes (EVERY time, no exceptions)

**The root `README.md` is the repo's front door. Updating it is not optional and not a
follow-up task — a concept that isn't in that table does not exist.** Do this in the same
turn as building the concept, before you reply, even when the user only asked for one
output, even when you are only *editing* an existing concept, and even when the user never
mentioned the README.

Update all three, in this order:

1. **`concepts.json`**: add or update the entry. The left nav and the landing page both read from it.
2. **Root `index.html`**: a minimal card grid with one card per concept: the title, 1–2 bullets, and Page / Notes / Notebook links.
3. **Root `README.md`**: the index table, sorted by number:
 
```markdown
# DL / LLM Interview Revision
🌐 Site: https://<user>.github.io/<repo>/
 
| # | Concept | What it covers | Page | Notes | Notebook |
|---|---|---|---|---|---|
| 01 | Tensor Parallelism | • Splits weight matrices across GPUs within a node<br>• Combined with PP/DP/CP; used for ~13B+ models | [Open ↗](https://<user>.github.io/<repo>/01-tensor-parallelism/) | [md](01-tensor-parallelism/README.md) | [ipynb](01-tensor-parallelism/tensor_parallelism.ipynb) |
```
- 1–2 bullets per row. Every link must be clickable. Use `—` for outputs that weren't built.
- The bullets must match the concept's own TL;DR. If you revise a concept's TL;DR, revise its README row in the same edit — a stale row is worse than a missing one.
- Keep the **Publishing** section describing how the site deploys. In this repo that is
  `.github/workflows/pages.yml` on every push to `main` (Pages source = *GitHub Actions*),
  **not** "Deploy from branch". If the repo has no workflow yet, say so instead of
  documenting a mechanism that isn't there.

Two READMEs exist and both matter — don't confuse them:

| File | Role | Updated when |
|---|---|---|
| Root `README.md` | repo index: one table row per concept | **every** run, always |
| `<NN-concept>/README.md` | the concept's own Markdown notes (option 2) | when option 2 was picked, or when its content changes |

## Step 7 — Verify
- Open the page with a headless browser: no console errors, both sidebars render, the TOC scroll-spy works, and the charts and sliders update.
- All relative links resolve. The notebook passes `nbformat.validate`.
- Every hardware, version and scale claim was checked by a web search.
- **Re-read the root `README.md` and confirm the concept has a row, the number and folder
  match `concepts.json`, and all three links resolve.** Check it against `concepts.json`
  programmatically rather than by eye — one row per entry, same ids, same folders.
- Every number you publish was computed, not recalled, and the page, the notes and the
  notebook all quote the *same* run. If the notebook is the source of a table, the table
  must be reproducible by running the notebook.
 
## Step 8 — Finish
Reply in 2–4 lines: the folder, which outputs were built, the github.io URL, **that the root
`README.md`, `index.html` and `concepts.json` were updated**, and anything left unchecked.
Don't commit or push unless the user asks.