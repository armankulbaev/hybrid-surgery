# hybrid-surgery

**Turn an existing HuggingFace LLM into a hybrid attention + recurrent model in minutes, on one consumer GPU — by replacing redundant attention layers with recurrent blocks distilled to imitate the originals.**

Status: research MVP, working end-to-end pipeline, first real experiment completed on Qwen2.5-Coder-0.5B-Instruct (RTX 4060 Ti 16 GB).

---

## What it does (plain language)

An LLM remembers context like a **transcript**: one KV-cache entry per token ever read. Long context = a huge pile of entries in VRAM. On a 16 GB card this pile is the main limit on context length.

Not every layer needs to keep a transcript. **Recurrent blocks** (Gated DeltaNet / Mamba-style) keep a fixed-size *summary* instead — same cost for 10 tokens or 10 million tokens of history. Summaries lose detail, so you cannot replace everything blindly.

hybrid-surgery replaces attention layers **one at a time**, and each replacement is trained to reproduce the original layer's output on the same inputs (the original stays around as a *teacher*). After every step the model is measured: perplexity **and an executable coding exam**. Go too far → roll back.

Expected headline effect (measured analytically, scales linearly): replacing 18 of 24 layers cuts Qwen2.5-0.5B KV-cache from ~12 KB/token to ~3 KB/token — i.e. 32K context costs what 8K used to.

## Results so far

Model: `Qwen2.5-Coder-0.5B-Instruct`, layer 11 → GDN (FLA), distillation on ~2M tokens (code + wikitext), RTX 4060 Ti 16 GB. Full logs: [EXPERIMENTS.md](EXPERIMENTS.md).

| Metric | Baseline | Untrained GDN | Distilled v1 | Distilled v2 |
|---|---|---|---|---|
| Perplexity (held-out corpus) | 3.9563 | 4.4525 (+12.5%) | 4.0221 (**+1.66%**) | 4.0081 (**+1.31%**) |
| Teacher/student output cosine | – | – | 0.780 | 0.809 |
| Greedy PASS@1 (14-task Python exam) | 3/14 (21.4%) | – | 2/14 | **3/14 (parity)** |
| Distillation time | – | – | ~5 min | ~15 min |

KV-cache: 12.0 → 11.5 KB/token per replaced layer (−4%; linear in layer count).
Decode speed (correctness mode, no cache): parity with baseline-without-cache (~8 tok/s); baseline cached reference: 249 tok/s.
Layer importance scan found critical layers (0, 16–17: ΔPPL +204%/+35%/+18% when bypassed) and a safe set (22, 6, 7, 23, 11, 12, 20).

## Why this exists (honest positioning)

Individual pieces of this idea exist; we have **not found an open, reproducible toolkit that connects them end-to-end on consumer hardware**. Explicitly related work:

| Project | What it does | What it does not do |
|---|---|---|
| [LoLCATs](https://github.com/HazyResearch/lolcats) | Linearizes Llama attention via distillation | One specific conversion scheme; no layer-importance scan, no task-level gating, no serving/memory story |
| [Jet-Nemotron](https://github.com/NVlabs/Jet-Nemotron) (NVIDIA) | PostNAS architecture search + new pretrained models | Produces new models, not post-hoc surgery of arbitrary checkpoints; heavy search pipeline |
| [DASH](https://arxiv.org/abs/2605.20936) | Fast differentiable NAS for hybrid attention | Search only; no distillation/deployment toolkit |
| Jamba / Zamba / Hymba / Qwen3-Next / Granite-4 | Native hybrid models | Trained from scratch or mid-trained — not conversions of your existing checkpoint |

Claims we make (falsifiable — if you know prior art, please open an issue):

1. First open-source **post-training surgery pipeline** that takes an arbitrary HF checkpoint and produces a working hybrid attention+recurrent model via per-layer teacher-student sublayer distillation — no pretraining, minutes-scale, single 16 GB GPU.
2. First to pair such replacement with a cheap **layer-importance scanner** (bypass-ΔPPL) to select candidates.
3. First to gate acceptance on an **executable task exam** (sandboxed PASS@1) rather than perplexity alone, with explicit stop rules.
4. First to document **behavioural drift** in this setting (below) and to propose drift-aware scoring for an automatic optimizer.

We do *not* claim novelty of the underlying components (attention→linear distillation is established science), nor freedom from all prior art — no exhaustive patent/academic search has been performed.

## Findings so far

### Behavioural drift (important)

Between distillation v1 (cos 0.78, ΔPPL +1.66%) and v2 (cos 0.81, ΔPPL +1.31%) — strictly better aggregate metrics — individual exam tasks flipped both ways:

| Task | baseline | v1 | v2 |
|---|---|---|---|
| ev_is_armstrong | PASS | FAIL | PASS (recovered with better distillation) |
| ev_digital_root | FAIL | FAIL | PASS (newly gained) |
| math_sieve_primes | PASS | PASS | **FAIL (lost at better PPL!)** |

Better PPL/cosine does not imply monotone improvement per capability. Consequence: an automatic optimizer must not score `= PPL`; it needs quality + behavioural stability + task performance + memory + speed.

## Evaluation methodology

Two separate metrics, never mixed:

- **Greedy PASS@1** — T=0, single deterministic attempt, sandboxed execution. The "production regime" number and primary gate.
- **Stochastic solve rate** — T=0.8, k samples per task with paired seeds across models being compared. Report per-task success rates `p_i`, then `mean(p_hybrid − p_baseline)` over tasks with a bootstrap CI over tasks (the task is the experimental unit, not the generation).

Stop rules during greedy multi-layer replacement: revert the last replaced layer if ΔPPL > +5% or greedy PASS@1 drops > 3 percentage points vs baseline.

## Install

Tested environment: Windows 11, Python 3.11, torch 2.11.0+cu128, transformers 5.5.0, fla 0.5.2 (FLA Triton kernels require CUDA; on Windows use triton-windows).

```powershell
# any venv with torch+transformers works; FLA must be installed:
pip install fla-core   # or flash-linear-attention per FLA docs
```

The repo reuses a sibling checkout of task data (`../py-nano-coder/data`) for the exam and default corpus; see `src/corpus.py` to point elsewhere.

## Quickstart

```powershell
$py = "path\to\python.exe"   # with torch/transformers/fla

# 0. sanity: whole pipeline on a tiny random model (~1 min)
& $py tests\smoke_test.py

# 1. scan which layers are cheap to replace (ΔPPL when attention bypassed)
& $py src\scanner.py --model unsloth/Qwen2.5-Coder-0.5B-Instruct --chunks 10

# 2. capture teacher inputs/outputs for a chosen layer (~2M tokens here)
& $py src\capture.py --model unsloth/Qwen2.5-Coder-0.5B-Instruct --layers 11 `
    --max-chunks 1024 --hf-dataset "Salesforce/wikitext#wikitext-103-raw-v1"

# 3. replace + distill (trains ONLY the new block)
& $py src\distill.py --model unsloth/Qwen2.5-Coder-0.5B-Instruct --layer 11 --epochs 8 --lr 2e-3

# 4a. executable exam, baseline vs hybrid
& $py src\exam.py --tag baseline
& $py src\exam.py --recipe hybrid_recipe.json --tag hybrid_L11

# 4b. stochastic solve rate (k=20 planned; k>1 enables paired comparison)
& $py src\exam.py --samples 20 --temperature 0.8 --tag ...

# 5. memory/speed benchmark
& $py src\bench.py --model unsloth/Qwen2.5-Coder-0.5B-Instruct --recipe hybrid_recipe.json
```

The trained adapter for layer 11 is committed under `checkpoints/` (~6 MB) together with `hybrid_recipe.json` — applying the recipe reproduces our hybrid without any training.

## Repository layout

```
src/
  corpus.py    text chunks: local jsonl + your txt/globs + optional HF dataset
  surgery.py   layer swap, teacher storage, causal-mask rebuild, recipe (JSON)
  capture.py   record (layer input, rope codes, teacher output) shards to disk
  distill.py   train the GDN adapter against the teacher; PPL control; ledger
  scanner.py   per-layer importance: ΔPPL with attention bypassed
  bench.py     KV bytes/token, prefill VRAM/time, decode tok/s
  exam.py      sandboxed Python exam: greedy PASS@1 and sampled solve rate
tests/
  smoke_test.py  full-pipeline test on a tiny random Qwen2 (6 stages)
results/         exam JSONs, diagnostics, distillation ledger
checkpoints/     trained adapter(s) + recipes apply them
captures/        (gitignored) captured tensors
```

## Limitations (MVP)

- Hybrid generation runs with `use_cache=False` (full prefix recompute): always correct, not yet fast. Recurrent-state integration into the cache infrastructure is the next milestone.
- Prefill ≥16K OOMs **identically on baseline** (float-mask path of sdpa in transformers 5.5 on Windows) — infra issue, unrelated to the hybrid.
- Default FLA kernels are untuned for Ada consumer GPUs: long-context prefill is currently slower than baseline despite fewer cache writes. Kernel work is deliberately deferred until quality gates pass.
- Distillation protocol is plain MSE on the attention-sublayer output; KL-on-logits variants are planned.

## Roadmap

1. [x] End-to-end pipeline + smoke test
2. [x] First real conversion: layer 11, PPL +1.31%, exam parity
3. [ ] Statistical evaluation: stochastic solve rate, k=20, paired seeds, bootstrap CI over tasks
4. [ ] Greedy multi-layer sweep over safe layers (22, 6, 7, 23, 12, 20) → curve "quality vs % recurrent"
5. [ ] Exam scale-up: 100–300 generated tasks (sandboxed parametric families)
6. [ ] Recurrent state in the cache → fast decode; honest `cached vs cached` benchmark
7. [ ] Alternative replacement blocks: KDA, Mamba-2, MLS — same protocol, comparison table
8. [ ] Automatic optimizer: maximize replacements subject to budget, score = f(quality, behavioural stability, task perf, memory, speed); CLI: `optimize --max-quality-loss 2% --target-vram 16GB`
9. [ ] Kernel autotune database per GPU fingerprint
10. [ ] Scale probe: Qwen2.5-1.5B / 3B

## Reproducibility

Every distillation run appends to `results/distill_runs.jsonl`: timestamp, hyperparameters, cos/rel error, PPL before/after, checkpoint path. Checkpoints are named `L{idx}_gdn_{stamp}_cos{value}.pt` and are never overwritten. Exams dump full JSONs into `results/`. Known nondeterminism: cuBLAS/Triton reduce determinism; expect small run-to-run variance in loss curves.

## License

MIT.
