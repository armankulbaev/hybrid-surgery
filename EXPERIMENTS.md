# Experiment log

All experiments on: RTX 4060 Ti 16 GB, Windows 11, torch 2.11.0+cu128,
transformers 5.5.0, fla 0.5.2. Model unless stated:
`unsloth/Qwen2.5-Coder-0.5B-Instruct` (bf16, full precision).

Corpus for distillation/capture: 1024 chunks × 2048 tokens (~2.1M tokens) =
py-nano-coder train JSONL (Python tasks) + site-packages `*.py` + wikitext-103.
Exam: 14 hold-out Python tasks, sandboxed execution, greedy decoding,
repetition_penalty=1.05 (protocol inherited from py-nano-coder).

---

## 1. Layer importance scan (`src/scanner.py`, ΔPPL with attention bypassed)

Baseline PPL 4.0546 (scanner corpus sample). Sorted by damage:

| Layer | ΔPPL | | Layer | ΔPPL |
|---|---|---|---|---|
| 22 | +0.10% | | 12 | +1.83% |
| 6 | +0.56% | | 20 | +1.98% |
| 7 | +0.71% | | 3 | +2.16% |
| 23 | +0.73% | | 18 | +2.19% |
| 11 | +0.97% | | 10 | +2.38% |
| – | – | | **16** | **+18.54%** |
| 4/5/8/9/13/14/19/21 | +2.4…4.4% | | **17** | **+35.42%** |
| – | – | | **0** | **+204.38%** |

Conclusion: layers 0 and 16–17 are critical; a safe candidate set exists
(22, 6, 7, 23, 11, 12, 20). First target chosen: layer 11.

## 2. Distillation runs (layer 11 → GatedDeltaNet)

GDN config: head_dim=64, num_heads=7, expand_v=2.0 (value_dim=896), short conv 4.
Trained params: adapter only (~3.2M); rest of the model frozen.
Loss: MSE on attention-sublayer output vs frozen teacher, fp32, batch 8.

| Run | Epochs | LR schedule | Final cos | rel err | PPL Δ | Time |
|---|---|---|---|---|---|---|
| v1 | 3 | const 1e-3 | 0.782 | 0.623 | **+1.66%** (4.0221) | ~5 min |
| untrained ref | – | – | – | – | +12.5% (4.4525) / +22.2% (v1 init) | – |
| v2 | 8 | cosine 2e-3→0 | 0.809 | 0.588 | **+1.31%** (4.0081) | ~15 min |

Note: "untrained" replacement variance comes from random GDN init (+12.5% and
+22.2% in two draws). Both v1/v2 losses were still slowly decreasing at stop —
capacity/protocol bound, not compute bound.

## 3. Greedy PASS@1 exams (14 tasks)

| Model | PASS@1 | Notes |
|---|---|---|
| baseline | **3/14 (21.4%)** | ev_is_armstrong, it_fibonacci_gen, math_sieve_primes |
| hybrid v1 (cos .78) | 2/14 | armstrong lost; vowel_words produced wrong function name |
| hybrid v2 (cos .81) | **3/14 — parity** | armstrong recovered; digital_root gained; sieve_primes lost |

Per-task flips across distillation versions are documented in README
(behavioural drift): strictly better aggregate metrics still flipped individual
capabilities both directions.

Diagnostics (raw generations): `results/diag_*.txt`.
- ev_vowel_words fails on BOTH models differently (baseline: wrong logic;
  hybrid: renamed function) — task at the edge of base-model ability, not a
  replacement signal.

Reference points from py-nano-coder (different loading path): their base-model
number was 14.3% with unsloth 4-bit hub loading; our controlled comparison is
bf16-vs-bf16 = 21.4%.

## 4. Benchmark (warmed measurements)

| Measurement | Baseline | Hybrid (1 layer replaced) |
|---|---|---|
| KV-cache analytic | 12.00 KB/tok | 11.50 KB/tok |
| Prefill 2048 | 0.41 s | 0.41 s |
| Prefill 8192 | 5.63 s | 13.26 s |
| Decode no-cache | 8.0 tok/s | 8.3 tok/s |
| Decode cached | 249 tok/s | n/a (MVP correctness mode) |
| Peak VRAM prefill 8192 | 9.33 GB | 9.33 GB |

Findings:
- Prefill ≥16K OOMs identically on baseline (transformers 5.5 sdpa float-mask
  path, Windows) — infra issue, not hybrid-specific.
- Long-context prefill slower on default FLA kernels (untuned for Ada consumer);
  deferred until quality gates pass.

## 5. Planned next

- Stochastic solve rate k=20, T=0.8, paired seeds baseline↔hybrid,
  per-task Δ + bootstrap CI over tasks (the task is the unit of experiment).
- Greedy sweep over safe set with stop rules (ΔPPL > +5%, exam drop > 3pp).
- Exam expansion to 100–300 tasks via sandboxed parametric generation.
