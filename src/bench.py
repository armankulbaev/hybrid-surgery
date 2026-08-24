# -*- coding: utf-8 -*-
"""Бенчмарк: baseline vs гибрид (по рецепту hybrid_recipe.json).

Метрики:
  1) Аналитика KV-кэша: байт/токен по конфигу (заменённые слои кэш не пишут).
  2) Реальный prefill: пиковая VRAM и время при разных длинах контекста.
  3) Decode: tok/s с кэшем (baseline) и без кэша (корректный режим гибрида в MVP).

Пример:
    python src/bench.py --recipe hybrid_recipe.json --ctxs 2048,16384,32768
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import surgery                                 # noqa: E402


def model_weights_bytes(model):
    return sum(p.numel() * p.element_size() for p in model.parameters())


def cache_bytes(cache):
    total = 0
    layers = getattr(cache, "layers", None)
    items = layers if isinstance(layers, (list, tuple)) else [cache]
    for L in items:
        k = getattr(L, "keys", None)
        v = getattr(L, "values", None)
        if isinstance(k, torch.Tensor) and k.numel():
            total += k.numel() * k.element_size()
            if isinstance(v, torch.Tensor):
                total += v.numel() * v.element_size()
    return total


@torch.no_grad()
def prefill_once(model, seq_len):
    ids = torch.randint(0, model.config.vocab_size - 1, (1, seq_len), device="cuda")
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(ids, use_cache=True)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    cb = cache_bytes(out.past_key_values) if out.past_key_values is not None else 0
    return dt, cb


@torch.no_grad()
def gen_nocache(model, ids, n_new):
    cur = ids
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_new):
        logits = model(cur).logits[:, -1, :]
        cur = torch.cat([cur, logits.argmax(-1, keepdim=True)], dim=1)
    torch.cuda.synchronize()
    return n_new / (time.perf_counter() - t0)


@torch.no_grad()
def gen_cached(model, ids, n_new):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    model.generate(ids, max_new_tokens=n_new, do_sample=False, use_cache=True)
    torch.cuda.synchronize()
    return n_new / (time.perf_counter() - t0)


def analytic_kv(cfg, n_replaced):
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    per_layer_tok = 2 * cfg.num_key_value_heads * head_dim * 2  # K+V, bf16
    n_layers = cfg.num_hidden_layers
    base = per_layer_tok * n_layers
    hyb = per_layer_tok * (n_layers - n_replaced)
    return base, hyb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--recipe", default=None, help="hybrid_recipe.json; без него меряется только baseline")
    ap.add_argument("--ctxs", default="2048,16384")
    ap.add_argument("--gen-tokens", type=int, default=64)
    args = ap.parse_args()

    proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Модель: {args.model}")
    AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()

    if args.recipe:
        rp = args.recipe if os.path.isabs(args.recipe) else os.path.join(proj, args.recipe)
        recipe = surgery.load_recipe(rp)
        state_dir = os.path.join(proj, "checkpoints")
        surgery.apply_recipe(model, recipe, adapter_state_dir=state_dir)
        model.eval()
        print(surgery.hybrid_summary(model))

    cfg = model.config
    n_repl = len(surgery.replaced_layers(model))
    base_kv, hyb_kv = analytic_kv(cfg, n_repl)
    print(f"\n[1] KV-кэш аналитически:")
    print(f"    baseline: {base_kv/1024:.2f} КБ/токен | гибрид: {hyb_kv/1024:.2f} КБ/токен "
          f"(x{base_kv/max(hyb_kv,1):.2f} меньше)")

    w = model_weights_bytes(model)
    print(f"    веса модели: {w/2**30:.2f} ГБ")

    # прогрев: JIT-компиляция ядер (FLA/Triton) не должна попадать в замеры
    with torch.no_grad():
        model(torch.randint(0, cfg.vocab_size - 1, (1, 256), device="cuda"), use_cache=False)
    torch.cuda.synchronize()

    print(f"\n[2] Prefill (use_cache=True):")
    print(f"    {'ctx':>7} {'время,с':>9} {'пик VRAM,ГБ':>12} {'кэш,МБ':>10}")
    for s in [int(x) for x in args.ctxs.split(",")]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            dt, cb = prefill_once(model, s)
            peak = torch.cuda.max_memory_allocated()
            print(f"    {s:>7} {dt:>9.3f} {peak/2**30:>12.2f} {cb/2**20:>10.1f}")
        except torch.cuda.OutOfMemoryError:
            print(f"    {s:>7}  OOM")

    prompt_len = 1024
    print(f"\n[3] Decode, {args.gen_tokens} токенов после промпта {prompt_len}:")
    ids = torch.randint(0, cfg.vocab_size - 1, (1, prompt_len), device="cuda")
    if n_repl == 0:
        r_c = gen_cached(model, ids, args.gen_tokens)
        print(f"    baseline с кэшем : {r_c:7.2f} tok/s")
    else:
        print("    (гибрид с кэшем не генерирует — MVP-режим без состояния)")
    r_nc = gen_nocache(model, ids, args.gen_tokens)
    tag = "baseline" if n_repl == 0 else "гибрид "
    print(f"    {tag}без кэша      : {r_nc:7.2f} tok/s")


if __name__ == "__main__":
    main()
