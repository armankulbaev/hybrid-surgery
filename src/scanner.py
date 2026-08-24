# -*- coding: utf-8 -*-
"""Сканер важности слоёв: какие attention безопаснее всего заменять.

Метод: для каждого слоя "выключаем" его attention (выход = ноль) и меряем PPL
на общем корпусе. Чем меньше дельта PPL — тем меньше слой привносит уникальной
работы, тем дешевле его заменить рекуррентным блоком.

Это верхняя оценка риска (рекуррентный блок всё же передаёт хоть что-то),
но хорошая эвристика порядка замены.

Пример:
    python src/scanner.py --model Qwen/Qwen2.5-Coder-0.5B-Instruct --chunks 10
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from corpus import perplexity                 # noqa: E402


class ZeroAttention(nn.Module):
    """Обёртка: зовёт оригинал, но возвращает нули вместо выхода."""

    def __init__(self, orig):
        super().__init__()
        self.orig = orig

    def forward(self, *a, **k):
        out = self.orig(*a, **k)
        return torch.zeros_like(out[0]), out[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--chunks", type=int, default=10)
    ap.add_argument("--chunk-len", type=int, default=1024)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Модель: {args.model}")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    n_layers = len(model.model.layers)

    ppl_full = perplexity(model, tok, chunk_len=args.chunk_len, n_chunks=args.chunks)
    print(f"PPL baseline: {ppl_full:.4f}\n")

    results = []
    for i in range(n_layers):
        attn = model.model.layers[i].self_attn
        saved = model.model.layers[i].self_attn
        zero = ZeroAttention(attn)
        model.model.layers[i].self_attn = zero
        ppl_i = perplexity(model, tok, chunk_len=args.chunk_len, n_chunks=args.chunks)
        model.model.layers[i].self_attn = saved
        d = (ppl_i - ppl_full) / ppl_full * 100
        results.append((i, ppl_i, d))
        print(f"слой {i:2d}: PPL={ppl_i:9.4f}  Δ={d:+8.2f}%")

    print("\nКандидаты на замену (по возрастанию ущерба):")
    for i, p, d in sorted(results, key=lambda r: r[2])[:10]:
        print(f"  слой {i:2d}  Δppl={d:+7.2f}%")


if __name__ == "__main__":
    main()
