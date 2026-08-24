# -*- coding: utf-8 -*-
"""Захват данных для дистилляции: что видит и что выдаёт оригинальный attention.

Для каждого целевого слоя сохраняем на диск тройки:
    h_pre   — вход attention-подслоя (после input_layernorm)
    cos/sin — позиционные кодировки (rope) этого прохода
    target  — выход оригинального attention (то, чему должен научиться GDN)

Потом distill.py учит адаптер: gdn(h_pre) -> target.
Данные пишутся в bf16 на CPU: чанк T=2048 весит ~7 МБ на слой.

Пример:
    python src/capture.py --model Qwen/Qwen2.5-Coder-0.5B-Instruct --layers 6,12,18 --max-chunks 512
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from corpus import iter_token_chunks          # noqa: E402
import surgery                                 # noqa: E402


def parse_layers(s):
    return sorted(int(x) for x in s.split(",") if x.strip())


def short_name(model_id):
    return model_id.rstrip("/").split("/")[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--layers", default="8,16", help="запятая-разделённые индексы слоёв")
    ap.add_argument("--chunk-len", type=int, default=2048)
    ap.add_argument("--max-chunks", type=int, default=512)
    ap.add_argument("--out", default="captures",
                    help="каталог для шардов (относительный — от корня проекта)")
    ap.add_argument("--txt", nargs="*", default=[], help="доп. текстовые файлы/glob")
    ap.add_argument("--hf-dataset", default=None)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    layers = parse_layers(args.layers)
    out_dir = args.out if os.path.isabs(args.out) else os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), args.out)
    print(f"Модель: {args.model}")
    print(f"Слои: {layers}, чанков: {args.max_chunks}, длина чанка: {args.chunk_len}")

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()

    for idx in layers:
        if idx < 0 or idx >= len(model.model.layers):
            raise SystemExit(f"Слой {idx} вне диапазона 0..{len(model.model.layers)-1}")

    # регистраторы на выбранные слои
    records = {i: [] for i in layers}
    originals = {}

    def make_recorder(idx, orig_fwd):
        def rec(*f_args, **f_kwargs):
            out = orig_fwd(*f_args, **f_kwargs)
            h = f_kwargs.get("hidden_states", f_args[0] if f_args else None)
            pe = f_kwargs.get("position_embeddings")
            if h is not None and pe is not None:
                cos, sin = pe
                records[idx].append((
                    h.detach().to("cpu"),
                    cos.detach().to("cpu"), sin.detach().to("cpu"),
                    out[0].detach().to("cpu"),
                ))
            return out
        return rec

    for i in layers:
        attn = model.model.layers[i].self_attn
        originals[i] = attn.forward
        attn.forward = make_recorder(i, attn.forward)

    out_root = os.path.join(out_dir, short_name(args.model))
    counters = {i: 0 for i in layers}
    os.makedirs(out_root, exist_ok=True)

    n_done = 0
    for chunk in iter_token_chunks(tok, args.chunk_len, extra_txt=args.txt,
                                   hf_dataset=args.hf_dataset,
                                   max_chunks=args.max_chunks):
        ids = chunk.unsqueeze(0).cuda()
        with torch.no_grad():
            model(ids)
        for i in layers:
            d = os.path.join(out_root, f"L{i}")
            os.makedirs(d, exist_ok=True)
            h, cos, sin, tgt = records[i][-1]
            torch.save({"h": h, "cos": cos, "sin": sin, "target": tgt},
                       os.path.join(d, f"{counters[i]:05d}.pt"))
            counters[i] += 1
        n_done += 1
        if n_done % 32 == 0:
            print(f"[capture] {n_done}/{args.max_chunks} чанков")

    # снять регистраторы
    for i in layers:
        model.model.layers[i].self_attn.forward = originals[i]

    print("Готово:")
    for i in layers:
        d = os.path.join(out_root, f"L{i}")
        print(f"  слой {i}: {counters[i]} шард(ов) -> {d}")


if __name__ == "__main__":
    main()
