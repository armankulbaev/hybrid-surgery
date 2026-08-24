# -*- coding: utf-8 -*-
"""Общий загрузчик текста для захвата/сканирования/дистилляции.

Источники (складываются):
  - локальные .jsonl из py-nano-coder (поле messages: user+assistant склеиваются)
  - любые .txt файлы / glob-маски
Опционально HF-датасет (--hf-dataset), если есть интернет.

Выдаёт поток чанков фиксированной длины (torch.LongTensor [T]).
"""
from __future__ import annotations

import glob
import io
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NANO_DATA = os.path.join(os.path.dirname(ROOT), "py-nano-coder", "data")


def _iter_jsonl_texts(paths):
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                msgs = row.get("messages")
                if not msgs:
                    continue
                parts = [m.get("content", "") for m in msgs]
                text = "\n".join(t for t in parts if t)
                if len(text) > 50:
                    yield text


def default_local_sources():
    paths = glob.glob(os.path.join(NANO_DATA, "*.jsonl"))
    return sorted(p for p in paths if os.path.basename(p).startswith("train"))


def iter_token_chunks(tokenizer, chunk_len: int, extra_txt=(), hf_dataset=None,
                      max_chunks: int | None = None, seed: int = 0):
    """Yields LongTensor [chunk_len]. Чанки непересекающиеся, порядок перемешан."""
    texts = list(_iter_jsonl_texts(default_local_sources()))
    for pat in extra_txt:
        for p in glob.glob(pat, recursive=True):
            try:
                with io.open(p, encoding="utf-8", errors="ignore") as f:
                    texts.append(f.read())
            except OSError:
                continue
    if hf_dataset:
        from datasets import load_dataset
        name, _, cfgname = hf_dataset.partition("#")
        ds = load_dataset(name, cfgname or None, split="train", streaming=True)
        for row in ds:
            t = row.get("text") or ""
            if len(t) > 200:
                texts.append(t)
            if max_chunks is not None and len(texts) > max_chunks * 20:
                break

    if not texts:
        raise RuntimeError("Не найдено ни одного текста. Передайте --txt или проверьте py-nano-coder/data.")

    g = torch.Generator().manual_seed(seed)
    order = torch.randperm(len(texts), generator=g).tolist()

    buf = []
    n_emitted = 0
    for i in order:
        ids = tokenizer(texts[i], add_special_tokens=False).input_ids
        buf.extend(ids)
        while len(buf) >= chunk_len:
            chunk = torch.tensor(buf[:chunk_len], dtype=torch.long)
            buf = buf[chunk_len:]
            yield chunk
            n_emitted += 1
            if max_chunks is not None and n_emitted >= max_chunks:
                return
    print(f"[corpus] текстов: {len(texts)}, выдано чанков: {n_emitted}", file=sys.stderr)


@torch.no_grad()
def perplexity(model, tokenizer, chunk_len=1024, n_chunks=16, device="cuda", seed=1234):
    """PPL модели на свежих чанках корпуса (детерминированных по seed)."""
    model.eval()
    losses = []
    weights = []
    for chunk in iter_token_chunks(tokenizer, chunk_len + 1, max_chunks=n_chunks, seed=seed):
        ids = chunk.unsqueeze(0).to(device)
        out = model(ids)
        logits = out.logits.float()
        tgt = ids[:, 1:]
        lp = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]), tgt.reshape(-1),
            reduction="none").view(1, -1)
        losses.append(lp.sum())
        weights.append(lp.numel())
    total = torch.stack(losses).sum() / sum(weights)
    return float(total.exp())
