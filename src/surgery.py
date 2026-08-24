# -*- coding: utf-8 -*-
"""Хирургия модели: подмена attention-слоя Qwen на рекуррентный блок (FLA GatedDeltaNet).

Ключевые решения:
  - Оригинальный attention сохраняется как "учитель" в model._hybrid_teachers,
    чтобы дистилляция могла учить замену повторять его выход.
  - Адаптер имитирует интерфейс Qwen2Attention из transformers 5.x:
    forward(hidden_states, position_embeddings, attention_mask, ...) -> (out, None)
  - MVP-режим корректности: адаптер НЕ пишет ничего в KV-кэш. Поэтому генерация
    возможна только с use_cache=False (полный пересчёт префикса) — зато всегда
    правильно. Экономия VRAM кэша возникает автоматически: слои-заменители
    просто не занимают места в кэше.

Рецепт гибрида хранится в JSON (hybrid_recipe.json): какие слои заменены и
с какой конфигурацией GDN, чтобы модель можно было восстановить после перезапуска.
"""
from __future__ import annotations

import copy
import json
import os

import torch
import torch.nn as nn

from fla.layers import GatedDeltaNet


# ---------------------------------------------------------------------------
# Адаптер: GDN с интерфейсом Qwen2Attention (transformers 5.x)
# ---------------------------------------------------------------------------

class GDNAttentionAdapter(nn.Module):
    """Подменяет self_attn в Qwen2DecoderLayer.

    Принимает те же kwargs, что и Qwen2Attention.forward; rope/позиции игнорирует
    (рекуррентному блоку они не нужны). KV-кэш не трогает вообще.
    """

    def __init__(self, config, layer_idx: int, gdn_kwargs: dict | None = None):
        super().__init__()
        kw = dict(default_gdn_kwargs(config))
        if gdn_kwargs:
            kw.update(gdn_kwargs)
        kw["hidden_size"] = config.hidden_size
        kw["layer_idx"] = layer_idx
        self.gdn = GatedDeltaNet(**kw)
        self.gdn_cfg = {k: v for k, v in kw.items() if k != "layer_idx"}
        self.layer_idx = layer_idx
        self.config = config

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings=None,
        attention_mask=None,
        past_key_values=None,
        use_cache: bool = False,
        **kwargs,
    ):
        # 4D каузальную маску (создаётся на уровне модели) игнорируем:
        # наши последовательности всегда без паддинга, рекуррентный блок каузален по построению.
        am = attention_mask if (attention_mask is not None and attention_mask.dim() == 2) else None
        out, _, _past = self.gdn(
            hidden_states=hidden_states,
            attention_mask=am,
            past_key_values=None,   # MVP: своё состояние между шагами не храним
            use_cache=False,
        )
        return out, None


def default_gdn_kwargs(config):
    """Маппинг конфига Qwen на конфиг GDN."""
    head_dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
    return dict(
        head_dim=head_dim,
        num_heads=max(4, config.num_attention_heads // 2),
        expand_v=2.0,
        use_short_conv=True,
        conv_size=4,
        mode="chunk",
    )


# ---------------------------------------------------------------------------
# Операции над моделью
# ---------------------------------------------------------------------------

def ensure_teacher_store(model):
    if not hasattr(model, "_hybrid_teachers"):
        store = nn.ModuleDict()
        model.add_module("_hybrid_teachers", store)
    return model._hybrid_teachers


def replace_attention(model, layer_idx: int, gdn_kwargs: dict | None = None):
    """Заменяет attention в слое layer_idx. Учитель сохраняется."""
    layer = model.model.layers[layer_idx]
    if isinstance(layer.self_attn, GDNAttentionAdapter):
        raise ValueError(f"Слой {layer_idx} уже заменён")

    teachers = ensure_teacher_store(model)
    orig = copy.deepcopy(layer.self_attn)
    teachers[str(layer_idx)] = orig
    orig.requires_grad_(False)

    adapter = GDNAttentionAdapter(model.config, layer_idx, gdn_kwargs)
    adapter.to(next(model.parameters()).device, dtype=next(model.parameters()).dtype)
    layer.self_attn = adapter
    return adapter


def restore_attention(model, layer_idx: int):
    """Возвращает оригинальный attention на место (если учитель ещё хранится)."""
    teachers = ensure_teacher_store(model)
    key = str(layer_idx)
    if key not in teachers:
        raise KeyError(f"Нет учителя для слоя {layer_idx}")
    model.model.layers[layer_idx].self_attn = teachers[key]
    del teachers[key]


@torch.no_grad()
def teacher_forward(model, layer_idx: int, hidden_states, position_embeddings, attention_mask=None):
    """Выход оригинального attention для входных hidden_states (цель дистилляции)."""
    teachers = ensure_teacher_store(model)
    teacher = teachers[str(layer_idx)]
    out, _w = teacher(
        hidden_states=hidden_states,
        position_embeddings=position_embeddings,
        attention_mask=attention_mask,
        past_key_values=None,
    )
    return out


def replaced_layers(model):
    return sorted(
        int(k) for k in getattr(model, "_hybrid_teachers", {}).keys()
        if isinstance(getattr(model.model.layers[int(k)], "self_attn", None), GDNAttentionAdapter)
    )


# ---------------------------------------------------------------------------
# Каузальная маска для учителя (точная копия той, что создаёт модель при B=1 без паддинга)
# ---------------------------------------------------------------------------

def build_causal_mask(dtype, seq_len, device, sliding_window=None):
    min_val = torch.finfo(dtype).min
    mask = torch.full((seq_len, seq_len), min_val, dtype=dtype, device=device)
    idx = torch.arange(seq_len, device=device)
    allowed = idx[None, :] <= idx[:, None]
    if sliding_window:
        allowed &= idx[None, :] > idx[:, None] - sliding_window
    mask.masked_fill_(allowed, 0.0)
    return mask[None, None]


# ---------------------------------------------------------------------------
# Рецепт гибрида: сохранение/применение
# ---------------------------------------------------------------------------

def save_recipe(path, model_id, entries, extra=None):
    """entries: список dict(idx=int, gdn=dict, adapter_state=path|None)."""
    data = {"model": model_id, "replaced": entries}
    if extra:
        data.update(extra)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_recipe(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def apply_recipe(model, recipe, adapter_state_dir=None):
    """Применяет рецепт к загруженной модели. Возвращает список адаптеров."""
    adapters = []
    for entry in sorted(recipe["replaced"], key=lambda e: e["idx"]):
        ad = replace_attention(model, entry["idx"], entry.get("gdn"))
        state_path = entry.get("adapter_state")
        if state_path:
            if adapter_state_dir and not os.path.isabs(state_path):
                state_path = os.path.join(adapter_state_dir, state_path)
            ad.load_state_dict(torch.load(state_path, map_location="cpu"))
            ad.to(next(model.parameters()).device, dtype=next(model.parameters()).dtype)
        adapters.append(ad)
    return adapters


def hybrid_summary(model, tokenizer=None):
    cfg = model.config
    n_layers = len(model.model.layers)
    repl = replaced_layers(model)
    head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    kv_per_tok_layer = 2 * cfg.num_key_value_heads * head_dim * 2  # bf16, K+V
    attn_layers = n_layers - len(repl)
    lines = [
        f"слоёв всего: {n_layers}, заменено: {len(repl)} {repl}",
        f"KV-кэш: {kv_per_tok_layer * attn_layers / 1024:.1f} КБ/токен "
        f"(baseline: {kv_per_tok_layer * n_layers / 1024:.1f} КБ/токен)",
    ]
    return "\n".join(lines)
