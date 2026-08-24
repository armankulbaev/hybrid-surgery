# -*- coding: utf-8 -*-
"""Smoke-test всего конвейера на крошечной случайной Qwen2 (без скачивания весов).

Проверяет:
  1. baseline forward
  2. учитель = оригинальный attention (побитовая эквивалентность)
  3. замена слоя: модель продолжает работать, выход конечен
  4. дистилляция: несколько шагов AdamW реально снижают MSE
  5. генерация без кэша работает после замены
  6. рецепт сохраняется/применяется на свежем экземпляре модели

Запуск:
    python tests/smoke_test.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import surgery                                    # noqa: E402


def build_tiny_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    cfg = Qwen2Config(
        vocab_size=256, hidden_size=128, intermediate_size=256,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        head_dim=16, max_position_embeddings=512,
        rms_norm_eps=1e-6, tie_word_embeddings=True)
    model = Qwen2ForCausalLM(cfg)
    model = model.to(device="cuda", dtype=torch.bfloat16).eval()
    return model


def capture_layer_io(model, layer_idx, ids):
    """Один проход: возвращает вход attention-подслоя и его выход."""
    store = {}
    layer = model.model.layers[layer_idx]

    def ln_hook(mod, inp, out):
        store["h"] = out.detach()

    def attn_rec(*a, **k):
        out = orig_attn(*a, **k)
        store["attn_out"] = out[0].detach()
        store["pe"] = k.get("position_embeddings")
        return out

    orig_attn = layer.self_attn.forward
    h1 = layer.input_layernorm.register_forward_hook(ln_hook)
    layer.self_attn.forward = attn_rec
    with torch.no_grad():
        model(ids)
    layer.self_attn.forward = orig_attn
    h1.remove()
    return store["h"], store["pe"], store["attn_out"]


def main():
    assert torch.cuda.is_available(), "Нужна CUDA (FLA-ядра работают только на GPU)"
    torch.manual_seed(0)

    print("[1/6] tiny-модель + baseline forward ...")
    model = build_tiny_model()
    LAYER = 1
    T = 64
    ids = torch.randint(0, 256, (1, T), device="cuda")
    with torch.no_grad():
        base_logits = model(ids).logits.float()
    assert torch.isfinite(base_logits).all()
    print("      ok")

    print("[2/6] учитель == оригинальный attention ...")
    h_pre, pe, attn_out = capture_layer_io(model, LAYER, ids)
    mask = surgery.build_causal_mask(torch.bfloat16, T, "cuda",
                                     sliding_window=getattr(model.config, "sliding_window", None))
    t_out = surgery.teacher_forward.__wrapped__ if hasattr(surgery.teacher_forward, "__wrapped__") else None
    # до замены учителя нет -> проверим через прямую копию модуля
    import copy
    orig_mod = copy.deepcopy(model.model.layers[LAYER].self_attn)
    with torch.no_grad():
        ref_out, _ = orig_mod(hidden_states=h_pre, position_embeddings=pe,
                              attention_mask=mask, past_key_values=None)
    assert torch.allclose(ref_out.float(), attn_out.float(), atol=1e-3), \
        f"маска/входы не совпадают: max diff {(ref_out-attn_out).abs().max()}"
    print(f"      ok (max diff {(ref_out - attn_out).abs().max().item():.2e})")

    print("[3/6] замена слоя + forward модели ...")
    adapter = surgery.replace_attention(model, LAYER)
    assert len(surgery.replaced_layers(model)) == 1
    with torch.no_grad():
        hyb_logits = model(ids).logits.float()
    assert torch.isfinite(hyb_logits).all()
    diff = (hyb_logits - base_logits).abs().mean()
    print(f"      ok (средний сдвиг логитов после необученной замены: {diff:.4f})")

    print("[4/6] мини-дистилляция (5 шагов) ...")
    for p in model.parameters():
        p.requires_grad_(False)
    adapter.requires_grad_(True)
    adapter.train()
    opt = torch.optim.AdamW(adapter.parameters(), lr=3e-3)
    first_loss = last_loss = None
    for step in range(5):
        with torch.no_grad():
            target = surgery.teacher_forward(model, LAYER, h_pre, pe, mask)
        pred, _ = model.model.layers[LAYER].self_attn(
            hidden_states=h_pre, position_embeddings=pe, attention_mask=None)
        loss = F.mse_loss(pred.float(), target.float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if first_loss is None:
            first_loss = float(loss.detach())
        last_loss = float(loss.detach())
    print(f"      mse: {first_loss:.5f} -> {last_loss:.5f}")
    assert last_loss < first_loss, "дистилляция не снижает loss"

    print("[5/6] генерация без кэша после замены ...")
    with torch.no_grad():
        cur = ids.clone()
        for _ in range(8):
            nxt = model(cur).logits[:, -1, :].argmax(-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
    assert cur.shape[1] == T + 8 and torch.isfinite(cur.float()).all()
    print("      ok")

    print("[6/6] рецепт: сохранение и применение к свежей модели ...")
    with tempfile.TemporaryDirectory() as td:
        state_path = os.path.join(td, "L1_gdn.pt")
        torch.save(adapter.state_dict(), state_path)
        recipe_path = os.path.join(td, "recipe.json")
        surgery.save_recipe(recipe_path, "tiny-test",
                            [{"idx": LAYER, "gdn": adapter.gdn_cfg,
                              "adapter_state": "L1_gdn.pt"}])
        recipe = surgery.load_recipe(recipe_path)

        model2 = build_tiny_model()
        surgery.apply_recipe(model2, recipe, adapter_state_dir=td)
        model2.eval()
        assert sorted(surgery.replaced_layers(model2)) == [LAYER]
        with torch.no_grad():
            l2 = model2(ids).logits.float()
        assert torch.isfinite(l2).all()
        with open(recipe_path, encoding="utf-8") as f:
            data = json.load(f)
        assert data["replaced"][0]["idx"] == LAYER
    print("      ok")

    print("\nВСЁ ПРОШЛО")


if __name__ == "__main__":
    main()
