# -*- coding: utf-8 -*-
"""Дистилляция: учим GDN-адаптер повторять выход оригинального attention.

Пайплайн:
  1) модель загружается, слой заменяется (учитель сохраняется рядом)
  2) обучение ТОЛЬКО адаптера на шардах из capture.py:
       MSE( gdn(h_pre), target ) в fp32
  3) честный замер: PPL до (baseline) / после (гибрид, только что обученный)
  4) сохранение весов адаптера + обновление hybrid_recipe.json

Пример:
    python src/distill.py --model Qwen/Qwen2.5-Coder-0.5B-Instruct --layer 8 \
        --epochs 3 --lr 1e-3 --batch 8
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from corpus import perplexity                 # noqa: E402
import surgery                                 # noqa: E402
from capture import short_name                 # noqa: E402


def load_shards(cap_root, layer):
    d = os.path.join(cap_root, f"L{layer}")
    files = sorted(glob.glob(os.path.join(d, "*.pt")))
    if not files:
        raise SystemExit(f"Нет шардов для слоя {layer} в {d}. Сначала запустите capture.py.")
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--captures", default="captures")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--eval-chunks", type=int, default=12)
    ap.add_argument("--recipe", default="hybrid_recipe.json")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    proj = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cap_root = args.captures if os.path.isabs(args.captures) else os.path.join(proj, args.captures)
    cap_root = os.path.join(cap_root, short_name(args.model))

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Модель: {args.model}, слой: {args.layer}")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda()

    # сначала морозим ВСЁ, потом ставим замену (иначе адаптер тоже заморозится)
    for p in model.parameters():
        p.requires_grad_(False)

    if not args.skip_eval:
        ppl0 = perplexity(model, tok, n_chunks=args.eval_chunks)
        print(f"PPL baseline: {ppl0:.4f}")

    adapter = surgery.replace_attention(model, args.layer)
    model.eval()
    adapter.train()

    shards = load_shards(cap_root, args.layer)
    print(f"Шардов: {len(shards)}")

    opt = torch.optim.AdamW(
        [p for p in adapter.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * (len(shards) // args.batch)))

    n_batches = len(shards) // args.batch
    step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        order = list(range(n_batches * args.batch))
        random.Random(epoch).shuffle(order)
        ep_loss, ep_rel, ep_cos, nb = 0.0, 0.0, 0.0, 0
        for b in range(n_batches):
            batch_files = [shards[i] for i in order[b * args.batch:(b + 1) * args.batch]]
            blob = [torch.load(f, map_location="cpu") for f in batch_files]
            h = torch.cat([x["h"] for x in blob], dim=0).cuda()
            cos = torch.cat([x["cos"] for x in blob], dim=0).cuda()
            sin = torch.cat([x["sin"] for x in blob], dim=0).cuda()
            tgt = torch.cat([x["target"] for x in blob], dim=0).cuda()
            T = h.shape[1]
            mask4d = surgery.build_causal_mask(h.dtype, T, h.device,
                                               sliding_window=getattr(model.config, "sliding_window", None))
            pe = (cos, sin)

            with torch.no_grad():
                target = surgery.teacher_forward(model, args.layer, h, pe, mask4d)

            pred, _ = model.model.layers[args.layer].self_attn(
                hidden_states=h, position_embeddings=pe, attention_mask=None)

            loss = F.mse_loss(pred.float(), target.float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

            with torch.no_grad():
                rel = (pred - target).norm() / (target.norm() + 1e-8)
                cs = F.cosine_similarity(pred.float().flatten(),
                                         target.float().flatten(), dim=0)
            ep_loss += float(loss); ep_rel += float(rel); ep_cos += float(cs); nb += 1
            step += 1
            if step % 20 == 0:
                r = (time.time() - t0) / step
                print(f"[e{epoch+1} s{step}] mse={ep_loss/nb:.6f} rel={ep_rel/nb:.4f} "
                      f"cos={ep_cos/nb:.4f} ({r*1000:.0f} мс/шаг)")
        print(f"[epoch {epoch+1}] mse={ep_loss/max(nb,1):.6f} rel={ep_rel/max(nb,1):.4f} "
              f"cos={ep_cos/max(nb,1):.4f}")

    if not args.skip_eval:
        ppl1 = perplexity(model, tok, n_chunks=args.eval_chunks)
        delta = (ppl1 - ppl0) / ppl0 * 100
        print(f"PPL после замены+дистилляции: {ppl1:.4f} ({delta:+.2f}%)")

        # контроль: та же подмена БЕЗ обучения — сколько даёт сама дистилляция
        surgery.restore_attention(model, args.layer)
        fresh = surgery.replace_attention(model, args.layer)
        fresh.eval()
        with torch.no_grad():
            ppl_x = perplexity(model, tok, n_chunks=args.eval_chunks)
        print(f"PPL замена без обучения (справочно): {ppl_x:.4f}")
        surgery.restore_attention(model, args.layer)
        # вернуть обученный адаптер обратно
        ad = surgery.replace_attention(model, args.layer)
        ad.load_state_dict(adapter.state_dict())

    # --- сохранение (версионированное: старые чекпойнты не перезаписываем) ---
    out_dir = os.path.join(proj, "checkpoints", f"L{args.layer}")
    os.makedirs(out_dir, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    state_name = f"L{args.layer}_gdn_{stamp}_cos{ep_cos/max(nb,1):.3f}.pt"
    torch.save(adapter.state_dict(), os.path.join(out_dir, state_name))

    recipe_path = os.path.join(proj, args.recipe)
    recipe = {"model": args.model, "replaced": []}
    if os.path.exists(recipe_path):
        with open(recipe_path, encoding="utf-8") as f:
            recipe = json.load(f)
    recipe["replaced"] = [e for e in recipe.get("replaced", []) if e["idx"] != args.layer]
    recipe["replaced"].append({"idx": args.layer, "gdn": adapter.gdn_cfg,
                               "adapter_state": os.path.join(f"L{args.layer}", state_name)})
    recipe["replaced"].sort(key=lambda e: e["idx"])
    with open(recipe_path, "w", encoding="utf-8") as f:
        json.dump(recipe, f, ensure_ascii=False, indent=2)

    # журнал экспериментов: каждая строка = один прогон дистилляции
    with open(os.path.join(proj, "results", "distill_runs.jsonl"), "a", encoding="utf-8") as f:
        f.write(json.dumps({
            "time": stamp, "model": args.model, "layer": args.layer,
            "epochs": args.epochs, "lr": args.lr,
            "cos": round(ep_cos / max(nb, 1), 4), "rel": round(ep_rel / max(nb, 1), 4),
            "ppl_baseline": locals().get("ppl0"), "ppl_hybrid": locals().get("ppl1"),
            "checkpoint": os.path.join(f"L{args.layer}", state_name),
        }, ensure_ascii=False) + "\n")

    print(f"Сохранено: {os.path.join(out_dir, state_name)}")
    print(f"Рецепт:    {recipe_path}")


if __name__ == "__main__":
    main()
