# -*- coding: utf-8 -*-
"""Экзамен py-coder для baseline и гибрида в одинаковых условиях.

Реuses протокол E:\LLM\py-nano-coder\src\eval_model.py:
  - те же задачи (data/eval.jsonl), chat-шаблон, greedy, repetition_penalty=1.05
  - та же песочница (sandbox.extract_python_block / run_solution)

Отличия: модель грузится чистым transformers; если передан --recipe,
применяется гибридизация по рецепту. Гибрид всегда генерирует с
use_cache=False (MVP-режим корректности).

Метрики: PASS@1, время генерации, токены/с, пиковая VRAM.

Запуск:
    python src/exam.py                                   # baseline
    python src/exam.py --recipe hybrid_recipe.json       # гибрид
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.dirname(HERE)
NANO_SRC = os.path.join(os.path.dirname(PROJ), "py-nano-coder", "src")
sys.path.insert(0, HERE)
sys.path.insert(0, NANO_SRC)

import surgery                                    # noqa: E402
from sandbox import extract_python_block, run_solution  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="unsloth/Qwen2.5-Coder-0.5B-Instruct")
    ap.add_argument("--recipe", default=None)
    ap.add_argument("--max-new", type=int, default=700)
    ap.add_argument("--retries", type=int, default=0)
    ap.add_argument("--samples", type=int, default=1,
                    help="k сэмплов на задачу (T>0): оценка pass@1 со статистикой")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--tag", default=None, help="метка для файла результата")
    args = ap.parse_args()

    root_nano = os.path.dirname(NANO_SRC)
    data_path = os.path.join(root_nano, "data", "eval.jsonl")
    with open(data_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    print(f"Задач: {len(rows)} | модель: {args.model} | рецепт: {args.recipe or '-'}")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()

    hybrid = False
    if args.recipe:
        rp = args.recipe if os.path.isabs(args.recipe) else os.path.join(PROJ, args.recipe)
        surgery.apply_recipe(model, surgery.load_recipe(rp),
                             adapter_state_dir=os.path.join(PROJ, "checkpoints"))
        model.eval()
        hybrid = True
        print(surgery.hybrid_summary(model))

    torch.cuda.reset_peak_memory_stats()
    total_ok, results = 0, []
    gen_time_total, gen_tokens_total = 0.0, 0

    gen_kwargs = dict(max_new_tokens=args.max_new, do_sample=False,
                      temperature=None, top_p=None, top_k=None,
                      repetition_penalty=1.05,
                      use_cache=not hybrid,     # гибрид: полный пересчёт, но верно
                      pad_token_id=tok.pad_token_id or tok.eos_token_id)
    if args.samples > 1:
        gen_kwargs.update(do_sample=True, temperature=args.temperature,
                          top_p=0.95)

    task_scores = []
    for row in rows:
        meta = row["meta"]

        if args.samples > 1:
            # сэмплированный режим: k независимых попыток, score = доля успехов
            oks = []
            for s in range(args.samples):
                torch.manual_seed(1234 + s)
                prompt = tok.apply_chat_template(list(row["messages"][:1]),
                                                 tokenize=False,
                                                 add_generation_prompt=True)
                inputs = tok([prompt], return_tensors="pt").to("cuda")
                try:
                    t0 = time.perf_counter()
                    out_ids = model.generate(**inputs, **gen_kwargs)
                    dt = time.perf_counter() - t0
                    gen_time_total += dt
                    n_new = out_ids.shape[1] - inputs.input_ids.shape[1]
                    gen_tokens_total += n_new
                    answer = tok.decode(out_ids[0][inputs.input_ids.shape[1]:],
                                        skip_special_tokens=True)
                except Exception as e:
                    answer = f"# generation error: {e}"
                res = run_solution(extract_python_block(answer), meta["tests"])
                oks.append(bool(res.ok))
            score = sum(oks) / len(oks)
            total_ok += score
            task_scores.append(score)
            results.append({"id": meta["id"], "domain": meta["domain"],
                            "score": round(score, 3)})
            print(f"[{int(score * 100):3d}%] {meta['id']:24s}", flush=True)
            continue

        # одиночный greedy-режим (с рефлексией при --retries>0)
        dialog = list(row["messages"][:1])
        ok = False
        res = None
        history = []
        for attempt in range(1 + args.retries):
            prompt = tok.apply_chat_template(dialog, tokenize=False,
                                             add_generation_prompt=True)
            inputs = tok([prompt], return_tensors="pt").to("cuda")
            try:
                t0 = time.perf_counter()
                out_ids = model.generate(**inputs, **gen_kwargs)
                dt = time.perf_counter() - t0
                n_new = out_ids.shape[1] - inputs.input_ids.shape[1]
                gen_time_total += dt
                gen_tokens_total += n_new
                answer = tok.decode(out_ids[0][inputs.input_ids.shape[1]:],
                                    skip_special_tokens=True)
            except Exception as e:
                answer = f"# generation error: {e}"

            code = extract_python_block(answer)
            res = run_solution(code, meta["tests"])
            ok = res.ok
            if ok:
                break
            feedback = (
                "Твоё решение не прошло тесты.\n"
                f"Ошибка: {res.error}\n\n"
                "Проанализируй причину и дай ИСПРАВЛЕННОЕ полное решение "
                "в python-блоке."
            )
            history.append({"role": "assistant", "content": answer})
            history.append({"role": "user", "content": feedback})
            dialog = list(row["messages"][:1]) + history

        total_ok += ok
        mark = "PASS" if ok else "FAIL"
        detail = "" if ok else f" -> {str(res.error)[:120] if res else 'нет'}"
        print(f"[{mark}] {meta['id']:24s}{detail}", flush=True)
        results.append({"id": meta["id"], "domain": meta["domain"], "ok": ok})

    rate = total_ok / len(rows) * 100
    vram = torch.cuda.max_memory_allocated() / 2**30
    tps = gen_tokens_total / max(gen_time_total, 1e-9)
    tag = args.tag or ("hybrid_L" + "_L".join(
        str(e["idx"]) for e in surgery.replaced_layers(model)) if hybrid else "baseline")

    print(f"\n=== PASS@1: {total_ok:.2f}/{len(rows)} ({rate:.1f}%) | {tag}")
    if task_scores:
        import statistics as st
        sd = st.pstdev(task_scores)
        lo = rate - 1.96 * 100 * (rate / 100 * (1 - rate / 100) / len(rows)) ** 0.5
        hi = rate + 1.96 * 100 * (rate / 100 * (1 - rate / 100) / len(rows)) ** 0.5
        print(f"    95% CI по задачам: [{lo:.1f}%, {hi:.1f}%] (sd score={sd:.2f})")
    print(f"    генерация: {gen_tokens_total} токенов за {gen_time_total:.1f}с "
          f"({tps:.1f} tok/s) | пиковая VRAM: {vram:.2f} ГБ")

    domains = {}
    for r in results:
        v = r.get("score", 1.0 if r.get("ok") else 0.0)
        domains.setdefault(r["domain"], []).append(v)
    print("По доменам:")
    for d, vals in sorted(domains.items()):
        print(f"  {d:12s} {sum(vals):.2f}/{len(vals)}")

    out = {"model": args.model, "recipe": args.recipe, "tag": tag,
           "pass_rate": rate, "ok": total_ok, "n": len(rows),
           "tok_per_s": round(tps, 2), "gen_seconds": round(gen_time_total, 1),
           "vram_peak_gb": round(vram, 3), "details": results}
    out_dir = os.path.join(PROJ, "results")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"exam_{tag}.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"Сохранено: results/exam_{tag}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
