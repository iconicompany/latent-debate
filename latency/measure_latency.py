#!/usr/bin/env python3
"""
Честный замер: во сколько раз ЛАТЕНТНАЯ реплика дешевле ТЕКСТОВОЙ.

ЗАЧЕМ ЭТОТ ФАЙЛ ВООБЩЕ СУЩЕСТВУЕТ. Цифра «×67 (122 мс против 8135 мс)» стоит заголовком на слайде
новизны. Замер был сделан в более ранней сессии, но остался в переписке и НЕ ПОПАЛ В РЕПОЗИТОРИЙ:
ни кода, ни лога, ни файла результатов. На защите «мы это мерили» без артефакта — то же самое, что
не мерили. Урок: число, названное в чате и не сохранённое в файл, НЕ СУЩЕСТВУЕТ.

ЧТО ИМЕННО МЕРИМ (и почему сравнение честное).
Один раунд обмена мнениями между двумя экспертами:

  ТЕКСТОВАЯ реплика  = эксперт ДОЛЖЕН СГЕНЕРИРОВАТЬ своё мнение словами (~250 токенов),
                       чтобы коллега смог его прочитать.  -> model.generate(...)
  ЛАТЕНТНАЯ реплика  = мнение передаётся скрытым состоянием: нужен ОДИН forward-проход,
                       генерации нет вовсе.                -> model(..., output_hidden_states=True)

Обе стороны меряются на ОДНОМ И ТОМ ЖЕ промпте и на одном железе. Это и есть та экономия, ради
которой латентный обмен нужен: он снимает генерацию из цикла обмена.

ЧЕСТНАЯ ОГОВОРКА, которую надо произносить вслух: латентный обмен НЕ отменяет генерацию итогового
вердикта — он убирает генерацию из ПЕРЕДАЧИ МНЕНИЯ. Экономия тем больше, чем больше раундов спора.

Usage (на инстансе с 3090):
  python measure_latency.py --data dataset.jsonl --base unsloth/Qwen2.5-3B-Instruct --repeats 20
"""
import argparse, json, time, statistics, random

SYS = ("Ты — Пётр, senior-интервьюер. Прочитай стенограмму интервью и вынеси вердикт СТРОГО в JSON: "
       '{"index": <0-100>, "pass": <true|false>, "red_flags": [..], "reasoning": ".."}.')

def transcript(r):
    if r.get("dialog"):
        return "\n".join(f"[{t['speaker']}]: {t['message']}" for t in r["dialog"])
    parts = []
    for k in ("tech_block", "behav_block"):
        if r.get(k):
            parts.append("\n".join(f"[{t['speaker']}]: {t['message']}" for t in r[k]))
    return "\n\n".join(parts)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", default="unsloth/Qwen2.5-3B-Instruct")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--max_new_tokens", type=int, default=250)   # длина текстовой реплики
    ap.add_argument("--out", default="latency.json")
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    rows = [json.loads(l) for l in open(args.data, encoding="utf-8") if l.strip()]
    random.Random(0).shuffle(rows)
    rows = rows[:args.repeats]

    tok = AutoTokenizer.from_pretrained(args.base)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(args.base, quantization_config=bnb,
                                                 device_map={"": 0}, torch_dtype=torch.bfloat16)
    model.eval()

    def ids_of(r):
        msgs = [{"role": "system", "content": SYS},
                {"role": "user", "content": "Стенограмма интервью:\n\n" + transcript(r) + "\n\nВердикт (только JSON):"}]
        return tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True,
                                       return_tensors="pt").to("cuda")

    # прогрев: первый вызов на CUDA всегда медленнее (компиляция ядер, аллокации)
    with torch.no_grad():
        w = ids_of(rows[0])
        model(input_ids=w)
        model.generate(w, max_new_tokens=8, do_sample=False, pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()

    text_ms, lat_ms, prompt_len, gen_len = [], [], [], []
    with torch.no_grad():
        for r in rows:
            ids = ids_of(r)
            prompt_len.append(ids.shape[1])

            # --- ТЕКСТОВАЯ реплика: эксперт генерирует мнение словами ---
            torch.cuda.synchronize(); t0 = time.perf_counter()
            out = model.generate(ids, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
            torch.cuda.synchronize(); t1 = time.perf_counter()
            text_ms.append((t1 - t0) * 1000)
            gen_len.append(out.shape[1] - ids.shape[1])

            # --- ЛАТЕНТНАЯ реплика: один forward, генерации нет ---
            torch.cuda.synchronize(); t0 = time.perf_counter()
            o = model(input_ids=ids, output_hidden_states=True)
            h = o.hidden_states[-1][0, -1, :]          # «мысль», которая и передаётся коллеге
            torch.cuda.synchronize(); t1 = time.perf_counter()
            lat_ms.append((t1 - t0) * 1000)

    med_t, med_l = statistics.median(text_ms), statistics.median(lat_ms)
    res = {
        "base": args.base, "repeats": len(rows),
        "prompt_tokens_median": int(statistics.median(prompt_len)),
        "generated_tokens_median": int(statistics.median(gen_len)),
        "text_reply_ms": {"median": round(med_t, 1), "min": round(min(text_ms), 1), "max": round(max(text_ms), 1)},
        "latent_reply_ms": {"median": round(med_l, 1), "min": round(min(lat_ms), 1), "max": round(max(lat_ms), 1)},
        "speedup": round(med_t / med_l, 1),
    }
    print(f"промпт: {res['prompt_tokens_median']} токенов, текстовая реплика: "
          f"{res['generated_tokens_median']} сгенерированных токенов, повторов: {len(rows)}")
    print(f"  ТЕКСТОВАЯ реплика (генерация): медиана {med_t:8.1f} мс  [{min(text_ms):.0f}–{max(text_ms):.0f}]")
    print(f"  ЛАТЕНТНАЯ реплика (1 forward): медиана {med_l:8.1f} мс  [{min(lat_ms):.0f}–{max(lat_ms):.0f}]")
    print(f"  ВЫИГРЫШ: ×{res['speedup']}")
    json.dump(res, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n[saved] {args.out}")
    print("=== LATENCY_DONE ===")

if __name__ == "__main__":
    main()
