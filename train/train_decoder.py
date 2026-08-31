#!/usr/bin/env python3
"""
E5, фаза 2 · ДЕКОДЕР латента. ОТДЕЛЬНЫЙ ПРОЦЕСС — unsloth здесь НЕ импортируется.

ПОЧЕМУ ОТДЕЛЬНЫЙ ПРОЦЕСС. Unsloth при импорте ГЛОБАЛЬНО патчит классы transformers (Qwen2Attention,
Qwen2DecoderLayer). Поэтому в одном процессе с ним:
  - обратный проход к обучаемой проекции рвётся об inplace-ядра инференса;
  - `for_training` требует его же gradient-checkpointing, которого на слоях нет;
  - и даже «чистая» AutoModelForCausalLM получает его forward и падает на `apply_qkv`.
Подпирать чужие патчи бессмысленно. Латенты извлекает dump_latent.py (там unsloth нужен —
он держит LoRA-экспертов), а декодер учится ЗДЕСЬ, на немодифицированном transformers.

ЧТО ДЕЛАЕТ. Обучаемая проекция (LayerNorm + Linear) переводит hidden-state эксперта в K soft-токенов
в пространстве ЭМБЕДДИНГОВ; по ним замороженная база восстанавливает вердикт этого эксперта.
Декодер видит ТОЛЬКО латент — ни стенограммы, ни вопроса. Значит всё восстановленное пришло из вектора.

ТРИ КОНТРОЛЯ (без них цифра ничего не значит):
  shuffled — латент ЧУЖОГО примера. Восстанавливается так же хорошо -> декодер выучил РАСПРЕДЕЛЕНИЕ
             ответов, а не читает мысль, и вся «аудируемость» — самообман.
  zero     — нулевой вектор: чистый приор модели.
  (константа-приор считается в analyze_latent.py)

АУДИТ КАНАЛА: декодируем СРЕДНИЙ латент остальных экспертов — ровно то сообщение, которое
передаётся по латентному каналу в дебате.

Вход: latents_cache.pt (от dump_latent.py) + dataset.jsonl
Выход: latent.json (расшифровки) + decoder_proj.pt (проекция = принципиальная починка инъекции)

Usage: python train_decoder.py --data dataset.jsonl --cache latents_cache.pt --out latent.json
"""
import argparse, json, random, os

ORDER = ["tech", "lead", "trust"]
DECODE_INSTR = "Расшифруй мнение эксперта, закодированное выше. Ответ СТРОГО в JSON:"

def load_rows(p):
    out = []
    for line in open(p, encoding="utf-8"):
        line = line.strip()
        if line:
            r = json.loads(line)
            if r.get("tech_block") and r.get("behav_block"): out.append(r)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--cache", default="latents_cache.pt")
    ap.add_argument("--base", default="unsloth/Qwen2.5-3B-Instruct")
    ap.add_argument("--dec_epochs", type=int, default=4)
    ap.add_argument("--soft_tokens", type=int, default=8)
    ap.add_argument("--split_seed", type=int, default=0)
    ap.add_argument("--heldout_frac", type=float, default=0.25)
    ap.add_argument("--out", default="latent.json")
    args = ap.parse_args()

    import torch, torch.nn as nn
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    rows = load_rows(args.data)
    random.Random(args.split_seed).shuffle(rows)
    n_ho = int(len(rows) * args.heldout_frac)
    heldout, train = rows[:n_ho], rows[n_ho:]

    c = torch.load(args.cache, weights_only=True)   # в кэше только тензоры и строки
    Htr, Vtr, Hho, Vho = c["Htr"], c["Vtr"], c["Hho"], c["Vho"]
    assert len(Htr["tech"]) == len(train) and len(Hho["tech"]) == len(heldout), \
        "кэш латентов не соответствует split — пересчитать"
    print(f"train={len(train)} heldout={len(heldout)}; латенты из кэша", flush=True)

    tok = AutoTokenizer.from_pretrained(args.base)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(args.base, quantization_config=bnb,
                                                 device_map={"": 0}, torch_dtype=torch.bfloat16)
    model.eval()
    for p in model.parameters(): p.requires_grad_(False)   # база ЗАМОРОЖЕНА: учится только проекция
    emb = model.get_input_embeddings()
    H = model.config.hidden_size
    K = args.soft_tokens
    dt = emb.weight.dtype
    print(f"размер латента={H}, soft-токенов={K}", flush=True)

    proj = nn.Sequential(nn.LayerNorm(H), nn.Linear(H, K * H)).to("cuda", dtype=torch.float32)
    opt = torch.optim.AdamW(proj.parameters(), lr=1e-3, weight_decay=0.01)

    instr = tok.apply_chat_template([{"role": "user", "content": DECODE_INSTR}],
                                    tokenize=True, add_generation_prompt=True,
                                    return_tensors="pt").to("cuda")

    def build(h, target=None):
        soft = proj(h.to("cuda").float()).view(1, K, H).to(dt)
        parts = [soft, emb(instr)]
        labels = [-100] * (K + instr.shape[1])
        if target is not None:
            t = tok(target + tok.eos_token, return_tensors="pt",
                    add_special_tokens=False).input_ids.to("cuda")
            parts.append(emb(t)); labels += t[0].tolist()
        return torch.cat(parts, dim=1), torch.tensor([labels], device="cuda")

    pairs = [(Htr[r][i], Vtr[r][i]) for r in ORDER for i in range(len(train))]
    rng = random.Random(0)
    model.config.use_cache = False
    for ep in range(args.dec_epochs):
        rng.shuffle(pairs); tot = 0.0
        for i, (h, txt) in enumerate(pairs):
            e, lab = build(h, txt)
            loss = model(inputs_embeds=e, labels=lab).loss
            (loss / 4).backward(); tot += loss.item()
            if (i + 1) % 4 == 0: opt.step(); opt.zero_grad()
        opt.step(); opt.zero_grad()
        print(f"  эпоха {ep+1}/{args.dec_epochs}: loss={tot/len(pairs):.4f}", flush=True)

    model.config.use_cache = True

    @torch.no_grad()
    def decode(h):
        e, _ = build(h)
        out = model.generate(inputs_embeds=e,
                             attention_mask=torch.ones(e.shape[:2], dtype=torch.long, device="cuda"),
                             max_new_tokens=160, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(out[0], skip_special_tokens=True)

    print("\n=== декодирование held-out + КОНТРОЛИ ===", flush=True)
    zero = torch.zeros(H)
    shuf = random.Random(7)
    recs = []
    for i, r in enumerate(heldout):
        item = {"id": r.get("id"), "hidden": r["hidden"], "hire": r["hire"], "experts": {}}
        for role in ORDER:
            j = shuf.choice([k for k in range(len(heldout)) if k != i])   # латент ЧУЖОГО примера
            others = [Hho[k][i] for k in ORDER if k != role]
            mean_h = torch.stack(others).mean(0)                          # то, что летит по каналу
            item["experts"][role] = {
                "verdict_true":    Vho[role][i],
                "dec_true":        decode(Hho[role][i]),
                "dec_shuffled":    decode(Hho[role][j]),
                "dec_zero":        decode(zero),
                "dec_mean_others": decode(mean_h),
                "mean_others_of":  [k for k in ORDER if k != role],
            }
        recs.append(item)
        if (i + 1) % 10 == 0: print(f"heldout: {i+1}/{len(heldout)}", flush=True)

    torch.save({"proj": proj.state_dict(), "K": K, "H": H}, "decoder_proj.pt")
    json.dump({"base": args.base, "roles": ORDER, "soft_tokens": K, "hidden_size": H,
               "heldout": recs}, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"\n[saved] {args.out}; проекция -> decoder_proj.pt", flush=True)
    print("=== E5_DONE ===", flush=True)

if __name__ == "__main__":
    main()
