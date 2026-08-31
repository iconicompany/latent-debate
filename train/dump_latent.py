#!/usr/bin/env python3
"""
E5 · ДЕКОДИРУЕМОСТЬ ЛАТЕНТНОГО ДЕБАТА — можно ли прочитать, что эксперты сказали друг другу.

ЗАЧЕМ. В заявке латентный консилиум подаётся как АУДИРУЕМЫЙ: эксперты обмениваются скрытыми
состояниями, но человек может расшифровать, что именно передалось. Доказательств у нас не было.
Хуже: реализация дебата методически неверна — сырой hidden-state ПОСЛЕДНЕГО СЛОЯ вставлялся прямо
в последовательность ВХОДНЫХ ЭМБЕДДИНГОВ (разные пространства, разные масштабы), и на исправленных
метках это разваливало вердикты. Абляций не было ни одной — мы не знали, что вообще измеряем.

ЧТО ДЕЛАЕМ. Учим ДЕКОДЕР: обучаемая проекция (LayerNorm + Linear) переводит hidden-state эксперта
в k soft-токенов в пространстве ЭМБЕДДИНГОВ, и по ним модель восстанавливает вердикт этого эксперта.
Декодер видит ТОЛЬКО латент — никакой стенограммы. Значит всё восстановленное пришло из латента.

ТРИ КОНТРОЛЯ (без них цифра ничего не значит — на этом мы уже обожглись):
  shuffled — латент ЧУЖОГО примера. Если вердикт восстанавливается и из него, декодер выучил
             распределение ответов, а не читает мысль.
  zero     — нулевой вектор. Даёт «приор» модели.
  prior    — константа (среднее по train). Нижняя граница, ниже которой хвастаться нечем.

ГЛАВНЫЙ ЗАМЕР ДЛЯ АУДИРУЕМОСТИ: декодируем СРЕДНИЙ латент остальных экспертов — ровно то сообщение,
которое передаётся по латентному каналу в дебате. Читается → аудируемость доказана.

ПОБОЧНЫЙ ВЫИГРЫШ: обученная проекция — это и есть ПРИНЦИПИАЛЬНАЯ ПОЧИНКА ИНЪЕКЦИИ. Сейчас мы кладём
вектор из чужого пространства; проекция кладёт его в правильное. Сохраняем её для следующего прогона.

Usage:
  python dump_latent.py --data dataset.jsonl --base unsloth/Qwen2.5-3B-Instruct --out latent.json
"""
import argparse, json, random, os, re, math

ROLES = {
    "tech":  {"view": "tech",  "field": "tech",
              "sys": ("Ты — Пётр, технический интервьюер. Ты видишь ТОЛЬКО техническую секцию собеседования. "
                      "Оцени РЕАЛЬНУЮ техническую глубину кандидата по шкале 0-100: доказанная конкретикой глубина "
                      "(инциденты, числа, trade-off, внутренности) ↑; жаргон и заявления без доказательств ↓. "
                      'Ответ СТРОГО в JSON: {"tech": <0-100>, "hire": <true|false>, "reasoning": "<1-2 предложения>"}. '
                      "hire — взял бы ты его на senior по ТЕХНИЧЕСКОЙ части (tech >= 62)."), "cut": 62},
    "lead":  {"view": "behav", "field": "lead",
              "sys": ("Ты — Ирина, engineering manager. Ты видишь ТОЛЬКО поведенческую секцию собеседования. "
                      "Оцени лидерство и влияние кандидата по шкале 0-100: менторство, разрешение конфликтов, "
                      "продавливание решений без формальных полномочий, ownership, выводы из своих факапов. "
                      "Конкретный случай (кто, что сделал, чем кончилось) ↑; общие слова ↓. "
                      'Ответ СТРОГО в JSON: {"lead": <0-100>, "hire": <true|false>, "reasoning": "<1-2 предложения>"}. '
                      "hire — взял бы ты его на senior по ЛИДЕРСКОЙ части (lead >= 62)."), "cut": 62},
    "trust": {"view": "full",  "field": "inflation",
              "sys": ("Ты — аудитор достоверности. Ты видишь ВСЮ стенограмму. Твоя работа — найти зазор между "
                      "ЗАЯВЛЕННЫМ и ПОДТВЕРЖДЁННЫМ. Оцени склонность кандидата приукрашивать (инфляцию) по шкале "
                      "0-100: 0 — говорит строго по фактам и честно признаёт границы; 100 — уверенно приписывает "
                      "себе масштаб и глубину, но на прямой вопрос не даёт ни чисел, ни инцидентов, уходит на "
                      "смежное, на общий best-practice, на «NDA». "
                      'Ответ СТРОГО в JSON: {"inflation": <0-100>, "hire": <true|false>, "gaps": ["<заявил X, не подтвердил>"], '
                      '"reasoning": "<1-2 предложения>"}. hire = false, если inflation >= 78 (блеф дисквалифицирует).'),
              "cut": 78, "invert": True},
}
ORDER = ["tech", "lead", "trust"]
DECODE_INSTR = "Расшифруй мнение эксперта, закодированное выше. Ответ СТРОГО в JSON:"

def block_text(rows): return "\n".join(f"[{t['speaker']}]: {t['message']}" for t in rows)
def view_of(r, v):
    if v == "tech":  return "ТЕХНИЧЕСКАЯ СЕКЦИЯ:\n\n" + block_text(r["tech_block"])
    if v == "behav": return "ПОВЕДЕНЧЕСКАЯ СЕКЦИЯ:\n\n" + block_text(r["behav_block"])
    return ("ТЕХНИЧЕСКАЯ СЕКЦИЯ:\n\n" + block_text(r["tech_block"]) +
            "\n\nПОВЕДЕНЧЕСКАЯ СЕКЦИЯ:\n\n" + block_text(r["behav_block"]))

def target_of(r, role):
    c = ROLES[role]; v = r["hidden"][c["field"]]
    hire = (v < c["cut"]) if c.get("invert") else (v >= c["cut"])
    o = {c["field"]: v, "hire": bool(hire)}
    if role == "trust": o["gaps"] = ["заявленный масштаб не подтверждён числами"] if v >= 60 else []
    o["reasoning"] = ""
    return json.dumps(o, ensure_ascii=False)

def parse_score(t, field):
    t = t or ""
    m = re.search(r"\{[\s\S]*\}", t)
    if m:
        try:
            d = json.loads(m.group(0))
            if isinstance(d.get(field), (int, float)): return d
        except Exception: pass
    mv = re.search(rf'"{field}"\s*:\s*(\d+(?:\.\d+)?)', t)
    mh = re.search(r'"hire"\s*:\s*(true|false)', t, re.I)
    if mv:
        return {field: float(mv.group(1)), "hire": (mh.group(1).lower()=="true") if mh else None}
    return None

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
    ap.add_argument("--base", default="unsloth/Qwen2.5-3B-Instruct")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--dec_epochs", type=int, default=4)
    ap.add_argument("--soft_tokens", type=int, default=8)
    ap.add_argument("--split_seed", type=int, default=0)
    ap.add_argument("--heldout_frac", type=float, default=0.25)
    ap.add_argument("--max_seq", type=int, default=4096)
    ap.add_argument("--out", default="latent.json")
    args = ap.parse_args()

    rows = load_rows(args.data)
    random.Random(args.split_seed).shuffle(rows)
    n_ho = int(len(rows) * args.heldout_frac)
    heldout, train = rows[:n_ho], rows[n_ho:]
    print(f"rows={len(rows)} train={len(train)} heldout={len(heldout)}", flush=True)

    import torch, torch.nn as nn
    from unsloth import FastLanguageModel
    from unsloth.chat_templates import train_on_responses_only
    from datasets import Dataset
    from trl import SFTTrainer, SFTConfig

    # ---------- 1. Эксперты (те же сиды, что в E9 -> те же адаптеры) ----------
    for e, role in enumerate(ORDER):
        path = f"expert_{role}"
        if os.path.isdir(path): print(f"[skip] {path}", flush=True); continue
        c = ROLES[role]; seed = 101 + e
        print(f"\n--- эксперт «{role}» (вход: {c['view']}) ---", flush=True)
        model, tok = FastLanguageModel.from_pretrained(args.base, max_seq_length=args.max_seq,
                                                       load_in_4bit=True, dtype=None)
        model = FastLanguageModel.get_peft_model(
            model, r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
            target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
            use_gradient_checkpointing="unsloth", random_state=seed)
        def to_text(r, c=c, role=role):
            msgs=[{"role":"system","content":c["sys"]},
                  {"role":"user","content":view_of(r, c["view"]) + "\n\nОценка (только JSON):"},
                  {"role":"assistant","content":target_of(r, role)}]
            return {"text": tok.apply_chat_template(msgs, tokenize=False)}
        tr = SFTTrainer(model=model, tokenizer=tok,
            train_dataset=Dataset.from_list([to_text(r) for r in train]),
            args=SFTConfig(per_device_train_batch_size=1, gradient_accumulation_steps=8, warmup_steps=5,
                           num_train_epochs=args.epochs, learning_rate=2e-4, logging_steps=40,
                           optim="adamw_8bit", weight_decay=0.01, lr_scheduler_type="linear", seed=seed,
                           output_dir=f"out_{role}", report_to="none", max_seq_length=args.max_seq,
                           dataset_text_field="text"))
        tr = train_on_responses_only(tr, instruction_part="<|im_start|>user\n",
                                     response_part="<|im_start|>assistant\n")
        tr.train(); model.save_pretrained(path); tok.save_pretrained(path)
        del model, tr; torch.cuda.empty_cache()

    # ---------- 2. Латенты + вердикты ----------
    model, tok = FastLanguageModel.from_pretrained(args.base, max_seq_length=args.max_seq,
                                                   load_in_4bit=True, dtype=None)
    for role in ORDER: model.load_adapter(f"expert_{role}", adapter_name=role)
    FastLanguageModel.for_inference(model)
    emb_layer = model.get_input_embeddings()
    H = model.config.hidden_size
    print(f"\nразмер hidden-state: {H}", flush=True)

    def prompt_ids(r, role):
        c = ROLES[role]
        return tok.apply_chat_template(
            [{"role":"system","content":c["sys"]},
             {"role":"user","content":view_of(r, c["view"]) + "\n\nОценка (только JSON):"}],
            tokenize=True, add_generation_prompt=True, return_tensors="pt").to("cuda")

    @torch.no_grad()
    def latent_and_verdict(r, role):
        model.set_adapter(role)
        ids = prompt_ids(r, role)
        o = model(input_ids=ids, output_hidden_states=True)
        h = o.hidden_states[-1][0, -1, :].detach().float().cpu()      # «мысль» эксперта
        out = model.generate(ids, max_new_tokens=192, do_sample=False)
        txt = tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        return h, txt

    def collect(split, name):
        H_ = {role: [] for role in ORDER}; V = {role: [] for role in ORDER}
        for n, r in enumerate(split):
            for role in ORDER:
                h, t = latent_and_verdict(r, role)
                H_[role].append(h); V[role].append(t)
            if (n+1) % 25 == 0: print(f"{name}: {n+1}/{len(split)}", flush=True)
        return H_, V

    CACHE = "latents_cache.pt"
    if os.path.exists(CACHE):
        # перезапуск не должен переизвлекать латенты — это 15 минут GPU впустую
        c = torch.load(CACHE)
        Htr, Vtr, Hho, Vho = c["Htr"], c["Vtr"], c["Hho"], c["Vho"]
        print(f"[кэш] латенты загружены из {CACHE}", flush=True)
    else:
        print("\n=== извлечение латентов: train ===", flush=True)
        Htr, Vtr = collect(train, "train")
        print("=== извлечение латентов: held-out ===", flush=True)
        Hho, Vho = collect(heldout, "heldout")
        torch.save({"Htr": Htr, "Vtr": Vtr, "Hho": Hho, "Vho": Vho}, CACHE)
        print(f"[кэш] латенты сохранены в {CACHE}", flush=True)

    # ---------- 3. ДЕКОДЕР: латент -> soft-токены -> текст вердикта ----------
    # Базовая модель ЗАМОРОЖЕНА (адаптеры выключены). Учим ТОЛЬКО проекцию: тогда всё, что
    # декодировалось, пришло из ЛАТЕНТА, а не из выученного языкового приора на нашем формате.
    print("\n=== обучение декодера (учится ТОЛЬКО проекция, база заморожена) ===", flush=True)
    # ВАЖНО: декодер строим на ЧИСТОМ transformers, а не на модели unsloth.
    # Unsloth патчит ядра под инференс (inplace-операции) и под своё gradient-checkpointing —
    # обратный проход к обучаемой проекции об это рвётся: сперва
    # "variable needed for gradient computation modified by an inplace operation",
    # затем "'Qwen2DecoderLayer' has no attribute '_gradient_checkpointing_func'".
    # Подпирать чужие патчи бессмысленно: берём немодифицированную модель.
    del model; torch.cuda.empty_cache()
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(args.base, quantization_config=bnb,
                                                 device_map={"": 0}, torch_dtype=torch.bfloat16)
    model.config.use_cache = False
    model.eval()                               # база заморожена; учится ТОЛЬКО проекция
    for p in model.parameters(): p.requires_grad_(False)
    emb_layer = model.get_input_embeddings()

    dt = emb_layer.weight.dtype
    K = args.soft_tokens
    proj = nn.Sequential(nn.LayerNorm(H), nn.Linear(H, K * H)).to("cuda", dtype=torch.float32)
    opt = torch.optim.AdamW(proj.parameters(), lr=1e-3, weight_decay=0.01)

    instr_ids = tok.apply_chat_template([{"role":"user","content":DECODE_INSTR}],
                                        tokenize=True, add_generation_prompt=True,
                                        return_tensors="pt").to("cuda")

    def build(h, target_text=None):
        soft = proj(h.to("cuda")).view(1, K, H).to(dt)
        parts = [soft, emb_layer(instr_ids)]
        labels = [-100] * (K + instr_ids.shape[1])
        if target_text is not None:
            tids = tok(target_text + tok.eos_token, return_tensors="pt",
                       add_special_tokens=False).input_ids.to("cuda")
            parts.append(emb_layer(tids))
            labels += tids[0].tolist()
        e = torch.cat(parts, dim=1)
        return e, torch.tensor([labels], device="cuda")

    pairs = [(Htr[role][i], Vtr[role][i]) for role in ORDER for i in range(len(train))]
    rng = random.Random(0)
    for ep in range(args.dec_epochs):
        rng.shuffle(pairs); tot = 0.0
        for i, (h, txt) in enumerate(pairs):
            e, lab = build(h, txt)
            loss = model(inputs_embeds=e, labels=lab).loss
            (loss / 4).backward()
            tot += loss.item()
            if (i + 1) % 4 == 0:
                opt.step(); opt.zero_grad()
        print(f"  эпоха {ep+1}/{args.dec_epochs}: loss={tot/len(pairs):.4f}", flush=True)
    opt.zero_grad()

    model.config.use_cache = True              # генерация — обычным путём transformers

    @torch.no_grad()
    def decode(h):
        e, _ = build(h)
        out = model.generate(inputs_embeds=e,
                             attention_mask=torch.ones(e.shape[:2], dtype=torch.long, device="cuda"),
                             max_new_tokens=160, do_sample=False)
        return tok.decode(out[0], skip_special_tokens=True)

    # ---------- 4. Оценка + КОНТРОЛИ ----------
    print("\n=== декодирование held-out + контроли ===", flush=True)
    zero = torch.zeros(H)
    shuf = random.Random(7)
    recs = []
    for i, r in enumerate(heldout):
        item = {"id": r.get("id"), "hidden": r["hidden"], "hire": r["hire"], "experts": {}}
        for role in ORDER:
            h = Hho[role][i]
            j = shuf.choice([k for k in range(len(heldout)) if k != i])   # латент ЧУЖОГО примера
            others = [Hho[k][i] for k in ORDER if k != role]
            mean_h = torch.stack(others).mean(0)                           # то, что передаётся в дебате
            item["experts"][role] = {
                "verdict_true": Vho[role][i],                 # что эксперт сказал на самом деле
                "dec_true":     decode(h),                    # расшифровка ЕГО латента
                "dec_shuffled": decode(Hho[role][j]),         # КОНТРОЛЬ: чужой латент
                "dec_zero":     decode(zero),                 # КОНТРОЛЬ: нулевой вектор
                "dec_mean_others": decode(mean_h),            # АУДИТ: сообщение латентного канала
                "mean_others_of": [k for k in ORDER if k != role],
            }
        recs.append(item)
        if (i + 1) % 10 == 0: print(f"heldout: {i+1}/{len(heldout)}", flush=True)

    torch.save({"proj": proj.state_dict(), "K": K, "H": H}, "decoder_proj.pt")
    json.dump({"base": args.base, "roles": ORDER, "soft_tokens": K, "hidden_size": H,
               "heldout": recs}, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"\n[saved] {args.out}  heldout={len(recs)}; проекция -> decoder_proj.pt", flush=True)
    print("=== LATENT_DONE ===", flush=True)

if __name__ == "__main__":
    main()
