#!/usr/bin/env python3
"""
E5 · Читается ли латентный обмен — анализ на CPU.

ЛОГИКА ПРОВЕРКИ. Декодер видел ТОЛЬКО латент (никакой стенограммы). Значит всё, что он восстановил,
пришло из латента. Но сам по себе этот факт ничего не доказывает: декодер мог выучить РАСПРЕДЕЛЕНИЕ
ответов («ставь ~65 и не ошибёшься») и выдавать правдоподобное независимо от входа. Поэтому меряем
против трёх контролей:

  из НАСТОЯЩЕГО латента  — то, что мы хотим
  из ЧУЖОГО латента      — если восстанавливается так же хорошо, декодер читает не мысль, а приор
  из НУЛЕВОГО вектора    — чистый приор модели
  константа-приор        — нижняя граница (среднее по held-out)

Расшифровка ДОКАЗАНА только если ошибка из настоящего латента ЗАМЕТНО МЕНЬШЕ, чем из чужого.

АУДИТ: отдельно декодируем СРЕДНИЙ латент остальных экспертов — ровно то сообщение, которое
передаётся по латентному каналу в дебате. Сверяем расшифровку со средним их РЕАЛЬНЫХ оценок.

Usage: python analyze_latent.py --preds results/latent.json
"""
import argparse, json, re, statistics, math, random

ORDER = ["tech", "lead", "trust"]
FIELD = {"tech": "tech", "lead": "lead", "trust": "inflation"}
RU = {"tech": "технарь", "lead": "лидер", "trust": "детектор блефа"}

def score_of(t, field):
    t = t or ""
    m = re.search(rf'"{field}"\s*:\s*(\d+(?:\.\d+)?)', t)
    if m: return float(m.group(1))
    m = re.search(r"\{[\s\S]*?\}", t)
    if m:
        try:
            d = json.loads(m.group(0))
            v = d.get(field)
            if isinstance(v, (int, float)): return float(v)
        except Exception: pass
    return None

def hire_of(t):
    m = re.search(r'"hire"\s*:\s*(true|false)', t or "", re.I)
    return (m.group(1).lower() == "true") if m else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--out", default="e5_results.json")
    args = ap.parse_args()
    d = json.load(open(args.preds, encoding="utf-8"))
    R = d["heldout"]; N = len(R)
    print(f"held-out n={N}  soft-токенов={d['soft_tokens']}  размер латента={d['hidden_size']}\n")
    RES = {"n": N, "soft_tokens": d["soft_tokens"]}

    # ---------- 1. Round-trip: латент -> текст -> оценка ----------
    print("=== 1. ROUND-TRIP: восстанавливается ли оценка эксперта из его латента? ===")
    print("     (MAE к тому, что эксперт сказал НА САМОМ ДЕЛЕ; ниже — лучше)\n")
    print(f"  {'роль':16s} {'из ЛАТЕНТА':>12s} {'из ЧУЖОГО':>11s} {'из НУЛЯ':>9s} {'константа':>10s}  вердикт")
    per_role = {}
    for role in ORDER:
        f = FIELD[role]
        truth, dtrue, dshuf, dzero, npars = [], [], [], [], 0
        for r in R:
            e = r["experts"][role]
            v = score_of(e["verdict_true"], f)
            if v is None: continue
            a = score_of(e["dec_true"], f); b = score_of(e["dec_shuffled"], f); c = score_of(e["dec_zero"], f)
            if a is None: npars += 1
            truth.append(v); dtrue.append(a); dshuf.append(b); dzero.append(c)
        mu = statistics.mean(truth)
        def mae(pred):
            pv = [(p if p is not None else mu) for p in pred]
            return statistics.mean(abs(p - t) for p, t in zip(pv, truth))
        m_true, m_shuf, m_zero = mae(dtrue), mae(dshuf), mae(dzero)
        m_const = statistics.mean(abs(mu - t) for t in truth)
        gain = m_shuf - m_true
        ok = gain > 0.05 * m_shuf
        print(f"  {RU[role]:16s} {m_true:12.1f} {m_shuf:11.1f} {m_zero:9.1f} {m_const:10.1f}  "
              f"{'✅ читается' if ok else '❌ НЕ читается'}")
        per_role[role] = {"mae_true": round(m_true,1), "mae_shuffled": round(m_shuf,1),
                          "mae_zero": round(m_zero,1), "mae_const": round(m_const,1),
                          "unparsed": npars, "readable": bool(ok)}
    RES["round_trip"] = per_role

    # значимость: парный бутстрап MAE(чужой) − MAE(настоящий)
    print("\n=== 2. Значимо ли? (парный бутстрап, 5000 итераций) ===")
    for role in ORDER:
        f = FIELD[role]
        pairs = []
        for r in R:
            e = r["experts"][role]
            v = score_of(e["verdict_true"], f)
            a = score_of(e["dec_true"], f); b = score_of(e["dec_shuffled"], f)
            if v is None: continue
            pairs.append((v, a, b))
        mu = statistics.mean(p[0] for p in pairs)
        rnd = random.Random(0); diffs = []
        for _ in range(5000):
            s = [pairs[rnd.randrange(len(pairs))] for _ in pairs]
            ea = statistics.mean(abs((a if a is not None else mu) - v) for v, a, b in s)
            eb = statistics.mean(abs((b if b is not None else mu) - v) for v, a, b in s)
            diffs.append(eb - ea)                       # >0 значит настоящий латент ЛУЧШЕ чужого
        diffs.sort()
        lo, hi = diffs[125], diffs[4874]
        sig = lo > 0
        print(f"  {RU[role]:16s} выигрыш настоящего латента над чужим: {statistics.mean(diffs):+5.1f} балла  "
              f"95% ДИ [{lo:+.1f}, {hi:+.1f}]  -> {'ЗНАЧИМО' if sig else 'НЕ значимо'}")
        per_role[role]["gain_vs_shuffled"] = round(statistics.mean(diffs),1)
        per_role[role]["gain_ci95"] = [round(lo,1), round(hi,1)]
        per_role[role]["significant"] = bool(sig)

    # ---------- 3. Совпадение вердикта hire ----------
    print("\n=== 3. Совпадает ли РЕШЕНИЕ (hire), восстановленное из латента? ===")
    for role in ORDER:
        ok = tot = shuf_ok = 0
        for r in R:
            e = r["experts"][role]
            t = hire_of(e["verdict_true"])
            if t is None: continue
            tot += 1
            if hire_of(e["dec_true"]) == t: ok += 1
            if hire_of(e["dec_shuffled"]) == t: shuf_ok += 1
        if tot:
            print(f"  {RU[role]:16s} из латента {ok}/{tot} ({ok/tot:.0%})   из чужого {shuf_ok}/{tot} ({shuf_ok/tot:.0%})")
            per_role[role]["hire_match"] = round(ok/tot, 3)
            per_role[role]["hire_match_shuffled"] = round(shuf_ok/tot, 3)

    # ---------- 4. АУДИТ ЛАТЕНТНОГО КАНАЛА ----------
    print("\n=== 4. АУДИТ · читается ли СООБЩЕНИЕ, которое летит по латентному каналу? ===")
    print("     (декодируем средний латент ОСТАЛЬНЫХ — ровно то, что инжектится в дебате)\n")
    audit = {}
    for role in ORDER:
        others = [k for k in ORDER if k != role]
        # что реально думали остальные (их собственные оценки), и что «прочиталось» из их среднего латента
        rows = []
        for r in R:
            e = r["experts"][role]
            dec = e["dec_mean_others"]
            # расшифровка среднего латента может прийти в поле любой из ролей — берём первую найденную
            got = None
            for k in others:
                v = score_of(dec, FIELD[k])
                if v is not None: got = (k, v); break
            if got is None: continue
            k, v = got
            real = score_of(r["experts"][k]["verdict_true"], FIELD[k])
            if real is not None: rows.append((k, v, real))
        if not rows:
            print(f"  {RU[role]:16s} расшифровка среднего латента не распарсилась"); continue
        mae = statistics.mean(abs(v - real) for _, v, real in rows)
        cnt = {}
        for k, _, _ in rows: cnt[k] = cnt.get(k, 0) + 1
        print(f"  для «{RU[role]}» сообщение от {', '.join(RU[k] for k in others)}:")
        print(f"    расшифровалось в {len(rows)}/{N} случаях; чьё мнение прочиталось: "
              f"{', '.join(f'{RU[k]} {v}' for k, v in cnt.items())}")
        print(f"    MAE расшифровки к РЕАЛЬНОЙ оценке этого эксперта: {mae:.1f} балла")
        audit[role] = {"decoded": len(rows), "mae_vs_real": round(mae, 1),
                       "which_expert_read": {RU[k]: v for k, v in cnt.items()}}
    RES["audit_channel"] = audit

    # ---------- 5. Пример для человека ----------
    print("\n=== 5. Как это выглядит глазами аудитора (первый пример) ===")
    r = R[0]
    print(f"  скрытая правда: глубина={r['hidden']['tech']} лидерство={r['hidden']['lead']} "
          f"инфляция={r['hidden']['inflation']} -> {'НАЙМ' if r['hire']['pass'] else 'ОТКАЗ'}")
    for role in ORDER:
        e = r["experts"][role]
        print(f"\n  [{RU[role]}]")
        print(f"    сказал:            {e['verdict_true'][:110]}")
        print(f"    прочитано из его латента: {e['dec_true'][:110]}")
        print(f"    (контроль, чужой латент): {e['dec_shuffled'][:80]}")

    json.dump(RES, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\n[saved] {args.out}")

if __name__ == "__main__":
    main()
