---
title: "Latent Debate Beats Voting but Fails Its Own Audit: Decoding Hidden-State Exchange Between LoRA Experts"
author: "V. Borisov"
date: "2026-08-31"
---

# Latent Debate Beats Voting but Fails Its Own Audit
### Decoding Hidden-State Exchange Between LoRA Experts

> **Correction in version 2 (27.11.2026):** the headline result (F1 = 1.000 for latent debate, E4) did not replicate on a corrected dataset (E8b). See `CORRECTION.md`.

**Preprint, v1 — 31 August 2026.** Code and raw results: `moe_lora_eval/e4/`, `moe_lora_eval/e5/`.

---

## Abstract

We study an ensemble of low-rank adapters (LoRA) sharing one frozen 3B base model, in which the
adapters exchange **hidden states** rather than text before committing to a joint verdict. On a
seniority-assessment task we report three results, two positive and one negative, all on the same
frozen split.

**(1) Debate beats voting exactly where voting is structurally blind.** Our five experts split into
three systematically strict (F1 0.875, fn=10, fp=0) and two accurate (F1 1.000). Every naive
aggregation we tried — majority vote, mean of scores, median, and thresholding the mean score —
returns 0.875: the strict majority always wins by construction. Both debate variants reach 1.000,
because debate lets an expert *revise* rather than merely *be counted*. Latent debate additionally
attains 4× lower score error than text debate (MAE 0.7 vs 2.9).

**(2) The exchanged latent is readable — for two of three roles.** A trained projection
(LayerNorm + Linear → 8 soft tokens in embedding space) lets the frozen base reconstruct an
expert's verdict from its hidden state alone, with no access to the transcript. Against a shuffled-
latent control the reconstruction gain is significant for the technical role (MAE 7.5 vs 19.6,
gain 12.2, CI95 [7.3, 16.8]) and the leadership role (7.1 vs 23.1, gain 16.0, CI95 [12.0, 19.9]),
with binary-decision agreement of 0.893 and 0.947 against 0.573 and 0.493 for the control.

**(3) The role that matters most for auditing does not decode at all.** For the bluff-detection
role, reconstruction from the true latent is indistinguishable from reconstruction from a foreign
latent (MAE 24.5 vs 24.5, gain 0.0), and worse than the constant prior (22.5). Furthermore, when we
decode the *actual channel message* — the mean hidden state of the other experts — the decoder
identifies it as the leadership expert in **75 of 75** cases. Averaging hidden states does not
produce a mixture that can be attributed; it collapses onto a single role.

We take (3) as the central result: latent debate is cheap and accurate, but is **not** self-auditing.
Making it auditable is an open problem, not an engineering detail.

---

## 1. Introduction

Ensembles of language models are increasingly used to produce decisions that affect people —
credit, moderation, hiring. Two constraints then collide. First, such decisions must be explainable:
in Russian law, part 3 of article 16 of Federal Law 152-FZ obliges an operator to explain to the
data subject *how* a decision made by purely automated processing was reached. Second, in many
deployments the transcript cannot leave the customer's perimeter, which rules out cloud ensembles
and forces small local models.

An ensemble of LoRA adapters on one frozen base fits the second constraint well: *n* experts cost
one base model plus *n* small adapter sets. It is also natural to let them exchange hidden states
instead of text, since text exchange requires decoding and re-encoding at every round.

This paper asks whether that arrangement satisfies the first constraint too. If experts exchange
vectors, can the vector be read back — by us, not by the model — well enough to say *which expert
contributed what*? We find that the answer is role-dependent, and negative precisely for the role
whose contribution one would most want to audit.

## 2. Related work

**Multi-agent debate.** Debate among language models improves factuality and reasoning over
single-model answers and over simple aggregation. Our contribution is not debate itself but a
controlled comparison against *every* naive aggregator on an ensemble with a known, structured
disagreement pattern.

**Communication in continuous space.** CIPHER, Interlat and roughly sixteen further methods let
models exchange embeddings or hidden states rather than tokens. These works measure task
performance of the exchange. They do not ask whether the exchanged vector can be read back for
attribution.

**Mixtures of LoRA experts.** X-LoRA uses hidden states as input to a gate that scales adapters
token-by-token; MoLoRA, AdaMix and SMEAR study static merging versus dynamic routing. In all of
them the hidden state flows *into the router*. Here it flows *between experts*, as a message.

**Decoding hidden states.** The logit lens reads an intermediate hidden state through the model's
own output head; the tuned lens improves it with a learned affine probe per block; sparse
autoencoders extract features from activations. All are aimed at interpreting a single forward pass
of a single model. We apply the same family of tools to a different object — a vector that was
*exchanged* — and for a different purpose: attributing a decision, not describing a model.

## 3. Setup

**Task.** Given a transcript of a technical interview, decide whether the candidate meets a senior
bar, and output a numeric index.

**Base and experts.** Qwen2.5-3B-Instruct, 4-bit NF4, frozen. Experts are LoRA adapters trained on
bootstrap resamples (E4, five experts) or on three role prompts — technical, leadership,
bluff detection (E5).

**Data and splits.** Two synthetic benchmarks, both with a fixed split
(`--split_seed 0 --heldout_frac 0.25`). Experiment 1 uses an earlier set of 239 dialogues,
held-out n=59. Experiments 2 and 2b use a council benchmark of 300 candidates, held-out n=75,
built the other way round — *truth first, dialogue second*: a continuous latent profile
(`tech`, `lead`, `inflation`) is sampled, the transcript is generated to match it, and the hiring
label is a deterministic rule over the profile (veto at inflation ≥ 78, otherwise
0.6·tech + 0.4·lead ≥ 62; positive rate 0.38). The expert therefore learns to recover a latent
trait from text, and we know the correct answer by construction. Section 7 explains why only the
second benchmark should be trusted for absolute quality claims.

**Latent exchange.** For each expert, the hidden state of the final prompt token is taken; the mean
over the *other* experts is injected as a soft token into `inputs_embeds` when that expert
re-evaluates. This is the message on the channel, and it is the object we later try to decode.

**Decoder.** A separate process (the training framework globally patches attention classes, which
breaks the backward pass) trains LayerNorm + Linear mapping a hidden state to K=8 soft tokens in
embedding space. The frozen base then answers a fixed decode instruction. **The decoder sees only
the latent** — no transcript, no question.

**Controls, without which the numbers mean nothing.** *shuffled*: the latent of a different example
— if reconstruction is equally good, the decoder learned the answer distribution rather than
reading the vector. *zero*: the zero vector, i.e. the model's bare prior. *const*: the held-out mean,
a lower bound.

## 4. Experiment 1 — debate versus voting

| Judge | F1 | Acc | Index MAE | tp | fp | fn | tn |
|---|---|---|---|---|---|---|---|
| expert-1 | 0.875 | 0.831 | 2.2 | 35 | 0 | 10 | 14 |
| expert-2 | **1.000** | 1.000 | 0.7 | 45 | 0 | 0 | 14 |
| expert-3 | 0.875 | 0.831 | 2.1 | 35 | 0 | 10 | 14 |
| expert-4 | **1.000** | 1.000 | 0.9 | 45 | 0 | 0 | 14 |
| expert-5 | 0.875 | 0.831 | 2.1 | 35 | 0 | 10 | 14 |
| majority vote | 0.875 | 0.831 | 1.5 | 35 | 0 | 10 | 14 |
| mean index | 0.875 | 0.831 | 1.4 | 35 | 0 | 10 | 14 |
| median index | 0.875 | 0.831 | 1.5 | 35 | 0 | 10 | 14 |
| threshold on mean index | 0.875 | 0.831 | 1.5 | 35 | 0 | 10 | 14 |
| text debate | **1.000** | 1.000 | 2.9 | 45 | 0 | 0 | 14 |
| latent debate | **1.000** | 1.000 | **0.7** | 45 | 0 | 0 | 14 |

The ensemble is bimodal: three experts reject the same ten good candidates, two reject none. Every
aggregator that only *counts* opinions therefore reproduces the strict majority exactly — note that
all four aggregators return an identical confusion matrix, which is the signature of the failure
rather than a coincidence. Debate changes the opinions themselves, and the two accurate experts
carry the other three.

Latent debate matches text debate on the decision and is four times more accurate on the index
(MAE 0.7 vs 2.9). Our reading is that regenerating an opinion as text re-samples it, adding noise to
the numeric part, whereas passing the vector does not.

**Latency.** One exchange round, measured on an RTX 3090 with the 4-bit 3B base, 20 repetitions,
median prompt 1336 tokens: a text reply (the expert must generate its opinion in words so a
colleague can read it) takes 5793.8 ms; a latent reply (one forward pass, no generation) takes
197.4 ms — a factor of **29.3**. The ratio scales with reply length: here the model emits compact
JSON and stops at a median of 134 tokens out of 250 allowed; at 250 tokens the ratio would be
roughly 55. An earlier internal figure of 67× was obtained on a 0.5B model on CPU and does not
describe this configuration.

**A hypothesis that did not survive.** We expected latent exchange to be *less* conformist than
text, on the grounds that a vector is a weaker social signal than an assertion. We counted how often
an initially correct expert flipped to an incorrect majority: text 10/265 (3.8%), latent 12/265
(4.5%). Latent conformed slightly *more*. The effect is small and the protocol was single-round, so
we regard the anti-conformism claim as unsupported rather than refuted — but we no longer make it.

## 5. Experiment 2 — is the exchanged latent readable?

Round-trip reconstruction from the latent alone, n=75.

| Role | MAE true | MAE shuffled | MAE zero/const | Gain vs shuffled | CI95 | Significant | Decision agreement | ...for shuffled |
|---|---|---|---|---|---|---|---|---|
| technical | **7.5** | 19.6 | 17.0 | 12.2 | [7.3, 16.8] | yes | **0.893** | 0.573 |
| leadership | **7.1** | 23.1 | 16.4 | 16.0 | [12.0, 19.9] | yes | **0.947** | 0.493 |
| bluff detection | 24.5 | 24.5 | 22.5 | **0.0** | [0.0, 0.0] | **no** | 0.800 | 0.800 |

For two roles the vector genuinely carries the verdict: reconstruction beats both the foreign-latent
control and the prior by a wide, significant margin, and the binary decision is recovered in 89% and
95% of cases against 57% and 49% for the control.

For the third role it carries nothing the probe can reach. True and shuffled latents give identical
error (24.5), and both are *worse* than simply predicting the constant (22.5) — the probe is not
merely uninformative, it is misled. Decision agreement of 0.800 is uninformative here because it
equals the control exactly: it reflects class balance, not reading.

We do not conclude that the bluff signal is absent from the hidden state. We conclude that it is not
**linearly** available: a LayerNorm + Linear probe is a member of the tuned-lens family, and this is
the family failing. Whether a non-linear probe, a contrastive objective, or a sparse autoencoder
recovers it is open.

## 6. Experiment 2b — decoding the channel itself

The message actually transmitted in debate is not one expert's latent but the **mean over the other
experts**. Decoding that mean gives MAE 8.0 against the real average opinion for the technical role
and 10.9 for the bluff role — usable as a summary.

But the identity is gone. Asked which expert it is reading, the decoder answers "leadership" in
**75 of 75** cases for both channels. The average of hidden states does not behave like a mixture
that can be decomposed; it reads as a single dominant role.

This is the sharpest form of the negative result. A system whose experts communicate by averaging
hidden states cannot, by that mechanism, tell a human which expert influenced the verdict — even
when the *content* of the message survives decoding. Attribution therefore requires either a
different channel design or a decoder trained specifically to separate contributions, and it does
not come for free with the architecture.

## 7. Limitations

We state these because several of them materially weaken the numbers above.

1. **Everything is synthetic.** The interviews were generated, not recorded. There is no live human
   inside them and no real hiring outcome. Transfer to real transcripts is untested and is the
   largest risk to every claim in this paper.
2. **The two experiments run on two different benchmarks, and only one of them is sound.**
   Experiments 2 and 2b use a generator with a continuous latent profile: 300 candidates,
   `tech`/`lead`/`inflation` sampled over wide ranges (observed 25–94 / 25–95 / 1–100), the hiring
   label a deterministic rule over that profile (veto at inflation ≥ 78, else 0.6·tech + 0.4·lead
   ≥ 62), positive rate 0.38. Experiment 1 uses an earlier 239-dialogue set whose labels we later
   found **degenerate**: the pass label was almost a pure function of candidate *archetype*
   (17 of 18 cells were exactly 0.00 or 1.00), so an honest low-competence candidate passed.
   Experiment 1's F1 figures should therefore be read as evidence about *aggregation behaviour
   under structured disagreement* — a conclusion that does not depend on label quality, since it
   rests on the identity of the four confusion matrices — and not as evidence about the quality of
   seniority measurement.
3. **F1 = 1.000 is a ceiling artefact.** Every expert has fp = 0; the task as labelled never lets a
   bad candidate through. A metric that saturates hides differences.
4. **"0.925 ± 0.068" is a bad summary** of a bimodal ensemble (three at 0.875, two at 1.000). We
   report the modes.
5. **Small held-out sets** (59 and 75) and a single base model, single seed for the split.
6. **Single-round debate.** The conformism measurement in particular deserves a multi-round protocol
   with cases of genuine disagreement.

## 8. Conclusion

Letting LoRA experts exchange hidden states is a good engineering trade: it matches text debate on
the decision, is four times more accurate on the numeric score, and is roughly thirty times cheaper
per exchange. It also beats every naive aggregator on an ensemble whose members disagree
systematically rather than randomly — which is the case where ensembles are supposed to help and
voting does not.

It is not, however, self-auditing. Two of three expert roles decode well from their own latent; the
third does not decode at all; and the averaged channel message, while readable in content, loses the
identity of who said it. For any deployment where a decision about a person must be explained, that
gap — not throughput, not accuracy — is the binding constraint.

## Reproduction

```bash
# Experiment 1
python moe_lora_eval/e4/debate.py --data dataset.jsonl \
  --base unsloth/Qwen2.5-3B-Instruct --n_experts 5 --epochs 3 \
  --split_seed 0 --heldout_frac 0.25 --out e4_results.json

# Latency
python moe_lora_eval/e4/measure_latency.py --data dataset.jsonl \
  --base unsloth/Qwen2.5-3B-Instruct --repeats 20 --out latency.json

# Experiment 2 (two processes: the training framework patches attention globally)
python moe_lora_eval/e5/dump_latent.py    --data dataset.jsonl --out latents_cache.pt
python moe_lora_eval/e5/train_decoder.py  --data dataset.jsonl --cache latents_cache.pt --out latent.json
python moe_lora_eval/e5/analyze_latent.py --preds results/latent.json
```

Raw outputs: `e4/results/e4_results.json`, `e4/results/latency-2026-08-30.json`,
`e5/results/e5_results.json`, `e5/results/latent.json`.
