# Latent Debate Between LoRA Experts — and the point where it stops being auditable

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22214122.svg)](https://doi.org/10.5281/zenodo.22214122)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

> **Correction (version 2, 27.11.2026).** The headline result did not replicate: on a corrected dataset (E8b) latent debate reduced F1 from 0.923 (voting) to 0.795. The v1 dataset had only 18 distinct situations, so F1 = 1.000 reflected bucket recognition, not the benefit of debate. See [paper/CORRECTION.md](paper/CORRECTION.md).

Several LoRA adapters share one frozen Qwen2.5-3B and assess a technical interview. Instead of
exchanging text, they exchange **hidden states**. This repository contains the data, the code and
the raw outputs behind three findings — two positive and one negative.

**The negative one first, because it is the interesting one.**

We wanted to show that a latent debate can be audited: that the vector the experts pass around can
be read back well enough to say *which expert influenced the verdict*. It cannot, in two ways:

- The **bluff-detection** expert's latent does not decode at all — MAE 24.5 from its own latent
  versus 24.5 from a *foreign* latent, and worse than simply predicting the constant (22.5). The
  probe is not merely uninformative; it is misled.
- Decoding the **actual channel message** — the mean hidden state of the other experts — the
  decoder identifies the sender as the *leadership* expert in **75 of 75** cases, on both channels
  that decode at all. The content survives averaging; the identity does not.

Averaging hidden states does not produce a mixture you can take apart again. A council that
communicates this way cannot, by that mechanism, tell a human who influenced what.

## Verify every number in 5 seconds, on CPU, without downloading a model

All headline numbers are computed from saved predictions, not from a live model:

```bash
python verify/analyze_latent.py --preds results/latent.json
```

No GPU, no model download, no API key. The script prints the round-trip table, a paired bootstrap
(5000 iterations) with 95% confidence intervals, decision agreement against controls, the channel
audit, and one worked example seen through the auditor's eyes.

## The two positive findings

**1. Debate beats voting exactly where voting is structurally blind.** Five experts split into
three systematically strict (F1 0.875, fn=10, fp=0) and two accurate (1.000). Every naive
aggregation returns 0.875 — and returns it with the **same confusion matrix**, 35/0/10/14:

| judge | F1 | index MAE | tp | fp | fn | tn |
|---|---|---|---|---|---|---|
| strict experts (×3) | 0.875 | 2.1–2.2 | 35 | 0 | 10 | 14 |
| accurate experts (×2) | 1.000 | 0.7–0.9 | 45 | 0 | 0 | 14 |
| majority vote | 0.875 | 1.5 | 35 | 0 | 10 | 14 |
| mean index | 0.875 | 1.4 | 35 | 0 | 10 | 14 |
| median index | 0.875 | 1.5 | 35 | 0 | 10 | 14 |
| threshold on mean | 0.875 | 1.5 | 35 | 0 | 10 | 14 |
| **text debate** | **1.000** | 2.9 | 45 | 0 | 0 | 14 |
| **latent debate** | **1.000** | **0.7** | 45 | 0 | 0 | 14 |

Identical confusion matrices are the signature of the failure, not a coincidence: an aggregator
that only *counts* opinions must reproduce the strict majority. Debate changes the opinions
themselves. Takeaway even if you never touch latents: **if your ensemble errs systematically rather
than randomly, voting fixes nothing — and you can check this in one line by comparing the confusion
matrices of different aggregators.**

**2. An individual expert's latent does decode — for two roles out of three**, against three
controls (foreign latent, zero vector, constant prior):

| role | own latent | foreign | zero/const | gain, 95% CI | decision agreement | ...control |
|---|---|---|---|---|---|---|
| technical | **7.5** | 19.6 | 17.0 | +12.2 [7.3, 16.8] | **89%** | 57% |
| leadership | **7.1** | 23.1 | 16.4 | +16.0 [12.0, 19.9] | **95%** | 49% |
| bluff detection | 24.5 | 24.5 | 22.5 | +0.0 | 80% | 80% |

**One exchange round is 29× cheaper than a text one**: 197.4 ms for a single forward pass versus
5793.8 ms to generate an opinion in words (RTX 3090, 4-bit 3B, 20 repetitions, median prompt 1336
tokens). The ratio scales with reply length — here the model emits compact JSON and stops at a
median of 134 tokens.

## What is here

| Path | What |
|---|---|
| `data/council-N300.jsonl` | the benchmark — see below |
| `verify/analyze_latent.py` | reproduces every table above from saved predictions, CPU, seconds |
| `train/dump_latent.py` | trains the role experts and dumps their hidden states (needs a GPU) |
| `train/train_decoder.py` | trains the decoder projection (separate process — see note) |
| `latency/measure_latency.py` | measures the text-vs-latent exchange cost on your own hardware |
| `results/` | raw JSON behind every number, plus the trained decoder projection |
| `paper/preprint.md` | the write-up, with all six limitations |

## The benchmark, and why it is built backwards

`data/council-N300.jsonl` — 300 candidates, generated **truth first, dialogue second**:

1. sample a continuous latent profile — `tech`, `lead`, `inflation` (observed ranges 25–94, 25–95,
   1–100);
2. generate an interview transcript *to match that profile*: high `tech` gives specifics ("an
   800M-row table, 5k RPS, bloat"), high `inflation` gives bluff — scale without numbers;
3. the hiring label is a deterministic rule over the profile: veto at `inflation ≥ 78`, otherwise
   `0.6·tech + 0.4·lead ≥ 62`. Positive rate 0.38.

So the ground truth is known **by construction**, and an expert is measured on whether it recovers
a hidden trait from text — not on whether it agrees with another LLM. That is the part we expect to
be reused most.

## Two things that will cost you a day if nobody tells you

**A raw hidden state cannot be dropped straight into embedding space.** They are different spaces
at different scales. The fix is a trained bridge — `LayerNorm + Linear` — and that same projection
turns out to be what makes decoding possible at all.

**Unsloth patches transformers globally on import** (`Qwen2Attention`, `Qwen2DecoderLayer`), which
breaks the backward pass to a trainable projection. Hence two processes: `dump_latent.py` extracts
latents with unsloth loaded, `train_decoder.py` trains the decoder on unmodified transformers.

## Honest limitations

Everything here is **synthetic** — no live human inside those interviews, no real hiring outcome.
Transfer to real transcripts is untested and is the largest risk to every claim.

The two experiments also sit on **two different benchmarks**, and only one is sound. The latent work
(findings 2 and the negative one) uses the N300 council benchmark described above. The
voting-versus-debate table uses an earlier 239-dialogue set whose labels we later found
**degenerate**: the pass label was almost a pure function of candidate *archetype* (17 of 18 cells
were exactly 0.00 or 1.00). Read that table as evidence about *aggregation behaviour under
structured disagreement* — a conclusion that rests on the identity of the four confusion matrices
and does not depend on label quality — not as a measurement of assessment quality.

`paper/preprint.md` lists all six limitations, including the F1 ceiling (every expert has fp = 0)
and the single-round protocol.

## Related work we are not claiming

Hidden-state exchange between models: CIPHER, Interlat and some sixteen further methods. Mixtures of
LoRA experts routed by hidden states: X-LoRA, MoLoRA, AdaMix, SMEAR. Decoding a hidden state through
the model's own head: logit lens, tuned lens, sparse autoencoders — our decoder is a member of that
family. None of these are ours.

What we looked at is a different **object** (a vector that was *exchanged between experts*, not an
activation of one forward pass) for a different **purpose** (attributing a decision to a specific
expert, not interpreting a model). The negative result above is about that purpose.

## Licence

Code — MIT (`LICENSE`). Data — CC BY 4.0 (`data/LICENSE-DATA`). The data is synthetic and contains
no personal data.

## Not included

Trained LoRA adapters (115 MB each). They are reproducible from `data/` plus `train/dump_latent.py`;
budget roughly half an hour on a rented 3090.

## Cite

```bibtex
@software{borisov_latent_debate_2026,
  author    = {Borisov, Vyacheslav},
  title     = {Latent Debate Between LoRA Experts: hidden-state exchange,
               its decodability, and where attribution breaks},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.22214122},
  url       = {https://github.com/iconicompany/latent-debate}
}
```

The DOI above is the *concept* DOI — it always resolves to the latest version.

---

Русскоязычный разбор с граблями — статья на Habr (ссылка появится здесь после публикации).
