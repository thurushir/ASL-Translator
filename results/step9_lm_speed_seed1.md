# Letter language model in beam search (2026-11-30)

Sign model: `models/step9_speed_seed1_<signer>.pt` (each held-out signer decoded by the model that never saw them). Language model: 5-gram over letters, `models/char_lm.json`, built from a word list without our 55 recorded words.

Settings (weight, bonus) for each held-out signer were chosen from a fixed grid using only the other two signers' clips: anna (1.0, 3.0), saaya (1.0, 0.0), thurushi (1.0, 0.0).

| Decoding | anna | saaya | thurushi | all | Word acc (all) | Letter recall (all) |
|---|---|---|---|---|---|---|
| Greedy | 35.7% | 11.8% | 29.5% | **25.7%** | 31.3% | 81.3% |
| Beam search | 36.3% | 12.5% | 29.1% | **26.0%** | 31.3% | 82.1% |
| Beam search + language model | 34.5% | 6.8% | 23.4% | **21.6%** | 50.7% | 85.1% |

CER per held-out signer (lower is better).

## What the language model changed

It turned 105 wrong words right and 9 right words wrong (out of 495 clips).

| Word | Signer | Beam search | + language model |
|---|---|---|---|
| APPLE | anna | FAPPLE | APPLE |
| APPLE | anna | APPPPLE | APPLE |
| BALL | anna | BAL | BALL |
| BIRTHDAY | anna | FRTHDAY | BIRTHDAY |
| BOOK | anna | FOOK | BOOK |
| BOOK | anna | FOOK | BOOK |
| COFFEE | anna | LOFFE | COFFEE |
| EXTRA | anna | FEXTRA | EXTRA |
| LETTER | anna | LLETTER | LETTER |
| LETTER | anna | LETASER | LETTER |
| LOVE | anna | LLOVE | LOVE |
| NAME | anna | FNAME | NAME |
| CAT | anna | CAT | CLAT |
| DAD | anna | DAD | DIAD |
| VOW | anna | VOW | FOW |
| GYM | saaya | GYM | YM |
| GYM | saaya | GYM | YM |
| PIZZA | saaya | PIZZA | PIZA |
