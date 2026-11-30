# Letter language model in beam search (2026-11-30)

Sign model: `models/step9_speed_seed2_<signer>.pt` (each held-out signer decoded by the model that never saw them). Language model: 5-gram over letters, `models/char_lm.json`, built from a word list without our 55 recorded words.

Settings (weight, bonus) for each held-out signer were chosen from a fixed grid using only the other two signers' clips: anna (1.0, 3.0), saaya (1.5, 3.0), thurushi (1.5, 1.0).

| Decoding | anna | saaya | thurushi | all | Word acc (all) | Letter recall (all) |
|---|---|---|---|---|---|---|
| Greedy | 30.4% | 12.8% | 29.2% | **24.1%** | 33.5% | 80.3% |
| Beam search | 30.4% | 12.9% | 28.1% | **23.8%** | 33.9% | 81.1% |
| Beam search + language model | 28.2% | 8.1% | 23.5% | **20.0%** | 52.3% | 85.1% |

CER per held-out signer (lower is better).

## What the language model changed

It turned 101 wrong words right and 10 right words wrong (out of 495 clips).

| Word | Signer | Beam search | + language model |
|---|---|---|---|
| APPLE | anna | FAPPLE | APPLE |
| APPLE | anna | FAPPLE | APPLE |
| APPLE | anna | FAPPPLE | APPLE |
| BIRTHDAY | anna | FIRTHDAY | BIRTHDAY |
| BOOK | anna | BOK | BOOK |
| BOOK | anna | FOK | BOOK |
| BOOK | anna | BOK | BOOK |
| COFFEE | anna | FOFFEE | COFFEE |
| COFFEE | anna | FOFFEE | COFFEE |
| COFFEE | anna | FOFFEE | COFFEE |
| EXTRA | anna | FEXTRA | EXTRA |
| EXTRA | anna | FEXTRA | EXTRA |
| CAT | saaya | CAT | COAT |
| CAT | saaya | CAT | COAT |
| CAT | saaya | CAT | CATA |
| NO | saaya | NO | SNO |
| PIZZA | saaya | PIZZA | PIZA |
| FRIEND | thurushi | FRIEND | FRIED |
