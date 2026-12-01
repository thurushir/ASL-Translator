# Letter language model in beam search (2026-12-01)

Sign model: `models/step10_kaggle4_seed1_<signer>.pt` (each held-out signer decoded by the model that never saw them). Language model: 5-gram over letters, `models/char_lm.json`, built from a word list without our 55 recorded words.

Settings (weight, bonus) for each held-out signer were chosen from a fixed grid using only the other two signers' clips: anna (1.5, 3.0), saaya (1.5, 1.5), thurushi (1.5, 1.0).

| Decoding | anna | saaya | thurushi | all | Word acc (all) | Letter recall (all) |
|---|---|---|---|---|---|---|
| Greedy | 29.1% | 10.5% | 22.8% | **20.8%** | 40.0% | 86.7% |
| Beam search | 31.5% | 17.6% | 23.3% | **24.1%** | 37.0% | 87.5% |
| Beam search + language model | 17.6% | 4.3% | 18.0% | **13.3%** | 65.5% | 90.3% |

CER per held-out signer (lower is better).

## What the language model changed

It turned 152 wrong words right and 11 right words wrong (out of 495 clips).

| Word | Signer | Beam search | + language model |
|---|---|---|---|
| APPLE | anna | BAPPLE | APPLE |
| APPLE | anna | CAPPLE | APPLE |
| APPLE | anna | APPPLE | APPLE |
| BIRTHDAY | anna | IRTHDAY | BIRTHDAY |
| BOOK | anna | BOK | BOOK |
| BOOK | anna | OOK | BOOK |
| BOOK | anna | BOK | BOOK |
| CAT | anna | CCAT | CAT |
| COFFEE | anna | CCOFFEE | COFFEE |
| COFFEE | anna | CCOFFEE | COFFEE |
| COFFEE | anna | CCOFFEE | COFFEE |
| DAD | anna | BDAD | DAD |
| MY | anna | MY | AMY |
| PIZZA | anna | PIZZA | PIZZIA |
| CAT | saaya | CAT | COAT |
| PIZZA | saaya | PIZZA | PIZA |
| YES | saaya | YES | YESS |
| YES | saaya | YES | YESS |
