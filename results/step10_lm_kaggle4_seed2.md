# Letter language model in beam search (2026-12-01)

Sign model: `models/step10_kaggle4_seed2_<signer>.pt` (each held-out signer decoded by the model that never saw them). Language model: 5-gram over letters, `models/char_lm.json`, built from a word list without our 55 recorded words.

Settings (weight, bonus) for each held-out signer were chosen from a fixed grid using only the other two signers' clips: anna (1.5, 3.0), saaya (1.5, 0.5), thurushi (1.5, 0.0).

| Decoding | anna | saaya | thurushi | all | Word acc (all) | Letter recall (all) |
|---|---|---|---|---|---|---|
| Greedy | 30.2% | 10.1% | 20.1% | **20.1%** | 42.8% | 89.6% |
| Beam search | 34.0% | 12.8% | 18.6% | **21.8%** | 42.4% | 90.7% |
| Beam search + language model | 13.9% | 4.5% | 16.7% | **11.7%** | 67.1% | 91.4% |

CER per held-out signer (lower is better).

## What the language model changed

It turned 138 wrong words right and 16 right words wrong (out of 495 clips).

| Word | Signer | Beam search | + language model |
|---|---|---|---|
| APPLE | anna | BAPPLE | APPLE |
| APPLE | anna | APPPLE | APPLE |
| BALL | anna | BBALL | BALL |
| BALL | anna | BBBALL | BALL |
| BIRTHDAY | anna | BBIRTHDAYAY | BIRTHDAY |
| BIRTHDAY | anna | BBIRTHDAY | BIRTHDAY |
| BOOK | anna | BBOOK | BOOK |
| BOOK | anna | BBBOOK | BOOK |
| BOX | anna | BBBOX | BOX |
| BOX | anna | BBOX | BOX |
| BOX | anna | BBOX | BOX |
| COFFEE | anna | CCOFFEE | COFFEE |
| CAT | anna | CAT | COAT |
| CAT | anna | CAT | COAT |
| HI | anna | HI | CHI |
| NAME | anna | NAME | UNAME |
| NAME | anna | NAME | UNAME |
| CAT | saaya | CAT | CATA |
