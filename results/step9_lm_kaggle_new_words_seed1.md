# Letter language model in beam search (2026-11-30)

Sign model: `models/step9_kaggle_new_words_seed1_<signer>.pt` (each held-out signer decoded by the model that never saw them). Language model: 5-gram over letters, `models/char_lm.json`, built from a word list without our 55 recorded words.

Settings (weight, bonus) for each held-out signer were chosen from a fixed grid using only the other two signers' clips: anna (1.5, 2.0), saaya (1.0, 0.0), thurushi (1.5, 0.0).

| Decoding | anna | saaya | thurushi | all | Word acc (all) | Letter recall (all) |
|---|---|---|---|---|---|---|
| Greedy | 34.8% | 9.6% | 24.1% | **22.8%** | 36.4% | 86.6% |
| Beam search | 34.9% | 12.3% | 24.7% | **24.0%** | 34.7% | 87.1% |
| Beam search + language model | 20.0% | 5.2% | 20.0% | **15.1%** | 59.8% | 88.9% |

CER per held-out signer (lower is better).

## New words vs seen words

The sign model never trained on these words: CAT, DOG, MILK, WATER, BOX, LOVE, GOOD, ZERO. (The language model never contains any of our 55 words.)

| Decoding | New words: CER | New words: word acc | Seen words: CER | Seen words: word acc |
|---|---|---|---|---|
| Greedy | 35.6% | 23.6% | 21.0% | 38.5% |
| Beam search | 37.8% | 19.4% | 22.0% | 37.4% |
| Beam search + language model | 22.2% | 43.1% | 14.0% | 62.6% |

## What the language model changed

It turned 131 wrong words right and 7 right words wrong (out of 495 clips).

| Word | Signer | Beam search | + language model |
|---|---|---|---|
| APPLE | anna | BAPPPLE | APPLE |
| APPLE | anna | BAPPPLE | APPLE |
| APPLE | anna | BAPQPPPLE | APPLE |
| BALL | anna | BBAL | BALL |
| BIRTHDAY | anna | BIRHAYAY | BIRTHDAY |
| BIRTHDAY | anna | BIRHAY | BIRTHDAY |
| BOOK | anna | FOOK | BOOK |
| BOOK | anna | FBOOK | BOOK |
| BOX | anna | FBOX | BOX |
| BOX | anna | FBOX | BOX |
| COFFEE | anna | CCOFFEE | COFFEE |
| COFFEE | anna | LCOFFEE | COFFEE |
| CAT | anna | CAT | COAT |
| CAT | saaya | CAT | CHAT |
| CAT | saaya | CAT | CHAT |
| NO | saaya | NO | ANO |
| GYM | thurushi | GYM | YM |
| HI | thurushi | HI | I |
