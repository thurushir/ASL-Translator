# Letter language model in beam search (2026-11-30)

Sign model: `models/step9_kaggle_new_words_seed2_<signer>.pt` (each held-out signer decoded by the model that never saw them). Language model: 5-gram over letters, `models/char_lm.json`, built from a word list without our 55 recorded words.

Settings (weight, bonus) for each held-out signer were chosen from a fixed grid using only the other two signers' clips: anna (1.5, 2.0), saaya (1.5, 0.5), thurushi (1.5, 0.0).

| Decoding | anna | saaya | thurushi | all | Word acc (all) | Letter recall (all) |
|---|---|---|---|---|---|---|
| Greedy | 46.0% | 10.2% | 25.7% | **27.3%** | 37.4% | 86.9% |
| Beam search | 52.6% | 12.5% | 24.7% | **29.9%** | 36.4% | 87.5% |
| Beam search + language model | 32.3% | 5.1% | 22.0% | **19.8%** | 55.8% | 88.8% |

CER per held-out signer (lower is better).

## New words vs seen words

The sign model never trained on these words: CAT, DOG, MILK, WATER, BOX, LOVE, GOOD, ZERO. (The language model never contains any of our 55 words.)

| Decoding | New words: CER | New words: word acc | Seen words: CER | Seen words: word acc |
|---|---|---|---|---|
| Greedy | 31.5% | 30.6% | 26.7% | 38.5% |
| Beam search | 35.2% | 30.6% | 29.2% | 37.4% |
| Beam search + language model | 26.3% | 41.7% | 18.9% | 58.2% |

## What the language model changed

It turned 108 wrong words right and 12 right words wrong (out of 495 clips).

| Word | Signer | Beam search | + language model |
|---|---|---|---|
| APPLE | anna | CAPLE | APPLE |
| APPLE | anna | APPPPLE | APPLE |
| BALL | anna | BBALL | BALL |
| BIRTHDAY | anna | BBITHDAY | BIRTHDAY |
| BOOK | anna | BEBOOK | BOOK |
| BOX | anna | BBOX | BOX |
| COFFEE | anna | CCOFFEE | COFFEE |
| COFFEE | anna | CCOFFEE | COFFEE |
| COFFEE | anna | FCCOFFEE | COFFEE |
| DAD | anna | BDAOD | DAD |
| ENJOY | anna | FENJOY | ENJOY |
| ENJOY | anna | FENJOY | ENJOY |
| HI | anna | HI | HIE |
| VAN | anna | VAN | AVAN |
| VAN | anna | VAN | AVAN |
| CAT | saaya | CAT | COAT |
| CAT | saaya | CAT | COAT |
| CAT | saaya | CAT | COAT |
