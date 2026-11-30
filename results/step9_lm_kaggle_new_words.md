# Letter language model in beam search (2026-11-30)

Sign model: `models/step9_kaggle_new_words_<signer>.pt` (each held-out signer decoded by the model that never saw them). Language model: 5-gram over letters, `models/char_lm.json`, built from a word list without our 55 recorded words.

Settings (weight, bonus) for each held-out signer were chosen from a fixed grid using only the other two signers' clips: anna (1.5, 1.5), saaya (1.5, 1.5), thurushi (1.5, 0.0).

| Decoding | anna | saaya | thurushi | all | Word acc (all) | Letter recall (all) |
|---|---|---|---|---|---|---|
| Greedy | 35.2% | 11.1% | 24.5% | **23.6%** | 35.4% | 85.2% |
| Beam search | 36.9% | 14.0% | 24.3% | **25.1%** | 33.9% | 86.0% |
| Beam search + language model | 20.9% | 6.0% | 22.0% | **16.3%** | 58.2% | 87.0% |

CER per held-out signer (lower is better).

## New words vs seen words

The sign model never trained on these words: CAT, DOG, MILK, WATER, BOX, LOVE, GOOD, ZERO. (The language model never contains any of our 55 words.)

| Decoding | New words: CER | New words: word acc | Seen words: CER | Seen words: word acc |
|---|---|---|---|---|
| Greedy | 28.5% | 30.6% | 22.9% | 36.2% |
| Beam search | 32.2% | 26.4% | 24.0% | 35.2% |
| Beam search + language model | 20.4% | 52.8% | 15.7% | 59.1% |

## What the language model changed

It turned 129 wrong words right and 9 right words wrong (out of 495 clips).

| Word | Signer | Beam search | + language model |
|---|---|---|---|
| APPLE | anna | FAPLE | APPLE |
| BALL | anna | FBALL | BALL |
| BIRTHDAY | anna | BIRTHAY | BIRTHDAY |
| BOOK | anna | BOK | BOOK |
| BOX | anna | FOKX | BOX |
| BOX | anna | FOX | BOX |
| COFFEE | anna | CCCOFFEE | COFFEE |
| COFFEE | anna | CCOFFEE | COFFEE |
| EGG | anna | FEGGGG | EGG |
| ENJOY | anna | FENJOY | ENJOY |
| ENJOY | anna | FENJOY | ENJOY |
| EXTRA | anna | FEXTRA | EXTRA |
| CAT | anna | CAT | COAT |
| CAT | anna | CAT | COAT |
| CAT | anna | CAT | CAPT |
| VOW | anna | VOW | BOW |
| HI | saaya | HI | GHI |
| NO | saaya | NO | NONO |
