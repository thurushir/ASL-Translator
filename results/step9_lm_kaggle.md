# Letter language model in beam search (2026-11-30)

Sign model: `models/step9_kaggle_<signer>.pt` (each held-out signer decoded by the model that never saw them). Language model: 5-gram over letters, `models/char_lm.json`, built from a word list without our 55 recorded words.

Settings (weight, bonus) for each held-out signer were chosen from a fixed grid using only the other two signers' clips: anna (1.5, 2.0), saaya (1.5, 2.0), thurushi (1.5, 0.0).

| Decoding | anna | saaya | thurushi | all | Word acc (all) | Letter recall (all) |
|---|---|---|---|---|---|---|
| Greedy | 32.9% | 9.2% | 23.0% | **21.7%** | 40.4% | 85.8% |
| Beam search | 33.8% | 10.1% | 22.4% | **22.1%** | 39.8% | 86.6% |
| Beam search + language model | 22.1% | 5.0% | 22.1% | **16.4%** | 58.8% | 87.1% |

CER per held-out signer (lower is better).

## What the language model changed

It turned 110 wrong words right and 16 right words wrong (out of 495 clips).

| Word | Signer | Beam search | + language model |
|---|---|---|---|
| APPLE | anna | FAPLEE | APPLE |
| BIRTHDAY | anna | CIRTHAY | BIRTHDAY |
| BOOK | anna | COOK | BOOK |
| BOOK | anna | COOK | BOOK |
| BOX | anna | OX | BOX |
| CAT | anna | CCAT | CAT |
| COFFEE | anna | CCOFFEE | COFFEE |
| COFFEE | anna | CCOFFEE | COFFEE |
| COFFEE | anna | CCOFFEE | COFFEE |
| DAD | anna | FDAD | DAD |
| DOG | anna | FDOG | DOG |
| ENJOY | anna | CEENJOY | ENJOY |
| CAT | saaya | CAT | CATA |
| CAT | saaya | CAT | COAT |
| NO | saaya | NO | SNO |
| TAXI | saaya | TAXI | TAI |
| YES | saaya | YES | YESS |
| HI | thurushi | HI | HOI |
