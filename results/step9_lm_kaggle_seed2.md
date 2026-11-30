# Letter language model in beam search (2026-11-30)

Sign model: `models/step9_kaggle_seed2_<signer>.pt` (each held-out signer decoded by the model that never saw them). Language model: 5-gram over letters, `models/char_lm.json`, built from a word list without our 55 recorded words.

Settings (weight, bonus) for each held-out signer were chosen from a fixed grid using only the other two signers' clips: anna (1.5, 3.0), saaya (1.5, 0.0), thurushi (1.5, 0.0).

| Decoding | anna | saaya | thurushi | all | Word acc (all) | Letter recall (all) |
|---|---|---|---|---|---|---|
| Greedy | 38.0% | 8.2% | 22.8% | **23.0%** | 41.4% | 86.0% |
| Beam search | 43.3% | 8.5% | 22.1% | **24.6%** | 41.8% | 87.0% |
| Beam search + language model | 32.6% | 6.0% | 18.9% | **19.1%** | 55.6% | 87.4% |

CER per held-out signer (lower is better).

## What the language model changed

It turned 77 wrong words right and 9 right words wrong (out of 495 clips).

| Word | Signer | Beam search | + language model |
|---|---|---|---|
| APPLE | anna | APPPLE | APPLE |
| BALL | anna | FBALL | BALL |
| BIRTHDAY | anna | BIRTDY | BIRTHDAY |
| BIRTHDAY | anna | BIRTHKAY | BIRTHDAY |
| BIRTHDAY | anna | CBBIRTHAY | BIRTHDAY |
| BOOK | anna | FBOOK | BOOK |
| BOX | anna | FBOOX | BOX |
| COFFEE | anna | CCOFFEE | COFFEE |
| COFFEE | anna | CCCOFFEE | COFFEE |
| COFFEE | anna | CCOFFEE | COFFEE |
| DAD | anna | CDADK | DAD |
| FOX | anna | FCFFOX | FOX |
| SORRY | saaya | SORRY | SORY |
| TAXI | saaya | TAXI | TAI |
| VIDEO | saaya | VIDEO | IDEO |
| CAT | thurushi | CAT | COAT |
| GYM | thurushi | GYM | GAM |
| HI | thurushi | HI | PHI |
