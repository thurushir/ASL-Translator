# Letter language model in beam search (2026-11-30)

Sign model: `models/step9_kaggle_seed1_<signer>.pt` (each held-out signer decoded by the model that never saw them). Language model: 5-gram over letters, `models/char_lm.json`, built from a word list without our 55 recorded words.

Settings (weight, bonus) for each held-out signer were chosen from a fixed grid using only the other two signers' clips: anna (0.75, 3.0), saaya (1.5, 0.0), thurushi (1.5, 0.0).

| Decoding | anna | saaya | thurushi | all | Word acc (all) | Letter recall (all) |
|---|---|---|---|---|---|---|
| Greedy | 35.3% | 8.1% | 26.1% | **23.2%** | 36.6% | 85.4% |
| Beam search | 38.4% | 9.4% | 25.1% | **24.3%** | 34.7% | 86.8% |
| Beam search + language model | 35.3% | 5.5% | 22.6% | **21.1%** | 52.1% | 87.7% |

CER per held-out signer (lower is better).

## What the language model changed

It turned 96 wrong words right and 10 right words wrong (out of 495 clips).

| Word | Signer | Beam search | + language model |
|---|---|---|---|
| BALL | anna | BAL | BALL |
| CAT | anna | CFCAT | CAT |
| COFFEE | anna | COFEE | COFFEE |
| DOG | anna | DDOG | DOG |
| ENJOY | anna | CENJOY | ENJOY |
| EXTRA | anna | FEXTRA | EXTRA |
| EXTRA | anna | FEXTRA | EXTRA |
| EXTRA | anna | FEXTRA | EXTRA |
| FRIEND | anna | FRIERNDD | FRIEND |
| FRIEND | anna | FRIENDD | FRIEND |
| FUZZY | anna | FUEZZY | FUZZY |
| FUZZY | anna | FUZZZY | FUZZY |
| VOW | anna | VOW | BROW |
| FRIEND | saaya | FRIEND | FIEND |
| MY | saaya | MY | Y |
| MY | saaya | MY | Y |
| PIZZA | saaya | PIZZA | PIA |
| VIDEO | saaya | VIDEO | VIDE |
