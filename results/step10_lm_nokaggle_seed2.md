# Letter language model in beam search (2026-12-01)

Sign model: `models/step10_nokaggle_seed2_<signer>.pt` (each held-out signer decoded by the model that never saw them). Language model: 5-gram over letters, `models/char_lm.json`, built from a word list without our 55 recorded words.

Settings (weight, bonus) for each held-out signer were chosen from a fixed grid using only the other two signers' clips: anna (1.5, 3.0), saaya (1.0, 1.5), thurushi (1.0, 0.0).

| Decoding | anna | saaya | thurushi | all | Word acc (all) | Letter recall (all) |
|---|---|---|---|---|---|---|
| Greedy | 30.8% | 13.0% | 28.7% | **24.2%** | 34.5% | 82.1% |
| Beam search | 29.5% | 13.0% | 27.7% | **23.4%** | 34.5% | 83.2% |
| Beam search + language model | 24.3% | 9.1% | 27.4% | **20.2%** | 51.3% | 83.3% |

CER per held-out signer (lower is better).

## What the language model changed

It turned 91 wrong words right and 8 right words wrong (out of 495 clips).

| Word | Signer | Beam search | + language model |
|---|---|---|---|
| APPLE | anna | FAPPLE | APPLE |
| APPLE | anna | FAPLE | APPLE |
| APPLE | anna | FAPPLE | APPLE |
| BIRTHDAY | anna | BIRTHDY | BIRTHDAY |
| BIRTHDAY | anna | BIRTHAY | BIRTHDAY |
| BOOK | anna | BOK | BOOK |
| COFFEE | anna | FOFFEE | COFFEE |
| COFFEE | anna | FOFFEE | COFFEE |
| COFFEE | anna | FOFFEE | COFFEE |
| ENJOY | anna | TENJOY | ENJOY |
| EXTRA | anna | FEXTRA | EXTRA |
| FAMILY | anna | FFAMILY | FAMILY |
| BOX | anna | BOX | BOOK |
| CAT | anna | CAT | FAT |
| CAT | anna | CAT | CRAT |
| FOX | anna | FOX | BOX |
| CAT | saaya | CAT | CATA |
| NO | saaya | NO | O |
