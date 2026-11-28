# Letter language model in beam search (2026-11-28)

Sign model: `models/step5_speed_<signer>.pt` (each held-out signer decoded by the model that never saw them). Language model: 5-gram over letters, `models/char_lm.json`, built from a word list without our 55 recorded words.

Settings (weight, bonus) for each held-out signer were chosen from a fixed grid using only the other two signers' clips: anna (1.0, 3.0), saaya (1.5, 2.0), thurushi (1.0, 0.5).

| Decoding | anna | saaya | thurushi | all | Word acc (all) | Letter recall (all) |
|---|---|---|---|---|---|---|
| Greedy | 27.7% | 9.4% | 25.0% | **20.7%** | 40.2% | 84.6% |
| Beam search | 28.5% | 9.1% | 24.7% | **20.8%** | 39.8% | 85.4% |
| Beam search + language model | 21.0% | 5.8% | 22.6% | **16.5%** | 56.4% | 87.8% |

CER per held-out signer (lower is better).

## What the language model changed

It turned 95 wrong words right and 13 right words wrong (out of 495 clips).

| Word | Signer | Beam search | + language model |
|---|---|---|---|
| APPLE | anna | FAPPLE | APPLE |
| APPLE | anna | APPPLE | APPLE |
| BIRTHDAY | anna | BIRTHAY | BIRTHDAY |
| BIRTHDAY | anna | FIRTHAY | BIRTHDAY |
| BOOK | anna | FOOK | BOOK |
| BOX | anna | BBOOX | BOX |
| COFFEE | anna | FOFFEE | COFFEE |
| COFFEE | anna | FOFFE | COFFEE |
| COFFEE | anna | FOFFE | COFFEE |
| ENJOY | anna | AENJOY | ENJOY |
| EXTRA | anna | FEXTRA | EXTRA |
| EXTRA | anna | EZXTRA | EXTRA |
| CAT | anna | CAT | FAT |
| VIDEO | anna | VIDEO | VIDE |
| CAT | saaya | CAT | CALT |
| CAT | saaya | CAT | CATA |
| FOX | saaya | FOX | FOOD |
| HI | saaya | HI | I |
