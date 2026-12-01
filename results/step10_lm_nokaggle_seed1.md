# Letter language model in beam search (2026-11-30)

Sign model: `models/step10_nokaggle_seed1_<signer>.pt` (each held-out signer decoded by the model that never saw them). Language model: 5-gram over letters, `models/char_lm.json`, built from a word list without our 55 recorded words.

Settings (weight, bonus) for each held-out signer were chosen from a fixed grid using only the other two signers' clips: anna (1.5, 2.0), saaya (1.5, 1.0), thurushi (1.5, 0.0).

| Decoding | anna | saaya | thurushi | all | Word acc (all) | Letter recall (all) |
|---|---|---|---|---|---|---|
| Greedy | 36.9% | 12.9% | 29.9% | **26.6%** | 29.3% | 81.7% |
| Beam search | 37.3% | 12.5% | 29.8% | **26.5%** | 30.1% | 83.0% |
| Beam search + language model | 32.2% | 7.2% | 25.5% | **21.7%** | 50.3% | 84.7% |

CER per held-out signer (lower is better).

## What the language model changed

It turned 113 wrong words right and 13 right words wrong (out of 495 clips).

| Word | Signer | Beam search | + language model |
|---|---|---|---|
| APPLE | anna | LAPPPLE | APPLE |
| BALL | anna | BAL | BALL |
| BALL | anna | BBAL | BALL |
| BIRTHDAY | anna | FIRTHDY | BIRTHDAY |
| BIRTHDAY | anna | FIRTHDAY | BIRTHDAY |
| BOOK | anna | FOOK | BOOK |
| BOOK | anna | FOOK | BOOK |
| BOX | anna | FBOX | BOX |
| BOX | anna | FOX | BOX |
| FAMILY | anna | FFAMILY | FAMILY |
| FAMILY | anna | FLFAMILY | FAMILY |
| FOX | anna | FFOX | FOX |
| CAT | anna | CAT | CLAT |
| HI | anna | HI | HIP |
| VOW | anna | VOW | FLOW |
| CAT | saaya | CAT | CATA |
| FRIEND | saaya | FRIEND | FRIED |
| HI | saaya | HI | HID |
