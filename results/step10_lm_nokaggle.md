# Letter language model in beam search (2026-11-30)

Sign model: `models/step10_nokaggle_<signer>.pt` (each held-out signer decoded by the model that never saw them). Language model: 5-gram over letters, `models/char_lm.json`, built from a word list without our 55 recorded words.

Settings (weight, bonus) for each held-out signer were chosen from a fixed grid using only the other two signers' clips: anna (1.0, 2.0), saaya (1.0, 0.0), thurushi (1.5, 1.0).

| Decoding | anna | saaya | thurushi | all | Word acc (all) | Letter recall (all) |
|---|---|---|---|---|---|---|
| Greedy | 28.5% | 8.4% | 25.5% | **20.8%** | 41.0% | 84.7% |
| Beam search | 27.9% | 8.7% | 24.8% | **20.5%** | 41.2% | 85.3% |
| Beam search + language model | 18.2% | 5.4% | 23.4% | **15.7%** | 58.4% | 87.5% |

CER per held-out signer (lower is better).

## What the language model changed

It turned 97 wrong words right and 12 right words wrong (out of 495 clips).

| Word | Signer | Beam search | + language model |
|---|---|---|---|
| APPLE | anna | FAPPLE | APPLE |
| APPLE | anna | FAPLE | APPLE |
| APPLE | anna | APPPLE | APPLE |
| BIRTHDAY | anna | BIRTHAY | BIRTHDAY |
| BOOK | anna | FOK | BOOK |
| BOOK | anna | FOK | BOOK |
| BOOK | anna | FOOK | BOOK |
| BOX | anna | FOX | BOX |
| BOX | anna | FOX | BOX |
| BOX | anna | FOX | BOX |
| DOG | anna | DO | DOG |
| ENJOY | anna | FENJOY | ENJOY |
| HI | anna | HI | HIL |
| VAN | anna | VAN | WAN |
| PIZZA | saaya | PIZZA | IZZA |
| HI | thurushi | HI | HUI |
| HI | thurushi | HI | PHI |
| HI | thurushi | HI | PHI |
