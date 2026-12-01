# Letter language model in beam search (2026-12-01)

Sign model: `models/step10_kaggle4_<signer>.pt` (each held-out signer decoded by the model that never saw them). Language model: 5-gram over letters, `models/char_lm.json`, built from a word list without our 55 recorded words.

Settings (weight, bonus) for each held-out signer were chosen from a fixed grid using only the other two signers' clips: anna (1.0, 0.5), saaya (1.0, 0.5), thurushi (1.0, 0.5).

| Decoding | anna | saaya | thurushi | all | Word acc (all) | Letter recall (all) |
|---|---|---|---|---|---|---|
| Greedy | 28.9% | 8.1% | 22.1% | **19.7%** | 40.6% | 87.5% |
| Beam search | 32.8% | 9.8% | 21.6% | **21.4%** | 40.8% | 89.5% |
| Beam search + language model | 17.6% | 4.1% | 14.2% | **12.0%** | 64.0% | 90.1% |

CER per held-out signer (lower is better).

## What the language model changed

It turned 122 wrong words right and 7 right words wrong (out of 495 clips).

| Word | Signer | Beam search | + language model |
|---|---|---|---|
| APPLE | anna | FAPLE | APPLE |
| APPLE | anna | APLE | APPLE |
| BOOK | anna | FOOK | BOOK |
| BOOK | anna | FOOK | BOOK |
| BOOK | anna | FOOOK | BOOK |
| CAT | anna | CCAT | CAT |
| COFFEE | anna | FCCOFE | COFFEE |
| COFFEE | anna | FCOFFE | COFFEE |
| COFFEE | anna | FCOFFE | COFFEE |
| ENJOY | anna | ENJOOY | ENJOY |
| ENJOY | anna | FENJOY | ENJOY |
| EXTRA | anna | FEXTRA | EXTRA |
| HI | saaya | HI | HEI |
| NO | saaya | NO | SO |
| NO | saaya | NO | MO |
| VAN | saaya | VAN | KAN |
| HI | thurushi | HI | HIS |
| PIZZA | thurushi | PIZZA | PIZA |
