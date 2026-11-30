# Word-frequency step on top of the letter language model (2026-11-30)

Sign model `models/step5_speed_<signer>.pt` (each held-out signer decoded by the model that never saw them). Candidates: top 10 from beam search + letter language model, with each signer's setting from `results/step9_lm_step5.json`. Each candidate gets + weight × its Zipf frequency (`wordfreq`).

The word weight is chosen for each held-out signer from 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0 using only the other two signers: all English words: anna 2.0, saaya 1.5, thurushi 2.0; without our 55 words: anna 0.0, saaya 0.0, thurushi 0.0. *Without our 55 words* removes them from the frequency list (all 55 are common English words, so keeping them flatters the step).

| Decoding | anna | saaya | thurushi | all | 2-3 letters | 4-5 letters | 6+ letters | Word acc (all) |
|---|---|---|---|---|---|---|---|---|
| Beam search + language model | 21.0% | 5.8% | 22.6% | 16.5% | 23.7% | 15.2% | 13.1% | 56.4% |
| + word step (all English words) | 16.5% | 3.8% | 20.9% | 13.7% | 19.8% | 11.9% | 12.2% | 67.9% |
| + word step (without our 55 words) | 21.0% | 5.8% | 22.6% | 16.5% | 23.7% | 15.2% | 13.1% | 56.4% |

CER (lower is better). Signer columns are held-out signers; the last three group words by length.

## Words the letter language model broke (right with plain beam search, wrong with it)

| Word | Signer | + language model | + word step (all English words) | + word step (without our 55 words) |
|---|---|---|---|---|
| CAT | anna | FAT | FAT | FAT |
| VIDEO | anna | VIDE | VIDEO | VIDE |
| CAT | saaya | CALT | CAT | CALT |
| CAT | saaya | CATA | CAT | CATA |
| FOX | saaya | FOOD | FOOD | FOOD |
| HI | saaya | I | I | I |
| NO | saaya | SNO | TO | SNO |
| THANKS | saaya | THANK | THANK | THANK |
| VIDEO | saaya | IDEO | VIDEO | IDEO |
| YES | saaya | YESS | YES | YESS |
| ZERO | saaya | ZER | ZERO | ZER |
| HI | thurushi | PHI | HI | PHI |
| MY | thurushi | MAY | MY | MAY |
