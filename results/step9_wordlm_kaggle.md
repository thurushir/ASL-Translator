# Word-frequency step on top of the letter language model (2026-11-30)

Sign model `models/step9_kaggle_<signer>.pt` (each held-out signer decoded by the model that never saw them). Candidates: top 10 from beam search + letter language model, with each signer's setting from `results/step9_lm_kaggle.json`. Each candidate gets + weight × its Zipf frequency (`wordfreq`).

The word weight is chosen for each held-out signer from 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0 using only the other two signers: all English words: anna 1.5, saaya 1.5, thurushi 3.0; without our 55 words: anna 0.0, saaya 0.0, thurushi 0.0. *Without our 55 words* removes them from the frequency list (all 55 are common English words, so keeping them flatters the step).

| Decoding | anna | saaya | thurushi | all | 2-3 letters | 4-5 letters | 6+ letters | Word acc (all) |
|---|---|---|---|---|---|---|---|---|
| Beam search + language model | 22.1% | 5.0% | 22.1% | 16.4% | 26.1% | 15.2% | 10.9% | 58.8% |
| + word step (all English words) | 19.7% | 4.0% | 19.1% | 14.3% | 24.8% | 14.1% | 6.0% | 69.3% |
| + word step (without our 55 words) | 22.1% | 5.0% | 22.1% | 16.4% | 26.1% | 15.2% | 10.9% | 58.8% |

CER (lower is better). Signer columns are held-out signers; the last three group words by length.

## Words the letter language model broke (right with plain beam search, wrong with it)

| Word | Signer | + language model | + word step (all English words) | + word step (without our 55 words) |
|---|---|---|---|---|
| CAT | saaya | CATA | CAT | CATA |
| CAT | saaya | COAT | COAT | COAT |
| NO | saaya | SNO | TO | SNO |
| TAXI | saaya | TAI | TAXI | TAI |
| YES | saaya | YESS | YES | YESS |
| HI | thurushi | HOI | HI | HOI |
| HI | thurushi | PHI | HI | PHI |
| HI | thurushi | HUI | HI | HUI |
| MY | thurushi | MYA | MY | MYA |
| MY | thurushi | MAY | MY | MAY |
| MY | thurushi | MYA | MY | MYA |
| PIZZA | thurushi | PIZA | PIZZA | PIZA |
| SIX | thurushi | SI | SIX | SI |
| SQUARE | thurushi | QUARE | SQUARE | QUARE |
| VIDEO | thurushi | VIDE | VIDEO | VIDE |
| ZERO | thurushi | ZER | ZERO | ZER |
