# Word-frequency step on top of the letter language model (2026-11-30)

Sign model `models/step9_kaggle_seed2_<signer>.pt` (each held-out signer decoded by the model that never saw them). Candidates: top 10 from beam search + letter language model, with each signer's setting from `results/step9_lm_kaggle_seed2.json`. Each candidate gets + weight × its Zipf frequency (`wordfreq`).

The word weight is chosen for each held-out signer from 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0 using only the other two signers: all English words: anna 2.0, saaya 3.0, thurushi 3.0; without our 55 words: anna 0.0, saaya 0.0, thurushi 0.0. *Without our 55 words* removes them from the frequency list (all 55 are common English words, so keeping them flatters the step).

| Decoding | anna | saaya | thurushi | all | 2-3 letters | 4-5 letters | 6+ letters | Word acc (all) |
|---|---|---|---|---|---|---|---|---|
| Beam search + language model | 32.6% | 6.0% | 18.9% | 19.1% | 29.4% | 18.2% | 12.7% | 55.6% |
| + word step (all English words) | 31.6% | 4.1% | 17.9% | 17.9% | 27.5% | 17.1% | 11.6% | 62.8% |
| + word step (without our 55 words) | 32.6% | 6.0% | 18.9% | 19.1% | 29.4% | 18.2% | 12.7% | 55.6% |

CER (lower is better). Signer columns are held-out signers; the last three group words by length.

## Words the letter language model broke (right with plain beam search, wrong with it)

| Word | Signer | + language model | + word step (all English words) | + word step (without our 55 words) |
|---|---|---|---|---|
| SORRY | saaya | SORY | SORRY | SORY |
| TAXI | saaya | TAI | TAXI | TAI |
| VIDEO | saaya | IDEO | VIDEO | IDEO |
| CAT | thurushi | COAT | CAT | COAT |
| GYM | thurushi | GAM | GAM | GAM |
| HI | thurushi | PHI | HI | PHI |
| HI | thurushi | H | H | H |
| MY | thurushi | MYA | MY | MYA |
| ZOO | thurushi | ZO | ZOO | ZO |
