# Word-frequency step on top of the letter language model (2026-11-30)

Sign model `models/step9_speed_seed2_<signer>.pt` (each held-out signer decoded by the model that never saw them). Candidates: top 10 from beam search + letter language model, with each signer's setting from `results/step9_lm_speed_seed2.json`. Each candidate gets + weight × its Zipf frequency (`wordfreq`).

The word weight is chosen for each held-out signer from 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0 using only the other two signers: all English words: anna 1.5, saaya 2.0, thurushi 3.0; without our 55 words: anna 0.0, saaya 0.0, thurushi 0.0. *Without our 55 words* removes them from the frequency list (all 55 are common English words, so keeping them flatters the step).

| Decoding | anna | saaya | thurushi | all | 2-3 letters | 4-5 letters | 6+ letters | Word acc (all) |
|---|---|---|---|---|---|---|---|---|
| Beam search + language model | 28.2% | 8.1% | 23.5% | 20.0% | 27.5% | 21.1% | 11.6% | 52.3% |
| + word step (all English words) | 25.4% | 5.5% | 24.0% | 18.3% | 26.1% | 20.3% | 8.1% | 61.0% |
| + word step (without our 55 words) | 28.2% | 8.1% | 23.5% | 20.0% | 27.5% | 21.1% | 11.6% | 52.3% |

CER (lower is better). Signer columns are held-out signers; the last three group words by length.

## Words the letter language model broke (right with plain beam search, wrong with it)

| Word | Signer | + language model | + word step (all English words) | + word step (without our 55 words) |
|---|---|---|---|---|
| CAT | saaya | COAT | COAT | COAT |
| CAT | saaya | COAT | COAT | COAT |
| CAT | saaya | CATA | CAT | CATA |
| NO | saaya | SNO | TO | SNO |
| PIZZA | saaya | PIZA | PIZZA | PIZA |
| FRIEND | thurushi | FRIED | FRIEND | FRIED |
| MY | thurushi | MAY | MY | MAY |
| MY | thurushi | MAY | MAY | MAY |
| PIZZA | thurushi | PIZA | PIZZA | PIZA |
| SQUARE | thurushi | QUARE | SQUARE | QUARE |
