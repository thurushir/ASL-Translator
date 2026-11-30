# Word-frequency step on top of the letter language model (2026-11-30)

Sign model `models/step9_speed_seed1_<signer>.pt` (each held-out signer decoded by the model that never saw them). Candidates: top 10 from beam search + letter language model, with each signer's setting from `results/step9_lm_speed_seed1.json`. Each candidate gets + weight × its Zipf frequency (`wordfreq`).

The word weight is chosen for each held-out signer from 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0 using only the other two signers: all English words: anna 2.0, saaya 3.0, thurushi 3.0; without our 55 words: anna 0.0, saaya 0.0, thurushi 0.0. *Without our 55 words* removes them from the frequency list (all 55 are common English words, so keeping them flatters the step).

| Decoding | anna | saaya | thurushi | all | 2-3 letters | 4-5 letters | 6+ letters | Word acc (all) |
|---|---|---|---|---|---|---|---|---|
| Beam search + language model | 34.5% | 6.8% | 23.4% | 21.6% | 29.0% | 23.2% | 12.3% | 50.7% |
| + word step (all English words) | 29.8% | 4.8% | 21.6% | 18.7% | 25.1% | 20.4% | 10.4% | 63.2% |
| + word step (without our 55 words) | 34.5% | 6.8% | 23.4% | 21.6% | 29.0% | 23.2% | 12.3% | 50.7% |

CER (lower is better). Signer columns are held-out signers; the last three group words by length.

## Words the letter language model broke (right with plain beam search, wrong with it)

| Word | Signer | + language model | + word step (all English words) | + word step (without our 55 words) |
|---|---|---|---|---|
| CAT | anna | CLAT | CAT | CLAT |
| DAD | anna | DIAD | DAD | DIAD |
| VOW | anna | FOW | LOW | FOW |
| GYM | saaya | YM | GYM | YM |
| GYM | saaya | YM | GYM | YM |
| PIZZA | saaya | PIZA | PIZZA | PIZA |
| FUZZY | thurushi | FUZZ | FUZZY | FUZZ |
| TAXI | thurushi | TAI | TAXI | TAI |
| YES | thurushi | YET | YET | YET |
