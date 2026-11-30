# Word-frequency step on top of the letter language model (2026-11-30)

Sign model `models/step9_kaggle_seed1_<signer>.pt` (each held-out signer decoded by the model that never saw them). Candidates: top 10 from beam search + letter language model, with each signer's setting from `results/step9_lm_kaggle_seed1.json`. Each candidate gets + weight × its Zipf frequency (`wordfreq`).

The word weight is chosen for each held-out signer from 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0 using only the other two signers: all English words: anna 3.0, saaya 3.0, thurushi 3.0; without our 55 words: anna 0.0, saaya 0.0, thurushi 0.0. *Without our 55 words* removes them from the frequency list (all 55 are common English words, so keeping them flatters the step).

| Decoding | anna | saaya | thurushi | all | 2-3 letters | 4-5 letters | 6+ letters | Word acc (all) |
|---|---|---|---|---|---|---|---|---|
| Beam search + language model | 35.3% | 5.5% | 22.6% | 21.1% | 29.0% | 22.9% | 11.5% | 52.1% |
| + word step (all English words) | 30.1% | 3.0% | 21.7% | 18.3% | 24.4% | 20.2% | 9.5% | 62.0% |
| + word step (without our 55 words) | 35.3% | 5.5% | 22.6% | 21.1% | 29.0% | 22.9% | 11.5% | 52.1% |

CER (lower is better). Signer columns are held-out signers; the last three group words by length.

## Words the letter language model broke (right with plain beam search, wrong with it)

| Word | Signer | + language model | + word step (all English words) | + word step (without our 55 words) |
|---|---|---|---|---|
| VOW | anna | BROW | ROW | BROW |
| FRIEND | saaya | FIEND | FRIEND | FIEND |
| MY | saaya | Y | MY | Y |
| MY | saaya | Y | MY | Y |
| PIZZA | saaya | PIA | PIA | PIA |
| VIDEO | saaya | VIDE | VIDEO | VIDE |
| FRIEND | thurushi | FIEND | FRIEND | FIEND |
| MY | thurushi | MAY | MY | MAY |
| SIX | thurushi | SI | I | SI |
| SQUARE | thurushi | QUARE | SQUARE | QUARE |
