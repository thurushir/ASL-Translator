# LSTM + CTC averaged over 3 runs

Runs: `results/step9_kaggle_new_words.json`, `results/step9_kaggle_new_words_seed1.json`, `results/step9_kaggle_new_words_seed2.json`. Held-out signer scores; lower CER is better.
Compare a change by its **mean** over seeds; a gain smaller than the CER range between seeds may be noise.

| Model | Signer | CER per run (step9_kaggle_new_words / step9_kaggle_new_words_seed1 / step9_kaggle_new_words_seed2) | CER mean | CER range | Word acc mean | Letter recall mean | CER (no J/Z) mean |
|---|---|---|---|---|---|---|---|
| LSTM+CTC | anna | 35.2% / 34.8% / 46.0% | **38.6%** | 34.8%-46.0% | 12.5% | 88.0% | 34.3% |
| LSTM+CTC | saaya | 11.1% / 9.6% / 10.2% | **10.3%** | 9.6%-11.1% | 66.1% | 93.6% | 9.1% |
| LSTM+CTC | thurushi | 24.5% / 24.1% / 25.7% | **24.8%** | 24.1%-25.7% | 30.5% | 77.0% | 25.8% |
| LSTM+CTC | all | 23.6% / 22.8% / 27.3% | **24.6%** | 22.8%-27.3% | 36.4% | 86.2% | 23.1% |
| Baseline B | anna | 42.0% | 42.0% | - | 7.9% | 65.0% | 38.5% |
| Baseline B | saaya | 39.9% | 39.9% | - | 21.8% | 68.2% | 33.7% |
| Baseline B | thurushi | 27.9% | 27.9% | - | 25.5% | 73.2% | 24.7% |
| Baseline B | all | 36.6% | 36.6% | - | 18.4% | 68.8% | 32.3% |
