# LSTM + CTC averaged over 3 runs

Runs: `results/step10_nokaggle.json`, `results/step10_nokaggle_seed1.json`, `results/step10_nokaggle_seed2.json`. Held-out signer scores; lower CER is better.
Compare a change by its **mean** over seeds; a gain smaller than the CER range between seeds may be noise.

| Model | Signer | CER per run (step10_nokaggle / step10_nokaggle_seed1 / step10_nokaggle_seed2) | CER mean | CER range | Word acc mean | Letter recall mean | CER (no J/Z) mean |
|---|---|---|---|---|---|---|---|
| LSTM+CTC | anna | 28.5% / 36.9% / 30.8% | **32.1%** | 28.5%-36.9% | 17.0% | 83.8% | 25.6% |
| LSTM+CTC | saaya | 8.4% / 12.9% / 13.0% | **11.4%** | 8.4%-13.0% | 60.6% | 91.7% | 11.0% |
| LSTM+CTC | thurushi | 25.5% / 29.9% / 28.7% | **28.0%** | 25.5%-29.9% | 27.3% | 73.0% | 29.9% |
| LSTM+CTC | all | 20.8% / 26.6% / 24.2% | **23.8%** | 20.8%-26.6% | 34.9% | 82.8% | 22.2% |
| Baseline B | anna | 42.0% | 42.0% | - | 7.9% | 65.0% | 38.5% |
| Baseline B | saaya | 39.9% | 39.9% | - | 21.8% | 68.2% | 33.7% |
| Baseline B | thurushi | 27.9% | 27.9% | - | 25.5% | 73.2% | 24.7% |
| Baseline B | all | 36.6% | 36.6% | - | 18.4% | 68.8% | 32.3% |
