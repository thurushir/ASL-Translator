# LSTM + CTC averaged over 3 runs

Runs: `results/step9_kaggle.json`, `results/step9_kaggle_seed1.json`, `results/step9_kaggle_seed2.json`. Held-out signer scores; lower CER is better.
Compare a change by its **mean** over seeds; a gain smaller than the CER range between seeds may be noise.

| Model | Signer | CER per run (step9_kaggle / step9_kaggle_seed1 / step9_kaggle_seed2) | CER mean | CER range | Word acc mean | Letter recall mean | CER (no J/Z) mean |
|---|---|---|---|---|---|---|---|
| LSTM+CTC | anna | 32.9% / 35.3% / 38.0% | **35.4%** | 32.9%-38.0% | 16.8% | 85.6% | 30.7% |
| LSTM+CTC | saaya | 9.2% / 8.1% / 8.2% | **8.5%** | 8.1%-9.2% | 70.3% | 93.7% | 7.9% |
| LSTM+CTC | thurushi | 23.0% / 26.1% / 22.8% | **24.0%** | 22.8%-26.1% | 31.3% | 77.9% | 25.5% |
| LSTM+CTC | all | 21.7% / 23.2% / 23.0% | **22.6%** | 21.7%-23.2% | 39.5% | 85.7% | 21.4% |
| Baseline B | anna | 42.0% | 42.0% | - | 7.9% | 65.0% | 38.5% |
| Baseline B | saaya | 39.9% | 39.9% | - | 21.8% | 68.2% | 33.7% |
| Baseline B | thurushi | 27.9% | 27.9% | - | 25.5% | 73.2% | 24.7% |
| Baseline B | all | 36.6% | 36.6% | - | 18.4% | 68.8% | 32.3% |
