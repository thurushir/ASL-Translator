# LSTM + CTC averaged over 3 runs

Runs: `results/step10_kaggle4.json`, `results/step10_kaggle4_seed1.json`, `results/step10_kaggle4_seed2.json`. Held-out signer scores; lower CER is better.
Compare a change by its **mean** over seeds; a gain smaller than the CER range between seeds may be noise.

| Model | Signer | CER per run (step10_kaggle4 / step10_kaggle4_seed1 / step10_kaggle4_seed2) | CER mean | CER range | Word acc mean | Letter recall mean | CER (no J/Z) mean |
|---|---|---|---|---|---|---|---|
| LSTM+CTC | anna | 28.9% / 29.1% / 30.2% | **29.4%** | 28.9%-30.2% | 21.4% | 87.6% | 27.3% |
| LSTM+CTC | saaya | 8.1% / 10.5% / 10.1% | **9.6%** | 8.1%-10.5% | 66.5% | 94.4% | 10.2% |
| LSTM+CTC | thurushi | 22.1% / 22.8% / 20.1% | **21.7%** | 20.1%-22.8% | 35.6% | 81.8% | 23.3% |
| LSTM+CTC | all | 19.7% / 20.8% / 20.1% | **20.2%** | 19.7%-20.8% | 41.1% | 87.9% | 20.3% |
| Baseline B | anna | 42.0% | 42.0% | - | 7.9% | 65.0% | 38.5% |
| Baseline B | saaya | 39.9% | 39.9% | - | 21.8% | 68.2% | 33.7% |
| Baseline B | thurushi | 27.9% | 27.9% | - | 25.5% | 73.2% | 24.7% |
| Baseline B | all | 36.6% | 36.6% | - | 18.4% | 68.8% | 32.3% |
