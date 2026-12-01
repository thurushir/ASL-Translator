# Step 10: does Kaggle pretraining help? (decision run)

All 6 runs on Anna's laptop, LSTM + speed augmentation, held-out signer, seeds 0-2. Plan and rule fixed in `docs/TEMPORAL.md` before any run: main measure = beam search + letter language model CER (how the app is used); Kaggle goes in the final models only if it wins on every seed or by more than the no-Kaggle spread. Kaggle files: 1019715464, 1021040628, 1098899348, 1099408314.

| Setup | Beam + LM CER per seed | **Beam + LM CER mean** | Word acc (beam + LM) | Greedy CER per seed | Greedy CER mean | Word acc (greedy) |
|---|---|---|---|---|---|---|
| No Kaggle | 15.7% / 21.7% / 20.2% | **19.2%** | 53.3% | 20.8% / 26.6% / 24.2% | 23.8% | 34.9% |
| Kaggle, 4 files (427 clips, 90 signers) | 12.0% / 13.3% / 11.7% | **12.3%** | 65.5% | 19.7% / 20.8% / 20.1% | 20.2% | 41.1% |

Beam + language model CER by held-out signer (mean of 3 seeds):

| Setup | anna | saaya | thurushi |
|---|---|---|---|
| No Kaggle | 24.9% | 7.2% | 25.4% |
| Kaggle, 4 files (427 clips, 90 signers) | 16.4% | 4.3% | 16.3% |

**Decision: Kaggle wins on every seed** with the language model (yes) and greedy (yes). By the rule fixed in advance, the final models use Kaggle pretraining with these 4 files.

Checks: the no-Kaggle greedy runs reproduce Anna's earlier runs exactly (20.8% / 26.6% / 24.2%), and their beam + language model mean matches Thurushi's Step 9 no-Kaggle number (19.2% vs 19.3%). Files: `results/step10_{nokaggle,kaggle4}*` and `results/step10_lm_*`.
