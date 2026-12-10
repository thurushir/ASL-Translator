# Temporal (continuous fingerspelling) work — `temporalwip` branch

The `main` branch stays as the static-letter version. This branch moves toward recognizing continuous fingerspelling.

## Step 1: setup (done)

| File | What it does |
|---|---|
| `features.py` | **The only place features are computed.** `frame_features()` gives 64 numbers for one frame; `sequence_features()` does the same for a whole clip. |
| `check_features.py` | Confirms `features.py` matches the original feature code. |
| `hand_utils.py` | `init_hands()` now actually uses its settings; `start_video()` can pass key presses to a script. |
| `train_model.py` | Also saves `baseline_results.json` (the static model's accuracy, our reference). |
| `collect_sequences.py` | Records clips of fingerspelled words as per-frame landmarks to `data_seq/<WORD>/<signer>_<n>.npz`. |
| `check_sequences.py` | Summarizes recorded clips and flags bad ones. |
| `transcript.py` | Turns per-frame predictions into text that stays on screen (rules are at the top of the file). |
| `test_transcript.py` | Tests the transcript rules without a webcam. |

### Clip format (`.npz`)
- `landmarks`: (frames, 21, 3) raw x, y, z; rows are NaN when no hand was found
- `timestamps`: seconds since the clip started
- `word`, `signer`: labels; `mirrored`: True (frames are mirrored like the live view)

Raw landmarks are saved (not features) so the feature design can change later without re-recording.

### Live controls (`predict_live.py`)
Hold a letter steadily to add it. Relax your hand briefly before repeating a letter (the LL in HELLO).
Drop your hand for 1s for a space. Keys: `space` = space, `backspace` = delete, `c` = clear, `q` = quit.

## How to verify
```bash
python check_features.py        # PASS: features match
python test_transcript.py       # PASS: all transcript tests passed
python process_data.py && python train_model.py   # ~92-93% accuracy, writes baseline_results.json
python collect_sequences.py --signer yourname --word HELLO   # r = start/stop, q = quit
python check_sequences.py
python predict_live.py
```

## Step 2: recording the dataset

New: `word_list.txt` (55 words; every letter 5+ times, J/Z, 16 double-letter words),
session mode in `collect_sequences.py`, per-signer and letter coverage in `check_sequences.py`.
`predict_live.py` no longer needs `data.pickle` (just `model.pickle`).

### How to record (each person)
```bash
git pull
python collect_sequences.py --signer yourname --list word_list.txt
```
- Keys: `r` record/stop, `n` next word, `b` previous word, `d` delete your last take, `q` quit.
- Target: 3 takes per word (~165 clips, ~20 min). Quit anytime; it resumes at your first unfinished word.
- Use the same `--signer` name every time (lowercase, e.g. `thurushi`).

### Tips
- Start and end each clip with your hand in view and relaxed.
- Sign at natural speed; do double letters the way you normally would (bounce or slide).
- Keep your whole hand in frame, about arm's length from the camera.
- Vary room, lighting and distance a little across sittings.
- Messed up a take? Press `d` and redo it.

### After each sitting
```bash
python check_sequences.py --list word_list.txt
```
Re-record any flagged clips, then copy your clips into the shared `data_seq/` folder.
File names include the signer, so everyone's clips can live in the same folders.
Old test clips named `<n>.npz` show up as signer `unknown`; delete them.

## Step 3: measuring (done)

All three signers' clips are recorded: 495 clips (anna, saaya, thurushi × 55 words × 3 takes).
They live in the shared Drive folder, not in git. Copy them into `data_seq/` (merge, don't replace).

| File | What it does |
|---|---|
| `dataset.py` | **Every model reads clips through this.** `load_clips()` gives per-frame features (T, 64), a hand mask, letter labels (A=1 … Z=26, 0 = CTC blank), signer and fps. `signer_splits()` gives 3 folds: train on two signers, test on the third. |
| `metrics.py` | **Every model is scored with this.** CER, word accuracy, letter recall, letter alignment (which letter turned into which) and per-letter reports. Arguments are always (truth, prediction). |
| `eval_baseline.py` | Scores the static model on the clips three ways (A/B/C below) and writes `results/baseline.md` and `results/baseline.json`. |
| `test_dataset.py`, `test_metrics.py`, `test_eval_baseline.py` | Tests for the above (no webcam or real data needed). |

### How to verify
```bash
python test_dataset.py          # PASS: all dataset tests passed
python test_metrics.py          # PASS: all metrics tests passed
python test_eval_baseline.py    # PASS: all eval_baseline tests passed
python dataset.py               # 495 clips, 3 folds of 330 train / 165 test
python eval_baseline.py         # ~10s, rewrites results/ (numbers should match exactly)
```

### Rules for fair comparison
- Always test on a signer the model did not train on (`signer_splits()`). Never split clips at random.
- Pick any settings (hyperparameters, thresholds) using the training signers only.
- Report words with J or Z separately; the static model can never produce those letters.
- The static model was trained on thurushi's hands, so her baseline rows are not an unseen signer.

### Baseline results (full tables in `results/baseline.md`)

| Method | CER | Word acc | Letter recall |
|---|---|---|---|
| A. As-is: the live app's rules (hold 8 frames at ≥ 50%) | 63.5% | 2.4% | 36.6% |
| **B. Tuned timing: hold/release in seconds, picked on 2 signers, tested on the 3rd** | **36.6%** | **18.4%** | 68.8% |
| C. Recognition only: merge repeated per-frame letters, no hold rule | 272.7% | 0.4% | 84.9% |

**B is the number to beat** (CER 36.6%, word accuracy 18.4%, all three held-out folds together).

What the baseline shows:
- **Timing, not recognition, is the main problem.** Somewhere in the clip the model sees 85% of the letters (C), but the best hand-tuned timing rule keeps only 69% (B).
- **J and Z: 0%.** J is read as I and Z as L or X (their starting hand shapes).
- **Double letters get merged** (BOOK → BOK, HELLO → HELO). Most "dropped" letters are the second O, E or L.
- **S is the worst static letter, for different reasons per signer.** thurushi and anna: mostly dropped or lost to timing (48% and 71% correct in C, 0% in B). saaya: read as M (shape problem). A thumb-position feature may help saaya's case later; timing is the temporal model's job.
- **anna's relaxed hand at the start of clips reads as "B"** (BHI, BMY, BORY), and her W is often read as B.
- **Frame rates differ:** anna ~29 fps (avg 133 frames/clip), saaya ~15 fps (71), thurushi ~15 fps (41; she also signs ~1.7× faster).

## Step 4: first LSTM + CTC model (done, Anna)

| File | What it does |
|---|---|
| `dataset.py` | New `resample(clip, fps=15)`: nearest original frame on a 1/15 s grid (anna's ~29 fps clips -> 15). `load_clips()` is unchanged. |
| `model_ctc.py` | `clip_inputs()` (64 standardized features + hand-present flag = 65 per frame), `CTCModel` (2-layer bidirectional LSTM, 128 units, -> 27 log-probs), `greedy_decode()`. |
| `train_ctc.py` | Trains one model per held-out signer; early stopping on 15% of the training signers' clips; writes `results/<name>.md/.json` with baseline B's rows alongside. `--seed` = random seed, `--overfit 10` = loop check, `--holdout-words` = new-words check. |
| `compare_runs.py` | Averages several runs (e.g. 3 seeds) into one table: each run's CER, mean and range. Writes `results/<out>.md`. |
| `test_model_ctc.py`, `test_train_ctc.py`, `test_compare_runs.py` | Tests (no webcam or real data needed). `test_dataset.py` gained resampling tests. |

### How to verify
```bash
pip install -r requirements.txt   # now includes torch
python test_dataset.py            # PASS: all dataset tests passed
python test_model_ctc.py          # PASS: all model_ctc tests passed
python test_train_ctc.py          # PASS: all train_ctc tests passed
python test_compare_runs.py       # PASS: all compare_runs tests passed
python train_ctc.py --overfit 10  # under a minute: CER 0.0%, word accuracy 100.0%
python train_ctc.py                                  # ~20 min on CPU: all signers CER 25.3% (seed 0)
python train_ctc.py --seed 1 --name lstm_ctc_seed1   # all signers CER 27.8%
python train_ctc.py --seed 2 --name lstm_ctc_seed2   # all signers CER 30.7%
python compare_runs.py lstm_ctc lstm_ctc_seed1 lstm_ctc_seed2 --out lstm_ctc_3seeds   # mean 27.9%
python train_ctc.py --holdout-words CAT,DOG,MILK,WATER,BOX,LOVE,GOOD,ZERO --name lstm_ctc_new_words
```

### Results (held-out signer, all three folds; mean of three training runs, seeds 0-2)

Full table: `results/lstm_ctc_3seeds.md`. Per-letter tables for each run: `results/lstm_ctc.md`, `lstm_ctc_seed1.md`, `lstm_ctc_seed2.md`.

| Model | CER | Word acc | Letter recall | anna CER | saaya CER | thurushi CER |
|---|---|---|---|---|---|---|
| Baseline B | 36.6% | 18.4% | 68.8% | 42.0% | 39.9% | 27.9% |
| **LSTM + CTC, mean of 3 runs** | **27.9%** | **31.4%** | 79.7% | 32.1% | 14.2% | 37.5% |
| LSTM + CTC, range over runs | 25.3-30.7% | 29.3-35.4% | 77.1-81.7% | 29.5-36.9% | 10.1-17.0% | 36.0-38.3% |

- **Beats baseline B overall in every run**, by a lot for anna and saaya. thurushi is worse than her B row in every run (her B row was never an unseen signer); her letters are mostly *dropped*, consistent with her signing ~1.7x faster than the two training signers.
- **Runs vary:** overall CER spans 5.4 points across seeds, one signer up to 7.4 (anna). **Compare Step 5 changes by their 3-seed mean** (`compare_runs.py`); smaller gains may be noise.
- **Memorization gap:** CER 0.4-2.5% on the training signers vs 10-38% on the held-out one.
- **New-words check** (8 words never trained on; seed 0): held-out signer CER 27.9% on seen words vs 37.8% on new words; training signers 13.0% on new words vs ~1% on seen ones. The model partly memorizes whole words but still spells new ones (76-89% letter recall).
- **S fixed for anna and saaya** (B: 0% / 9.5% -> 90-100% in every run); thurushi's S 48-67% (B: 0%). **J and Z** 20-96% depending on signer and run (B: 0%), with no motion features yet; per-letter numbers swing between runs (15-45 instances per letter per signer).
- **anna's junk first letter** remains (about 40% of her words: 40% / 21% / 42% in the three runs, now usually F).

**Step 5 (Saaya), weeks 9-10 of the proposal (due 11/13), in order:** add `--save` and store every clip's prediction; finish the proposal's evaluation (CER by word length and signing speed, letter confusion matrix, inference time per clip); motion features (landmark velocities, wrist position and movement, as new columns); speed augmentation (thurushi); trim or augment the relaxed-hand lead-in (anna); LSTM vs Transformer on the same folds and seeds; more data (Kaggle or ChicagoFSWild; check a sample file's format early); recruit 3-5 outside signers now for week 11. The shared Step 5 handoff has the details.

### Original Step 4 brief

**Objective:** train a temporal model that beats baseline B on held-out signers.

**Why:** the static model guesses one frame at a time and relies on a hand-tuned rule to decide where letters start and end; that rule is where most errors come from. A temporal model reads the whole clip, can use motion (J, Z) and learns letter boundaries itself. CTC is what lets it train from (clip, word) pairs without frame-level labels.

**Setup**
1. `git pull` on `temporalwip`.
2. Copy `data_seq/` from Drive into the repo folder.
3. `pip install -r requirements.txt`.
4. Run the three tests above and `python eval_baseline.py`; confirm your numbers match.

**Tasks** (tests first: write the test, watch it fail, write the code, watch it pass)
1. Add `torch` to `requirements.txt`.
2. Resampling: resample each clip to one frame rate (e.g. 15 fps) using `clip.timestamps`, so anna's 29 fps clips look like everyone else's. Test: a 30 fps fake clip comes out with about half the frames.
3. `model_ctc.py`: 2-layer bidirectional LSTM → linear layer with `dataset.NUM_CLASSES` (27) outputs. Test: output shape for a fake batch.
4. Greedy decoder: most likely output per frame → merge repeats → drop blanks → `dataset.decode()`. Test: hand-made outputs decode to the expected word, including a double letter separated by a blank (L, blank, L → "LL").
5. `train_ctc.py`: for each fold in `signer_splits()`, train with CTC loss on the training clips and score the test signer with `metrics.score()`. First check: it can memorize ~10 clips almost perfectly (proves the training loop works).
6. Write `results/lstm_ctc.md` / `.json` with the same columns and per-letter tables as the baseline.

**Done when:** all three folds have CER, word accuracy and letter recall next to baseline B. Losing to the baseline on a first try is fine; the goal is a working pipeline.

**Watch for:** with only two training signers and 55 words, the model can memorize the words instead of learning letters. Compare training-signer scores with held-out scores.

## Step 5: experiments and evaluation (done, Saaya)

Full write-up in Saaya's *Step 5 Results*; numbers in `results/step5_*_3seeds.md` and `results/step5_*_eval.md`.

| File / option | What it does |
|---|---|
| `train_ctc.py --save` | Saves each fold's model to `models/<name>_<signer>.pt` (ignored by git); every run stores each clip's prediction. |
| `evaluate.py <name>` | CER by word length and signing speed, letter confusion matrix image, inference time, from saved predictions. |
| `--speed-aug` (`dataset.change_speed`) | Plays each training clip at a random 0.7x to 1.4x speed every epoch. **Best model.** |
| `--motion` (`motion.py`) | 14 motion features (wrist position and velocity, fingertip velocities). Worse; off by default. |
| `--model transformer` | Transformer encoder instead of the LSTM. Worse; LSTM kept. |

| Setup (held-out signer, mean of 3 runs) | CER | Word acc |
|---|---|---|
| Baseline B | 36.6% | 18.4% |
| LSTM | 27.2% | 30.1% |
| **LSTM + speed augmentation (best)** | **23.5%** | **35.0%** |
| LSTM + motion features | 31.4% | |
| Transformer + speed augmentation | 32.3% | |

Speed augmentation helped most on thurushi's fold (35.9% -> 27.9%), the fastest signer. About 2 ms per word, so real time is realistic.

## Step 6: final model, live app, better decoding (done, Thurushi)

| File / option | What it does |
|---|---|
| `train_ctc.py --final` | One model trained on **all three** signers (validation: 15% of each signer, for stopping only) -> `models/<name>_final.pt` + `results/<name>_final.json`. No held-out score: outside signers are its test. Refuses `--holdout-words` / `--overfit`. |
| `live_ctc.py` | `WordBuilder`: webcam frames -> word clips (a word ends after 1 s without a hand; no-hand frames before/after the hand are trimmed). `Recognizer`: clip -> resample -> inputs exactly as in training -> per-frame log-probs. `python live_ctc.py --replay <run>` replays every recorded clip through the live path. |
| `decode.py` | `beam_search` (CTC prefix beam search, width 10), `lexicon_decode` (most likely of a word list, exact CTC probability), `confidence`. `python decode.py --run <run>` compares greedy / beam / word list on held-out signers. |
| `predict_live_ctc.py` | The live app for the temporal model: word, confidence, next 2 guesses, optional closest practice word (`w`), on-screen guide (`h`). `predict_live.py` (static) unchanged. |
| `test_live_ctc.py`, `test_decode.py`, `test_predict_live_ctc.py` | New tests; `test_train_ctc.py` gained `--final` checks. |

### How to verify
```bash
python test_live_ctc.py; python test_decode.py; python test_predict_live_ctc.py; python test_train_ctc.py   # PASS each
python train_ctc.py --speed-aug --save --name step6_check   # seed 0: all signers CER 20.7% (= Saaya's), saves 3 fold models
python live_ctc.py --replay step6_check                     # 484/495 clips exactly the offline prediction (the 11 others: anna clips with no hand at the start/end, trimmed live)
python decode.py --run step6_check                          # greedy 20.7%, beam 20.8%, word list 3.0% CER
python train_ctc.py --final --speed-aug --name step6        # also --seed 1/2 with --name step6_seed1 / step6_seed2
python predict_live_ctc.py                                  # live, with models/step6_final.pt
```

### Results
- **Motion + speed augmentation, 3 runs:** 26.7% CER vs 23.5% without motion, so worse again. Final model: speed augmentation only
  (decision rule fixed in advance). `results/step6_motion_speed_3seeds.md`.
- **New-words check with speed augmentation, 3 runs:** held-out signer 22.9% CER on words seen in training vs **32.1% on new
  words** (Step 4: 27.9% vs 37.8%). Better, but the model still partly memorizes whole words. `results/step6_speed_new_words_3seeds.md`.
- **Decoding** (`results/step6_check_decoding.md`): beam search = greedy (20.8% vs 20.7%); it fixes some double letters and adds
  others. The 55-word list gives 3.0% CER, but only because every test word is on the list: it flatters the model and can't spell new words.
- **Final models:** `models/step6_final.pt`, `step6_seed1_final.pt`, `step6_seed2_final.pt` (validation CER 0.3% to 1.9%, same signers, not a fair score).
- **Live tests** (`results/live_test_thurushi.md`): live matches offline (about 29% CER on list words). Double letters, words not on the
  list (0 fully right), K/X, Q/P, I/J, fast signing; confidence can be confidently wrong on new words.

## Step 7: Kaggle data (done so far, Anna)

Google ASL Fingerspelling (Kaggle): https://www.kaggle.com/competitions/asl-fingerspelling/data. Download `train.csv` and
one or more `train_landmarks/<file_id>.parquet` (about 1,000 recordings each) into `data_kaggle/` (ignored by git). Used so
far: 2 files, `1019715464` and `1021040628`.

| File / option | What it does |
|---|---|
| `kaggle_data.py` | Converts Kaggle recordings into our `Clip` format. `python kaggle_data.py` prints a summary. Rules below. Caches converted clips (Step 10). |
| `train_ctc.py --pretrain-kaggle` | Each fold first trains on all Kaggle clips (stopping on 15% of the Kaggle signers), then fine-tunes on ours exactly as before. Feature scaling comes from our training clips only. Also works with `--final` and `--holdout-words`. |
| `train_ctc.py --kaggle-test` | One model on all our clips + 70% of the Kaggle signers, scored on the other 30% (signer split, fixed seed 0). `--no-kaggle-train`: same test, trained on our clips only. |
| `compare_runs.py` | Runs with no baseline rows (Kaggle test) are allowed. |
| `test_kaggle_data.py` | 26 tests with a fake parquet file (no download needed). `test_train_ctc.py` gained pretraining and Kaggle-test checks. |
| `requirements.txt` | Adds `pandas` and `pyarrow` (versions that keep `numpy<2`). |

**Conversion rules (fixed after the one-file feasibility check, before any training):** only phrases of letters and spaces
(about 11% of Kaggle); spaces dropped (the model has no space; the live app separates words by the hand dropping); the hand
seen in more frames is the signing hand, right hands mirrored to match our clips; y stretched by 3.16 = (16/9)², because
Kaggle was filmed on portrait phones (feature gap from our clips 1.90 -> 0.43, about the same as between our own signers);
frames assumed 30 fps (no timestamps; speed augmentation covers the error); recordings with fewer hand frames than the word
needs are dropped; signers named `kaggle_<participant_id>`. Two files give 213 usable recordings from 82 signers.

### How to verify
```bash
python test_kaggle_data.py; python test_train_ctc.py; python test_compare_runs.py   # PASS each
python kaggle_data.py                                      # 213 recordings, 82 signers, gap about 0.40 (with the 2 files)
python train_ctc.py --pretrain-kaggle --speed-aug --name step7_kaggle_2f            # also --seed 1/2 (_seed1/_seed2)
python train_ctc.py --kaggle-test --speed-aug --name step7_kt_2f                    # also --seed 1/2
python train_ctc.py --kaggle-test --no-kaggle-train --speed-aug --name step7_kt_ours_2f   # also --seed 1/2
python compare_runs.py step7_kaggle_2f step7_kaggle_2f_seed1 step7_kaggle_2f_seed2 --out step7_kaggle_2f_3seeds
```
About 30 minutes per pretraining run and 10 to 20 per Kaggle-test run on an M1 MacBook. Numbers can differ slightly
between laptops: compare runs made on the same laptop.

### Results (mean of 3 runs, seeds 0-2)
**Pretraining, held-out signer (our 3 folds).** Reference: LSTM + speed augmentation rerun on Anna's laptop, 23.8%
(`results/step7_speed_3seeds.md`; Saaya's laptop: 23.5%).

| Setup | CER per seed | CER mean | Word acc | Anna | Saaya | Thurushi |
|---|---|---|---|---|---|---|
| No Kaggle | 20.7 / 26.6 / 24.2% | 23.8% | 34.7% | 31.8% | 11.8% | 27.8% |
| Kaggle, 1 file (101 clips) | 24.0 / 25.1 / 23.4% | 24.1% | 34.7% | 34.3% | 11.6% | 26.5% |
| **Kaggle, 2 files (213 clips)** | **20.4 / 22.2 / 21.3%** | **21.3%** | **42.6%** | 37.2% | 7.6% | 19.1% |

- One file did not help; two files beat no-Kaggle on every seed, so it counts as a gain by our rule. Seed 0 is close
  (20.4% vs 20.7%), so the gain is real but modest.
- Saaya and Thurushi improve a lot; **Anna gets worse** (31.8% -> 37.2%), mostly from the junk first letter (her resting
  hand at the start read as a letter, usually F). Trimming or re-recording were considered and not done; it is a known limitation.

**New Kaggle signers (`--kaggle-test`, 2 files: 25 test signers / 60 recordings, never seen).**

| Trained on | CER | Letter recall | Word acc |
|---|---|---|---|
| Our clips only | 83.0% | 17.2% | 0% |
| **Our clips + 57 Kaggle signers** | **56.0%** | **49.4%** | 0% |

With 1 file (different split, 20 test signers) it was 82.9% vs 59.0%. Our 3 signers alone barely transfer to new people;
Kaggle signers cut errors by about a third. No phrase is fully right: Kaggle phrases are long names and addresses.
Files: `results/step7_*_3seeds.md` (`_2f` = two files).

### Not done yet (next step)
- New-words check with pretraining (`--holdout-words` + `--pretrain-kaggle`, against 32.1%). None of the 8 held-out
  words appear inside the 2 files' Kaggle phrases (recheck if files are added).
- More Kaggle files (two clearly helped more than one).
- Retrain the 3 final models with pretraining (`--final --pretrain-kaggle --speed-aug`, seeds 0-2).
- Outside signers (needs `collect_sequences.py --dir` and a scoring script), scored once at the end.

## Step 8: letter language model (done, Saaya)

Full write-up in Saaya's *Step 8 Results*; numbers in `results/step8_lm.md`.

| File | What it does |
|---|---|
| `lm.py` | `CharLM`: a 5-gram letter model (each letter predicted from the 4 before it, Witten-Bell smoothing), learned by counting letters in 234,400 English words (`/usr/share/dict/words` on a Mac) **with our 55 words left out**. `python lm.py build` -> `models/char_lm.json` (seconds; not in git). `python lm.py show` prints example scores. |
| `lm_decode.py` | `lm_beam_search(lp, lm, weight, bonus)`: the CTC prefix beam search plus `weight` × the language model's log-probability for each letter and `bonus` per letter (offsets its preference for short words). With no language model it is exactly `decode.beam_search`. `python lm_decode.py --model <run> --out <name>` scores greedy / beam / beam + language model on all 495 clips; (weight, bonus) comes from a fixed 36-pair grid, chosen for each held-out signer using only the other two. |
| `test_lm.py`, `test_lm_decode.py` | 29 checks, no data needed. |

**Result** (Step 5 speed-augmentation model, seed 0): greedy 20.7%, beam 20.8%, **beam + language model 16.5% CER**;
fully correct words 39.8% -> 56.4%. It mostly fixes Anna's junk first letter (FAPPLE -> APPLE) and doubled or dropped
letters (APPPLE, BIRTHAY), but slightly hurts 2–3 letter words (22.4% -> 23.7%; CAT -> FAT, HI -> I, MY -> MAY).

## Step 9: language model live, on the Kaggle model, word step, summary (done, Thurushi)

| File / option | What it does |
|---|---|
| `predict_live_ctc.py --lm` | The live app decodes with the letter language model (the setting best across all three of us, 1.5 / 3.0); the `l` key turns it on and off, and the Keys box shows its state. `--time`: no webcam, replays every recorded clip and reports milliseconds per word with and without it. |
| `wordlm.py` | Word-frequency step: re-ranks beam search + language model's top 10 words by + weight × the word's Zipf frequency (`wordfreq`; 0 for unknown words such as names, so they are never ruled out). `python wordlm.py --model <run> --lm-results <lm_decode results> --out <name>`: the weight is chosen for each held-out signer from a fixed grid using only the other two, with the full frequency list and **without our 55 words** in it. It first checks that with the step off it reproduces `lm_decode`'s answers exactly. |
| `lm_decode.py --holdout-words` | Adds new-word vs seen-word rows for sign models trained with `--holdout-words`. |
| `summary.py` | `results/SUMMARY.md`: the whole project in one table, read from the result files; stops and names any missing file. |
| `requirements.txt` | Adds `wordfreq` (keeps `numpy<2`). |
| `test_wordlm.py`, `test_summary.py` | New tests; `test_predict_live_ctc.py` and `test_lm_decode.py` gained checks. |

### How to verify
```bash
python test_predict_live_ctc.py; python test_wordlm.py; python test_lm_decode.py; python test_summary.py   # PASS each
python lm.py build                                         # models/char_lm.json (seconds)
python train_ctc.py --pretrain-kaggle --speed-aug --save --name step9_kaggle    # also --seed 1/2 (_seed1/_seed2)
python train_ctc.py --speed-aug --save --seed 1 --name step9_speed_seed1        # no Kaggle, same laptop (and seed 2)
python lm_decode.py --model step9_kaggle --out step9_lm_kaggle                  # language model on the Kaggle model
python wordlm.py --model step9_kaggle --lm-results step9_lm_kaggle --out step9_wordlm_kaggle
python train_ctc.py --pretrain-kaggle --speed-aug --save --holdout-words CAT,DOG,MILK,WATER,BOX,LOVE,GOOD,ZERO --name step9_kaggle_new_words
python lm_decode.py --model step9_kaggle_new_words --holdout-words CAT,DOG,MILK,WATER,BOX,LOVE,GOOD,ZERO --out step9_lm_kaggle_new_words
python summary.py                                          # results/SUMMARY.md
python predict_live_ctc.py --time                          # ms per word, no webcam
python predict_live_ctc.py --lm                            # live, l toggles the language model
```
Thurushi's laptop reproduces Saaya's runs exactly (no-Kaggle seeds 0–2: 20.7 / 25.7 / 24.1%).

### Results (all 3 runs per row, one laptop; full table in `results/SUMMARY.md`)
| System (held-out signer) | CER | Words fully right | New-word CER |
|---|---|---|---|
| + speed augmentation (Step 5) | 23.5% | 35.0% | 32.1% |
| + Kaggle pretraining | 22.6% | 39.5% | 31.9% |
| + letter language model | **18.9%** | **55.5%** | **23.0%** |
| + word-frequency step, full English list (flattered) | 16.8% | 64.7% | – |
| + word-frequency step, our 55 words removed (fair) | 18.9% (weight 0 chosen) | 55.5% | – |

- **Kaggle pretraining (2 files) is not a clear gain on this laptop.** Greedy 22.6% vs 23.5%, but worse on seed 0
  (21.7% vs 20.7%); new words 31.9% vs 32.1%. With the language model it is better on every run, but only by about
  0.4 points (18.9% vs 19.3%). Anna's Step 7 gain (21.3% vs 23.8%) was on her laptop; more Kaggle files may be needed.
- **The letter language model is the big gain, and it carries over:** about 4 points on both sign models, and on words
  the sign model never trained on 31.9% -> 23.0% (the language model never contains any of our 55 words).
- **The word-frequency step only helps common words.** With the full list it fixes most words the letter model broke
  (YESS -> YES, MAY -> MY, PHI -> HI, CALT -> CAT; not FAT or I, which are as common or more common). With our 55 words
  removed, the fair weight choice is 0 for every signer and every run: it can't help a word it doesn't know. Real
  fingerspelling is mostly names and rare words (like the Kaggle phrases), so the letter model is the part that matters.
- **Live speed:** about 8 ms per word with the language model (median of 495 replayed words; max 32 ms), so the 1 s pause
  dominates. Plain beam search is slower (about 70 ms) because it tries all 27 outputs every frame.
- Not done: final models with Kaggle (cancelled: Kaggle is not a clear gain here), the live check of `--lm` (Thurushi),
  the word step on unseen Kaggle signers' names, outside signers.

## Step 10: settling Kaggle, final models, live app defaults (done, Anna)

**Clip cache.** Each Kaggle `.parquet` is about 1.5 GB, but its usable clips are about 5 MB. `kaggle_data.load_kaggle()`
now saves each file's converted clips to `data_kaggle/clips/<file_id>.npz` the first time it reads the file, and reads
the cache after that. So: download one file, run `python kaggle_data.py`, then the `.parquet` can be deleted. A cache made
under different conversion rules is never used (it is rebuilt, or loading stops if the `.parquet` is gone). Checked on
the 2 real files: identical clips, every field. Tests: 8 more in `test_kaggle_data.py`.

**Plan, fixed before any runs** (`results/` will hold `step10_*`):
- Files: the next 2 after ours in sorted file-id order: `1098899348`, `1099408314` (4 files in total; first planned as 5, cut to 4 for download time before any Kaggle runs).
- No Kaggle, seeds 0-2: `train_ctc.py --speed-aug --save --name step10_nokaggle` (`_seed1`, `_seed2`). Kaggle, 4 files,
  seeds 0-2: `--pretrain-kaggle --speed-aug --save --name step10_kaggle4`. All on Anna's laptop. Then `lm_decode.py` on each.
- Decision: main measure is beam search + language model CER, all held-out signers, mean of 3 seeds. Kaggle goes in
  the final models only if it wins on every seed or by more than the no-Kaggle spread; otherwise no Kaggle.

**Result (`results/step10_kaggle_decision.md`): Kaggle with 4 files wins on every seed.** Beam search + language model:
**12.3% CER** (12.0 / 13.3 / 11.7%) vs 19.2% without Kaggle (15.7 / 21.7 / 20.2%); words fully right 65.5% vs 53.3%.
Greedy: 20.2% vs 23.8%, also better on every seed and with a much smaller spread. Every signer improves, Anna included
(24.9% -> 16.4% with the language model). By the fixed rule, the final models use Kaggle pretraining with these 4 files.
The no-Kaggle runs reproduce Anna's earlier runs exactly (20.8 / 26.6 / 24.2%). Note: plain beam search without the language
model is slightly worse than greedy on the Kaggle models (about 22% vs 20%); the language model is what turns the Kaggle
model's extra candidates into a gain, so the app should always use the two together.

**Final models:** `python train_ctc.py --final --pretrain-kaggle --speed-aug --name step10` (also `--seed 1 --name step10_seed1`,
`--seed 2 --name step10_seed2`) -> `models/step10_final.pt`, `step10_seed1_final.pt`, `step10_seed2_final.pt` (Kaggle 427 clips /
90 signers, then all three of us; 10 to 18 min each; validation CER 1.3% to 1.4%, same signers, not a fair score).

**Live app (`predict_live_ctc.py`) now defaults to the best system:** `models/step10_final.pt` with the letter language model
on (`--no-lm` starts with it off, `l` toggles, the old `--lm` flag still works). Its setting is now weight 1.5, bonus 1.5:
the lowest CER over all three of us on the 3 Kaggle runs (11.8%; Step 8's 1.5 / 3.0 gives 12.3% there, no language
model 22.4%; the top settings are within half a point). Fixed before any outside-signer test. `--time`: about 9 ms per word
with the language model (median; plain beam search is slower here, about 60 ms, because the language-model search skips
unlikely letters). For an honest live test of yourself: `--model models/step10_kaggle4_<yourname>.pt`.

### How to verify (Step 10)
```bash
python test_kaggle_data.py; python test_predict_live_ctc.py     # PASS (cache tests; live-app defaults)
python kaggle_data.py                                           # 4 files from cache: 427 clips, 90 signers
cat results/step10_kaggle_decision.md                           # the decision table
python predict_live_ctc.py --time                               # ms per word with step10_final.pt
python predict_live_ctc.py                                      # live: step10_final.pt + language model
```

## Step 11: outside signers (done: 18.3% CER on 3 new people)

| File / option | What it does |
|---|---|
| `collect_sequences.py --dir data_outside` | Saves clips in another folder (default still `data_seq/`). Refuses a team member's name outside `data_seq/`. |
| `word_list_outside.txt` | The 50 test words, fixed before any recording and chosen by letters and length only, never by a score: 25 known words from our list and 25 new words (not in our list and not inside any of the 425 Kaggle phrases we trained on). Each half covers A-Z and has J/Z, Q, X and double letters; mean length 4.5 vs 4.8 letters. |
| `score_outside.py` | `--check`: lists what's recorded, scores nothing. Without it: decodes every clip with the 3 final models (greedy, beam, beam + language model at 1.5 / 1.5) and writes `results/step11_outside.md/.json`: mean and range over the models, per person, known vs new words. Refuses to overwrite, so it's scored once. Next to it, our own held-out-signer score on the same known words, from the saved Step 10 predictions (`step10_lm_kaggle4*`): 12.1% with the language model on the 25 known words, vs 12.3% on all 55. |
| `test_score_outside.py` | 32 tests (fake clips, a tiny model; checks the word list's letter coverage, the Kaggle overlap where the cache exists, and that the held-out comparison reproduces Step 10's 12.3%). |

One clip per word (`--takes 1`) instead of our 3 keeps each session to about 15 minutes:
```bash
python collect_sequences.py --signer <name> --list word_list_outside.txt --takes 1 --dir data_outside
python score_outside.py --check     # who and what is recorded
python score_outside.py             # once, after everyone: results/step11_outside.md
```
`data_outside/` is ignored by git. Full instructions: the shared "SignSense: Outside-signer test" doc.

### Result (Step 11)
Three people outside the team (Emily, May, Riya), 50 words each, one clip per word: 150 clips, scored once with the
3 final models (`results/step11_outside_all.md/.json`). Mean over the 3 models, range in brackets.

| Decoding | CER, all 50 words | Words fully right | Known words (25) | New words (25) |
|---|---|---|---|---|
| Greedy | 27.4% (25.9-29.8) | 23.8% | 25.1% | 29.5% |
| Beam search | 28.7% (26.6-32.2) | 22.2% | 26.7% | 30.5% |
| **Beam search + language model** | **18.3% (16.0-20.9)** | **45.3%** | **17.0%** | **19.6%** |

- **New people:** 17.0% on the 25 known words vs **12.1%** for our held-out signers on the same words (Step 10 saved
  predictions, 3 runs): about 5 points worse for people who never trained the model and had never fingerspelled these words.
- **New words barely hurt:** 19.6% vs 17.0%, so the model isn't memorizing our 55 words.
- **The language model is still the biggest gain:** 27.4% greedy -> 18.3%.
- **By person:** Riya 16.1%, May 16.2%, Emily 22.6%.
- **Common mistakes (with the language model):** S, Z, M and J missed most (33-40% of the time), then R; M read as S
  and U as R (similar handshapes); an extra A at the start in 45 of 450 decodings (the hand coming up). Never right on any
  person or model: BREAD and ZEBRA (both lose the R), DOOR, NO, SEVEN. Right every time: HAPPY.
- **Caveats:** 3 people, one clip per word, and about +-2.5 points between the 3 models.
- **Order of events:** a first score on Emily alone (`results/step11_outside.md/.json`) was run by accident before May
  and Riya were added. Nothing was changed after it; the full set was scored once under a new name, and Emily's 50
  clips came out identical in both runs. Both files are committed.

## Live app: spelling so far (`p`)

The app used to show a word only once it was finished, because the model is bidirectional (each frame's guess
uses the frames after it). The `p` key (or `--so-far`) adds a "So far:" line while you sign: every 0.25 s the
same model reads the frames so far and shows its greedy spelling, with the newest letter large: the letter it
thinks you're signing now. That letter can still change, since the model hasn't seen what follows it. The word
in the text bar is still decided from the whole word, as before, so results and scores are unchanged.

| File | What changed |
|---|---|
| `live_ctc.py` | `WordBuilder.partial()`: the word so far as a clip, without ending it (`finish()` now uses it). |
| `predict_live_ctc.py` | `LiveSession.show_so_far` / `so_far` / `current_letter` / `toggle_so_far()`, key `p`, `--so-far`, the "So far" line, the guide and the Keys box. Off by default. |
| `test_live_ctc.py`, `test_predict_live_ctc.py` | +4 and +13 checks: same clip as `finish()`, updates every 0.25 s and not every frame, cleared when the word ends, the final word unchanged. |

About 4 to 5 ms per update with `step10_kaggle4_anna.pt` (replaying recorded clips: BIRTHDAY grows F, FI, FIR ... ;
the leading F is the model's, the offline results show it too).
```bash
python test_live_ctc.py; python test_predict_live_ctc.py   # PASS
python predict_live_ctc.py --so-far                        # live, spelling so far on (p toggles)
```

## Decisions carried forward
- **Baseline is frozen.** Do not tune the static model; B is the reference.
- **Best model:** LSTM + speed augmentation + Kaggle pretraining (4 files), decoded with beam search + letter language model. Motion features and the Transformer stay in the code, off, as measured negative results.
- **Every setting is fixed before it is tested**, chosen with validation data from the training signers, never with a held-out or outside signer's scores. Judge changes on 3 runs.
- **Kaggle pretraining is in (Step 10):** with 4 files it wins on every seed, 12.3% vs 19.2% CER with the language model (greedy 20.2% vs 23.8%), on one laptop. With 2 files it was borderline; more Kaggle data was the difference. Final models: `models/step10*_final.pt`.
- **Best decoding: beam search + letter language model** (Step 8). The word-frequency step is reported both ways (with and without our 55 words); without them it changes nothing.
- **Outside signers are scored once**, on the final models, after everything else. Done (Step 11): 18.3% CER, 45.3% of words fully right on 3 new people (17.0% known words vs our 12.1%; 19.6% new words).
- **Word-list decoding is reported next to plain decoding, never instead of it.**
- Words with J or Z are reported separately. Never commit `data_seq/`, outside clips, `data/`, `model.pickle` or `models/`; do commit `results/`.
- **Reports are written by the team.** AI-generated code is fine but must be disclosed.
