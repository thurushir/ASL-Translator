"""
One table for the whole project (Step 9): every step's result on our held-out signers, read straight from the
results/*.json files so the numbers can't drift from the runs that made them.

Every row is a held-out-signer score (the model never trained on that person), averaged over the runs listed.
New-word CER comes from separate runs trained without CAT, DOG, MILK, WATER, BOX, LOVE, GOOD, ZERO.
If any listed result file is missing, it stops and names it (rerun that step, or fix the file name).

  python summary.py   -> results/SUMMARY.md
Tests: python test_summary.py
"""
import json
import os
import numpy as np

RESULTS_DIR = "./results"
LM = "Beam search + language model"
WORD = "+ word step (without our 55 words)"
SEEDS = lambda name: [name, f"{name}_seed1", f"{name}_seed2"]
TRAIN_NEW = ("new_words", "held_out_signer_new_words", "cer")

WORD_ALL = "+ word step (all English words)"
NOK = ["step5_speed", "step9_speed_seed1", "step9_speed_seed2"]  # no Kaggle; seed 0 is Saaya's committed run (identical here)
CER, ACC = ("scores", "all", "cer"), ("scores", "all", "word_acc")
lm_path = lambda m, k: ("scores", m, "all", k)

ROWS = [  # the progression, each step adding one thing to the one before
    {"label": "Static model + tuned timing rule (baseline B)", "step": "3", "files": ["baseline"],
     "cer": ("methods", "B", "all", "cer"), "acc": ("methods", "B", "all", "word_acc"), "new": None},
    {"label": "LSTM + CTC", "step": "4", "files": SEEDS("lstm_ctc"), "cer": CER, "acc": ACC,
     "new": {"files": ["lstm_ctc_new_words"], "path": TRAIN_NEW}},
    {"label": "+ speed augmentation", "step": "5", "files": NOK, "cer": CER, "acc": ACC,
     "new": {"files": SEEDS("step6_speed_new_words"), "path": TRAIN_NEW}},
    {"label": "+ Kaggle pretraining (2 files)", "step": "7, 9", "files": SEEDS("step9_kaggle"), "cer": CER, "acc": ACC,
     "new": {"files": SEEDS("step9_kaggle_new_words"), "path": TRAIN_NEW}},
    {"label": "+ letter language model in beam search", "step": "8, 9", "files": SEEDS("step9_lm_kaggle"),
     "cer": lm_path(LM, "cer"), "acc": lm_path(LM, "word_acc"),
     "new": {"files": SEEDS("step9_lm_kaggle_new_words"), "path": ("new_words", LM, "new words", "cer")}},
    {"label": "+ word-frequency step, full English list (flattered: it contains our 55 words)", "step": "9",
     "files": SEEDS("step9_wordlm_kaggle"), "cer": lm_path(WORD_ALL, "cer"), "acc": lm_path(WORD_ALL, "word_acc"), "new": None},
    {"label": "+ word-frequency step, our 55 words removed from the list (fair)", "step": "9",
     "files": SEEDS("step9_wordlm_kaggle"), "cer": lm_path(WORD, "cer"), "acc": lm_path(WORD, "word_acc"), "new": None},
]

KAGGLE_ROWS = [  # same decoding with and without Kaggle pretraining, all on one laptop
    {"label": "Greedy, no Kaggle", "step": "9", "files": NOK, "cer": CER, "acc": ACC,
     "new": {"files": SEEDS("step6_speed_new_words"), "path": TRAIN_NEW}},
    {"label": "Greedy, with Kaggle", "step": "9", "files": SEEDS("step9_kaggle"), "cer": CER, "acc": ACC,
     "new": {"files": SEEDS("step9_kaggle_new_words"), "path": TRAIN_NEW}},
    {"label": "Beam + language model, no Kaggle", "step": "9", "files": ["step9_lm_step5"] + SEEDS("step9_lm_speed")[1:],
     "cer": lm_path(LM, "cer"), "acc": lm_path(LM, "word_acc"), "new": None},
    {"label": "Beam + language model, with Kaggle", "step": "9", "files": SEEDS("step9_lm_kaggle"),
     "cer": lm_path(LM, "cer"), "acc": lm_path(LM, "word_acc"), "new": None},
]


def get(d, path):
    for k in path:
        d = d[k]
    return d


def _load(name, root):
    path = os.path.join(root, f"{name}.json")
    if not os.path.exists(path):
        raise SystemExit(f"summary.py: missing {path} (run that step first, or fix the name in ROWS)")
    with open(path) as f:
        return json.load(f)


def row_values(row, root=RESULTS_DIR):
    runs = [_load(n, root) for n in row["files"]]
    cers = [get(r, row["cer"]) for r in runs]
    new = None
    if row.get("new"):
        new = float(np.mean([get(_load(n, root), row["new"]["path"]) for n in row["new"]["files"]]))
    return {"cer": float(np.mean(cers)), "cer_min": min(cers), "cer_max": max(cers), "runs": len(runs),
            "acc": float(np.mean([get(r, row["acc"]) for r in runs])), "new": new}


def build_table(rows, root=RESULTS_DIR):
    pct = lambda x: f"{100 * x:.1f}%"
    L = ["| Step | System | CER (range over runs) | Words fully right | New-word CER | Runs |", "|---|---|---|---|---|---|"]
    for row in rows:
        v = row_values(row, root)
        rng = f" ({100 * v['cer_min']:.1f}–{pct(v['cer_max'])})" if v["runs"] > 1 else ""
        L.append(f"| {row['step']} | {row['label']} | {pct(v['cer'])}{rng} | {pct(v['acc'])} "
                 f"| {pct(v['new']) if v['new'] is not None else '–'} | {v['runs']} |")
    return "\n".join(L)


def main():
    text = ["# SignSense: results summary", "",
            "Every number is on our **held-out signers** (the model never trained on that person; 495 clips, 3 folds), "
            "generated by `python summary.py` from the result files in `results/`. CER = character error rate "
            "(lower is better). New-word CER: separate runs trained without 8 of the 55 words "
            "(CAT, DOG, MILK, WATER, BOX, LOVE, GOOD, ZERO), scored on those words only.", "",
            build_table(ROWS), "",
            "- Each row adds one thing to the row above. Rows from step 5 on are 3 runs (seeds 0–2) on Thurushi's laptop, "
            "which reproduces Saaya's runs exactly; Anna's laptop gives numbers a point or two different.",
            "- The language model never contains our 55 words. The word-frequency step is shown both ways: its list "
            "contains our 55 words (they are common English words, so this flatters it), and without them, where the "
            "fair weight choice is 0, i.e. it changes nothing.",
            "- Language-model settings and the word weight are chosen for each held-out signer using only the other two.",
            "", "## Does Kaggle pretraining help? (same decoding, same laptop, 3 runs each)", "",
            build_table(KAGGLE_ROWS), "",
            "- Greedy: 22.6% vs 23.5%, but Kaggle is worse on seed 0 (21.7% vs 20.7%), so by our rule (win on every run or "
            "by more than the spread) it is not a clear gain. New words: 31.9% vs 32.1%, no difference.",
            "- With the language model: Kaggle is better on every run, but only slightly (see the CER ranges).", ""]
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "SUMMARY.md"), "w") as f:
        f.write("\n".join(text))
    print("\n".join(text))


if __name__ == "__main__":
    main()
