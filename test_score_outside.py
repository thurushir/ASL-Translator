"""
Tests for the outside-signer test (Step 11): collect_sequences.py --dir, word_list_outside.txt and score_outside.py,
with fake clips, a tiny untrained model and a tiny language model (no webcam, no real data needed).
Run: python test_score_outside.py
"""
import contextlib
import io
import json
import os
import tempfile
import numpy as np
import collect_sequences as C
import dataset as D
import lm as L
import model_ctc as MC
import score_outside as S


def check(name, got, want):
    print(f"{'ok  ' if got == want else 'FAIL'} {name}: got {got!r}, want {want!r}")
    return got == want


def write_clip(root, word, signer, n=0, frames=20, seed=0):
    rng = np.random.default_rng(seed)
    lm = rng.random((frames, 21, 3)).astype(np.float32)
    os.makedirs(os.path.join(root, word), exist_ok=True)
    np.savez_compressed(C.clip_path(word, signer, n, "npz", root), landmarks=lm,
                        timestamps=np.linspace(0, 1.5, frames), word=word, signer=signer, mirrored=True)


def refused(f):
    try:
        with contextlib.redirect_stderr(io.StringIO()):
            f()
        return False
    except SystemExit:
        return True


results = []

# --- the recorder: --dir keeps outside clips out of data_seq/ ---
a = C.parse_args(["--signer", "Maya", "--list", "word_list_outside.txt", "--takes", "1", "--dir", "data_outside"])
results.append(check("recorder: --dir and --takes 1 are read", (a.dir, a.takes), ("data_outside", 1)))
results.append(check("recorder: default folder is still data_seq", C.parse_args(["--signer", "x"]).dir, C.DIR))
results.append(check("recorder: a team member can't record into the outside folder",
                     refused(lambda: C.parse_args(["--signer", "Anna", "--dir", "data_outside"])), True))
results.append(check("recorder: a team member can still record into data_seq", C.parse_args(["--signer", "anna"]).dir, C.DIR))
with tempfile.TemporaryDirectory() as root:
    write_clip(root, "HELLO", "maya")
    results.append(check("recorder helpers look in the given folder", C.clip_numbers("HELLO", "maya", root), [0]))
    results.append(check("one take per word: HELLO done, next is YES",
                         C.first_unfinished(["HELLO", "YES"], "maya", 1, root), 1))

# --- the outside word list: fixed in advance, 25 known words + 25 new words ---
outside = C.load_word_list(S.OUTSIDE_WORDS)
ours = set(C.load_word_list("word_list.txt"))
known_half, new_half = [w for w in outside if w in ours], [w for w in outside if w not in ours]
results.append(check("outside list: 50 words, no repeats", (len(outside), len(set(outside))), (50, 50)))
results.append(check("outside list: 25 known words, 25 new", (len(known_half), len(new_half)), (25, 25)))
results.append(check("each half covers every letter A-Z",
                     (set("".join(known_half)) >= set(D.ALPHABET), set("".join(new_half)) >= set(D.ALPHABET)), (True, True)))
results.append(check("each half has J/Z words and double letters",
                     [any(("J" in w or "Z" in w) for w in h) and any(a == b for w in h for a, b in zip(w, w[1:]))
                      for h in (known_half, new_half)], [True, True]))
if os.path.isdir(os.path.join("data_kaggle", "clips")):  # only on a laptop with the Kaggle cache
    import kaggle_data as K
    phrases = {c.word for c in K.load_kaggle(log=lambda *_: None)}
    results.append(check("no new word is inside a Kaggle phrase we trained on",
                         [w for w in new_half if any(w in p for p in phrases)], []))

# --- our held-out-signer score on the same words (from the committed Step 10 runs) ---
if all(os.path.exists(os.path.join(S.RESULTS_DIR, f"{r}.json")) for r in S.HELDOUT_RUNS):
    ho = S.heldout_on_words(ours)
    results.append(check("held-out, all 55 words: reproduces Step 10 (20.2% greedy, 12.3% with the LM, 495 clips)",
                         (round(100 * ho["Greedy"]["cer_mean"], 1), round(100 * ho["Beam search + language model"]["cer_mean"], 1),
                          ho["Greedy"]["n"]), (20.2, 12.3, 495)))
    results.append(check("held-out, 25 known words: 9 clips per word (3 signers x 3 takes)",
                         S.heldout_on_words(set(known_half))["Greedy"]["n"], 225))
results.append(check("held-out: None when the Step 10 runs are missing", S.heldout_on_words({"HELLO"}, results_dir="nope"), None))

# --- checks before scoring ---
clip = lambda w, s: D.Clip(path="p", word=w, signer=s, labels=D.encode(w), features=np.zeros((3, 64)),
                           mask=np.ones(3, bool), timestamps=np.arange(3.0), fps=15.0)
results.append(check("ready when every clip is an outside signer on the list", S.check_clips([clip("HELLO", "maya")], outside), []))
results.append(check("no clips -> not ready", S.check_clips([], outside), ["no clips found"]))
results.append(check("a team member's clip in the outside folder -> not ready",
                     any("team" in p for p in S.check_clips([clip("HELLO", "saaya")], outside)), True))
results.append(check("a word not on the outside list -> not ready",
                     any("ROBOT" in p for p in S.check_clips([clip("ROBOT", "maya")], outside)), True))

# --- scores: mean and range over models; known vs new words; per signer ---
truths, signers = ["HELLO", "CAKE", "HELLO", "CAKE"], ["maya", "maya", "leo", "leo"]
perfect = {m: list(truths) for m in S.METHODS}
half = {m: ["HELLO", "CAKX", "HELLO", "CAKX"] for m in S.METHODS}  # one wrong letter in each CAKE
sc = S.summarize(truths, signers, {"HELLO"}, {"model_a": perfect, "model_b": half})
lm_m = "Beam search + language model"
results.append(check("groups: all, each signer, known, new", list(sc[lm_m]), ["all", "leo", "maya", "known words", "new words"]))
results.append(check("CER per model, then the mean", (sc[lm_m]["all"]["cer"], round(sc[lm_m]["all"]["cer_mean"], 4)),
                     ([0.0, 2 / 18], round(1 / 18, 4))))
results.append(check("range over models", (sc[lm_m]["all"]["cer_min"], round(sc[lm_m]["all"]["cer_max"], 4)), (0.0, round(2 / 18, 4))))
results.append(check("known words (HELLO) are all right", sc[lm_m]["known words"]["cer_mean"], 0.0))
results.append(check("new words (CAKE): 1 of 4 letters wrong in one model", sc[lm_m]["new words"]["cer"], [0.0, 0.25]))
results.append(check("words fully right: mean of 100% and 50%", sc[lm_m]["all"]["word_acc_mean"], 0.75))

# --- the whole run, with a tiny untrained model: writes results once, then refuses to score again ---
with tempfile.TemporaryDirectory() as tmp:
    clips_dir, out_dir = os.path.join(tmp, "outside"), os.path.join(tmp, "results")
    write_clip(clips_dir, "HELLO", "maya", seed=1)
    write_clip(clips_dir, "CAKE", "maya", seed=2)
    write_clip(clips_dir, "HELLO", "leo", seed=3)
    models = []
    for k in range(2):
        model = MC.make_model("lstm", MC.INPUT_SIZE, hidden=8, layers=1, dropout=0.0)
        path = os.path.join(tmp, f"m{k}.pt")
        MC.save_model(path, model, (np.zeros(MC.INPUT_SIZE - 1), np.ones(MC.INPUT_SIZE - 1)),
                      {"model": "lstm", "hidden": 8, "layers": 1, "dropout": 0.0, "fps": 15.0})
        models.append(path)
    lm_path = os.path.join(tmp, "lm.json")
    L.CharLM(order=3).fit(["HELLO", "CAKE", "BOOK"]).save(lm_path)
    os.makedirs(out_dir)
    for r in S.HELDOUT_RUNS:  # fake Step 10 runs: anna gets HELLO right, saaya gets it one letter wrong
        with open(os.path.join(out_dir, f"{r}.json"), "w") as f:
            json.dump({"predictions": [{"word": "HELLO", "signer": "anna", "greedy": "HELLO", "beam": "HELLO", "beam_lm": "HELLO"},
                                       {"word": "HELLO", "signer": "saaya", "greedy": "HELLX", "beam": "HELLX", "beam_lm": "HELLX"},
                                       {"word": "BOOK", "signer": "anna", "greedy": "B", "beam": "B", "beam_lm": "B"}]}, f)
    res = S.run(clips_dir, "t", models, lm_path, log=lambda *_: None, results_dir=out_dir)
    results.append(check("run: every clip scored by every model and method",
                         (res["n_clips"], len(res["predictions"][0]) - 4), (3, 2 * len(S.METHODS))))
    results.append(check("run: known and new words listed", (res["known_words"], res["new_words"]), (["HELLO"], ["CAKE"])))
    results.append(check("run: held-out score on the same known words (HELLO only: 1 of 10 letters wrong)",
                         (res["heldout_same_words"][lm_m]["n"], round(res["heldout_same_words"][lm_m]["cer_mean"], 6)), (2, 0.1)))
    results.append(check("run: the markdown shows the held-out comparison",
                         "Compared with our held-out signers" in open(os.path.join(out_dir, "t.md")).read(), True))
    results.append(check("run: writes the markdown and json", sorted(f for f in os.listdir(out_dir) if f.startswith("t.")),
                         ["t.json", "t.md"]))
    results.append(check("run: scored once, never overwritten",
                         refused(lambda: S.run(clips_dir, "t", models, lm_path, log=lambda *_: None, results_dir=out_dir)), True))
    write_clip(clips_dir, "HELLO", "thurushi", seed=4)
    results.append(check("run: refuses if a team member's clip is in the folder",
                         refused(lambda: S.run(clips_dir, "t2", models, lm_path, log=lambda *_: None, results_dir=out_dir)), True))
    results.append(check("run: refuses if a final model is missing",
                         refused(lambda: S.run(clips_dir, "t3", [os.path.join(tmp, "nope.pt")], lm_path,
                                               log=lambda *_: None, results_dir=out_dir)), True))

print("\nPASS: all score_outside tests passed" if all(results) else "\nFAIL: some score_outside tests failed")
