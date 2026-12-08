"""
Tests for the outside-signer test (Step 11): collect_sequences.py --dir, word_list_outside.txt and score_outside.py,
with fake clips, a tiny untrained model and a tiny language model (no webcam, no real data needed).
Run: python test_score_outside.py
"""
import contextlib
import io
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

# --- the outside word list: fixed in advance, 10 known + 5 new words ---
outside = C.load_word_list(S.OUTSIDE_WORDS)
ours = set(C.load_word_list("word_list.txt"))
results.append(check("outside list: 15 words, no repeats", (len(outside), len(set(outside))), (15, 15)))
results.append(check("outside list: 10 known words, 5 new", (sum(w in ours for w in outside), sum(w not in ours for w in outside)),
                     (10, 5)))

# --- checks before scoring ---
clip = lambda w, s: D.Clip(path="p", word=w, signer=s, labels=D.encode(w), features=np.zeros((3, 64)),
                           mask=np.ones(3, bool), timestamps=np.arange(3.0), fps=15.0)
results.append(check("ready when every clip is an outside signer on the list", S.check_clips([clip("HELLO", "maya")], outside), []))
results.append(check("no clips -> not ready", S.check_clips([], outside), ["no clips found"]))
results.append(check("a team member's clip in the outside folder -> not ready",
                     any("team" in p for p in S.check_clips([clip("HELLO", "saaya")], outside)), True))
results.append(check("a word not on the outside list -> not ready",
                     any("TAXI" in p for p in S.check_clips([clip("TAXI", "maya")], outside)), True))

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
    res = S.run(clips_dir, "t", models, lm_path, log=lambda *_: None, results_dir=out_dir)
    results.append(check("run: every clip scored by every model and method",
                         (res["n_clips"], len(res["predictions"][0]) - 4), (3, 2 * len(S.METHODS))))
    results.append(check("run: known and new words listed", (res["known_words"], res["new_words"]), (["HELLO"], ["CAKE"])))
    results.append(check("run: writes the markdown and json", sorted(os.listdir(out_dir)), ["t.json", "t.md"]))
    results.append(check("run: scored once, never overwritten",
                         refused(lambda: S.run(clips_dir, "t", models, lm_path, log=lambda *_: None, results_dir=out_dir)), True))
    write_clip(clips_dir, "HELLO", "thurushi", seed=4)
    results.append(check("run: refuses if a team member's clip is in the folder",
                         refused(lambda: S.run(clips_dir, "t2", models, lm_path, log=lambda *_: None, results_dir=out_dir)), True))
    results.append(check("run: refuses if a final model is missing",
                         refused(lambda: S.run(clips_dir, "t3", [os.path.join(tmp, "nope.pt")], lm_path,
                                               log=lambda *_: None, results_dir=out_dir)), True))

print("\nPASS: all score_outside tests passed" if all(results) else "\nFAIL: some score_outside tests failed")
