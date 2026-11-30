"""
Tests for lm_decode.py: beam search with the letter language model (Step 8). Hand-made model outputs and
a small made-up word list: no data, sign model or webcam needed.
Run: python test_lm_decode.py
"""
import numpy as np
import dataset as D
import decode as DEC
import lm as L
import lm_decode as LD


def check(name, got, want):
    ok = got == want
    print(f"{'ok  ' if ok else 'FAIL'} {name}: got {got!r}, want {want!r}")
    return ok


def frames(*rows):
    """Each row: {letter or '_' (blank): probability}; the rest is spread thinly. -> (T, 27) log-probs."""
    out = []
    for row in rows:
        p = np.full(D.NUM_CLASSES, 1e-4)
        for k, v in row.items():
            p[D.BLANK if k == "_" else D.ALPHABET.index(k) + 1] = v
        out.append(np.log(p / p.sum()))
    return np.array(out)


results = []
lm = L.CharLM(order=4).fit(["BOOK", "LOOK", "COOK", "BOOT", "LOVE", "MOVE", "DOVE", "QUIZ", "QUICK"])

# --- with the language model off, it is exactly the existing beam search ---
rng = np.random.default_rng(0)
lp = np.log(rng.dirichlet(np.ones(D.NUM_CLASSES), size=12))
plain = DEC.beam_search(lp, width=5)
mine = LD.lm_beam_search(lp, None, width=5)
results.append(check("no language model = decode.beam_search (same words)", [w for w, _ in mine], [w for w, _ in plain]))
results.append(check("no language model = decode.beam_search (same scores)",
                     bool(np.allclose([s for _, s in mine], [s for _, s in plain])), True))
results.append(check("weight 0 and bonus 0 = no language model",
                     [w for w, _ in LD.lm_beam_search(lp, lm, weight=0, bonus=0, width=5)], [w for w, _ in plain]))

# --- an unclear third O: the sign model slightly prefers BOOOK, the language model knows BOOK ---
booook = frames({"B": .9}, {"O": .9}, {"_": .9}, {"O": .9}, {"_": .75, "O": .2}, {"O": .75, "_": .2}, {"K": .9})
results.append(check("without the language model: BOOOK", LD.lm_beam_search(booook, None)[0][0], "BOOOK"))
results.append(check("with the language model: BOOK", LD.lm_beam_search(booook, lm, weight=1.0)[0][0], "BOOK"))

# --- clear evidence wins: an unusual spelling signed clearly is kept ---
qxiz = frames({"Q": .99}, {"X": .99}, {"I": .99}, {"Z": .99})
results.append(check("clearly signed QXIZ stays QXIZ at weight 0.5",
                     LD.lm_beam_search(qxiz, lm, weight=0.5)[0][0], "QXIZ"))

# --- the bonus counters the language model's dislike of long words ---
unsure = frames({"L": .9}, {"O": .9}, {"V": .5, "_": .5}, {"E": .9})
results.append(check("bonus 0 vs 3: a larger bonus never makes the word shorter",
                     len(LD.lm_beam_search(unsure, lm, weight=1.0, bonus=3.0)[0][0])
                     >= len(LD.lm_beam_search(unsure, lm, weight=1.0, bonus=0.0)[0][0]), True))

# --- pruning unlikely letters doesn't change clear cases ---
results.append(check("pruning keeps the same answer", LD.lm_beam_search(booook, lm, weight=1.0, prune=1e-3)[0][0], "BOOK"))

# --- settings for a held-out signer are chosen only from the OTHER signers' results ---
table = {(0.0, 0.0): {"anna": (30, 100), "saaya": (10, 100), "thurushi": (30, 100)},
         (0.5, 1.0): {"anna": (5, 100), "saaya": (12, 100), "thurushi": (25, 100)},   # best for anna only
         (1.0, 1.0): {"anna": (40, 100), "saaya": (8, 100), "thurushi": (20, 100)}}  # best on saaya + thurushi
results.append(check("anna's settings come from saaya and thurushi only", LD.choose_weights(table, "anna"), (1.0, 1.0)))
results.append(check("thurushi's settings come from anna and saaya only", LD.choose_weights(table, "thurushi"), (0.5, 1.0)))
tie = {(0.0, 0.0): {"a": (1, 10), "b": (1, 10)}, (0.5, 0.0): {"a": (1, 10), "b": (1, 10)}}
results.append(check("ties go to the smaller weight", LD.choose_weights(tie, "a"), (0.0, 0.0)))

# --- the grid of settings is fixed in the code, and includes 'off' ---
results.append(check("settings grid includes the language model switched off", (0.0, 0.0) in LD.GRID, True))

# --- Step 9: new vs seen words (for runs trained with --holdout-words) ---
truths = ["CAT", "DOG", "HELLO", "BOOK"]
preds = {"Greedy": ["CAT", "DG", "HELO", "BOOK"], "Beam search + language model": ["CAT", "DOG", "HELLO", "BOK"]}
split = LD.new_word_scores(truths, preds, held_words=["CAT", "DOG"])
results.append(check("new words are the held-out ones", split["Greedy"]["new words"]["n"], 2))
results.append(check("seen words are the rest", split["Greedy"]["seen words"]["n"], 2))
results.append(check("greedy: new-word CER = 1 edit / 6 letters", round(split["Greedy"]["new words"]["cer"], 4), round(1 / 6, 4)))
results.append(check("greedy: seen-word CER = 1 edit / 9 letters", round(split["Greedy"]["seen words"]["cer"], 4), round(1 / 9, 4)))
results.append(check("language model: new words all right", split["Beam search + language model"]["new words"]["word_acc"], 1.0))
results.append(check("held-out words are matched case-insensitively", LD.new_word_scores(["CAT"], {"G": ["CAT"]}, ["cat"])["G"]["new words"]["n"], 1))
results.append(check("no held-out words: no split", LD.new_word_scores(truths, preds, held_words=[]), {}))

print("\nPASS: all lm_decode tests passed" if all(results) else "\nFAIL: some lm_decode tests failed")
