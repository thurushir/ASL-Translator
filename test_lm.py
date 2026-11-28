"""
Tests for lm.py, the character language model (Step 8). Uses small made-up word lists: no data, model or webcam.
Run: python test_lm.py
"""
import math
import os
import tempfile
import numpy as np
import lm as L


def check(name, got, want):
    ok = got == want
    print(f"{'ok  ' if ok else 'FAIL'} {name}: got {got!r}, want {want!r}")
    return ok


results = []

# --- cleaning a word list ---
words = L.clean_words(["book", "Book", "BOOK", "o'clock", "zoo", "", "  cat \n", "e-mail", "Moon"], exclude={"MOON"})
results.append(check("upper case, letters only, no duplicates, excluded words removed", words, ["BOOK", "CAT", "ZOO"]))

corpus = ["BOOK", "LOOK", "COOK", "BOOT", "LOVE", "QUIZ", "QUEEN", "QUICK", "MOVE", "DOVE", "COVE"]
lm = L.CharLM(order=4).fit(corpus)

# --- every next-letter distribution is a proper probability distribution ---
for ctx in ["", "BO", "Q", "XYZ", "LOVE"]:
    p = np.exp(lm.next_logprobs(ctx))
    results.append(check(f"next-letter probabilities after {ctx!r} add up to 1 (27 outcomes)",
                         (len(p), bool(abs(p.sum() - 1) < 1e-9)), (27, True)))

# --- it learns spelling patterns ---
q = lm.next_logprobs("Q")
results.append(check("after Q, U is the most likely letter", L.VOCAB[int(np.argmax(q))], "U"))
results.append(check("never-seen letters still get a small chance (smoothing)", bool(np.isfinite(q).all()), True))
results.append(check("BOOK is more likely than BOOOK", lm.word_logprob("BOOK") > lm.word_logprob("BOOOK"), True))
results.append(check("LOVE is more likely than LOOVEE", lm.word_logprob("LOVE") > lm.word_logprob("LOOVEE"), True))
results.append(check("a word it never saw (DOOM) still beats a jumble (DQMX)",
                     lm.word_logprob("DOOM") > lm.word_logprob("DQMX"), True))
results.append(check("ending the word is part of the score (LOVE ends; LOV usually doesn't)",
                     lm.logprob("LOV", L.END) < lm.logprob("LOVE", L.END), True))
results.append(check("word score = sum of its letter scores plus the end",
                     abs(lm.word_logprob("COOK") - sum(lm.logprob("COOK"[:i], c) for i, c in enumerate("COOK"))
                         - lm.logprob("COOK", L.END)) < 1e-9, True))

# --- only the last order-1 letters matter ---
results.append(check("context longer than the order is cut to the last order-1 letters",
                     bool(np.allclose(lm.next_logprobs("ZZZZBOO"), lm.next_logprobs("BOO"))), True))

# --- save and load give the same model ---
with tempfile.TemporaryDirectory() as tmp:
    path = os.path.join(tmp, "lm.json")
    lm.save(path)
    back = L.CharLM.load(path)
results.append(check("saved and loaded model scores words the same",
                     abs(back.word_logprob("BOOOK") - lm.word_logprob("BOOOK")) < 1e-12 and back.order == 4, True))

# --- an empty model is a fair coin over the 27 outcomes ---
results.append(check("untrained model: every outcome equally likely",
                     bool(np.allclose(L.CharLM(order=3).fit([]).next_logprobs("AB"), math.log(1 / 27))), True))

try:
    L.CharLM(order=0)
    results.append(check("order below 1 refused", "no error", "ValueError"))
except ValueError:
    results.append(check("order below 1 refused", "ValueError", "ValueError"))

print("\nPASS: all lm tests passed" if all(results) else "\nFAIL: some lm tests failed")
