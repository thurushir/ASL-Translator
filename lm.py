"""
Character language model (Step 8): how likely a spelling is in English, letter by letter.

The sign model (model_ctc.py) says which letters it sees in each frame; it has no idea which spellings are
plausible, so it happily outputs BOOOK or LOOVEE. This model knows spelling patterns (Q is followed by U,
three O's in a row don't happen), and lm_decode.py combines the two in beam search.

How it works: an n-gram model over letters. For each run of up to order-1 letters it counts which letter comes
next, learned from a word list (on a Mac, /usr/share/dict/words: about 235,000 English words). A word starts
with ^ padding and ends with $, so it also learns how words start and end. Letter combinations it never saw
still get a small probability (Witten-Bell smoothing: back off to shorter contexts, then to all 27 outcomes
equally likely). Nothing here is a neural network, and "training" is counting: it takes seconds.

Built to be extended: anything with next_logprobs(context) and logprob(context, letter) can replace it later
(a bigger word list, word frequencies, a neural or word-level model, a personal word list).

  python lm.py build                 -> models/char_lm.json from /usr/share/dict/words, without our 55 words
  python lm.py show BOOK BOOOK LOVE  -> each word's log-probability, and the likeliest letters after "Q"
Tests: python test_lm.py
"""
import argparse
import json
import math
import os
from collections import Counter, defaultdict
import numpy as np

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
END = "$"                  # end of word
START = "^"                # padding before the first letter
VOCAB = LETTERS + END      # the 27 things that can come next
INDEX = {c: i for i, c in enumerate(VOCAB)}
DEFAULT_CORPUS = "/usr/share/dict/words"
DEFAULT_PATH = os.path.join("models", "char_lm.json")  # models/ is ignored by git; rebuild with `python lm.py build`
DEFAULT_ORDER = 5          # each letter is predicted from the 4 letters before it


def clean_words(lines, exclude=()):
    """Upper-case words made only of A-Z, no duplicates, sorted, without the excluded words."""
    exclude = {w.strip().upper() for w in exclude}
    out = set()
    for line in lines:
        w = line.strip().upper()
        if w and all(c in LETTERS for c in w) and w not in exclude:
            out.add(w)
    return sorted(out)


class CharLM:
    def __init__(self, order=DEFAULT_ORDER):
        if order < 1:
            raise ValueError("order must be at least 1")
        self.order = order
        self.counts = defaultdict(Counter)  # context (up to order-1 symbols) -> Counter of the next symbol
        self._cache = {}

    def fit(self, words):
        for w in words:
            s = START * (self.order - 1) + w + END
            for i in range(self.order - 1, len(s)):
                for k in range(self.order):  # contexts of length 0 .. order-1
                    self.counts[s[i - k:i]][s[i]] += 1
        self._cache = {}
        return self

    def _context(self, prefix):
        return (START * (self.order - 1) + prefix)[-(self.order - 1):] if self.order > 1 else ""

    def _probs(self, ctx):
        """Probabilities of the 27 next symbols after context ctx (Witten-Bell interpolation)."""
        if ctx in self._cache:
            return self._cache[ctx]
        lower = np.full(len(VOCAB), 1 / len(VOCAB)) if ctx == "" else self._probs(ctx[1:])
        seen = self.counts.get(ctx)
        if not seen:
            p = lower
        else:
            n, types = sum(seen.values()), len(seen)
            c = np.zeros(len(VOCAB))
            for sym, k in seen.items():
                c[INDEX[sym]] = k
            p = (c + types * lower) / (n + types)
        self._cache[ctx] = p
        return p

    def next_logprobs(self, prefix):
        """Log-probabilities of the 27 symbols (A-Z, then END) after the letters in prefix."""
        return np.log(self._probs(self._context(prefix)))

    def logprob(self, prefix, symbol):
        return float(math.log(self._probs(self._context(prefix))[INDEX[symbol]]))

    def word_logprob(self, word):
        """Log-probability of the whole word, including that it ends there."""
        return sum(self.logprob(word[:i], c) for i, c in enumerate(word)) + self.logprob(word, END)

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump({"order": self.order, "counts": {h: dict(c) for h, c in self.counts.items()}}, f)

    @classmethod
    def load(cls, path=DEFAULT_PATH):
        if not os.path.exists(path):
            raise SystemExit(f"No language model at {path}. Build it first: python lm.py build")
        with open(path) as f:
            saved = json.load(f)
        lm = cls(saved["order"])
        for h, c in saved["counts"].items():
            lm.counts[h] = Counter(c)
        return lm


def build(corpus=DEFAULT_CORPUS, exclude_file="word_list.txt", order=DEFAULT_ORDER, out=DEFAULT_PATH):
    if not os.path.exists(corpus):
        raise SystemExit(f"No word list at {corpus}. Pass one with --corpus (one word per line).")
    with open(corpus, errors="ignore") as f:
        lines = f.readlines()
    exclude = []
    if exclude_file:
        with open(exclude_file) as f:
            exclude = [l for l in f if l.strip() and not l.startswith("#")]
    words = clean_words(lines, exclude)
    lm = CharLM(order).fit(words)
    lm.save(out)
    print(f"Built a {order}-gram letter model from {len(words):,} words in {corpus} "
          f"({len(exclude)} words from {exclude_file} left out). Saved to {out}")
    return lm


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build the model from a word list")
    b.add_argument("--corpus", default=DEFAULT_CORPUS)
    b.add_argument("--exclude", default="word_list.txt", help="words to leave out (our 55 recorded words)")
    b.add_argument("--order", type=int, default=DEFAULT_ORDER)
    b.add_argument("--out", default=DEFAULT_PATH)
    s = sub.add_parser("show", help="score some words with a built model")
    s.add_argument("words", nargs="*", default=["BOOK", "BOOOK", "LOVE", "LOOVEE", "QUIZ", "QXIZ"])
    s.add_argument("--path", default=DEFAULT_PATH)
    a = p.parse_args()
    if a.cmd == "build":
        build(a.corpus, a.exclude, a.order, a.out)
    else:
        lm = CharLM.load(a.path)
        for w in a.words:
            print(f"{w.upper():<12} log-probability {lm.word_logprob(w.upper()):8.2f}")
        q = lm.next_logprobs("Q")
        print("likeliest after Q:", ", ".join(f"{VOCAB[i]} {math.exp(q[i]):.0%}" for i in np.argsort(-q)[:3]))


if __name__ == "__main__":
    main()
