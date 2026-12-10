"""
Tests for predict_live_ctc.py's LiveSession: webcam frames in, text bar and overlay out.
No webcam or trained model needed. Run: python test_predict_live_ctc.py
"""
import numpy as np
import dataset as D
from predict_live_ctc import LiveSession, HOW_LINES, key_lines, time_decoding


def check(name, got, want):
    print(f"{'ok  ' if got == want else 'FAIL'} {name}: got {got!r}, want {want!r}")
    return got == want


def sharp_output(word, p=0.97):
    """Model output that clearly spells word: each letter on its own frame, blanks in between."""
    rows = []
    for ch in word:
        for k in (D.encode(ch)[0], D.BLANK):
            row = np.full(D.NUM_CLASSES, (1 - p) / (D.NUM_CLASSES - 1))
            row[k] = p
            rows.append(np.log(row))
    if not rows:  # an empty word: only blanks
        row = np.full(D.NUM_CLASSES, (1 - p) / (D.NUM_CLASSES - 1))
        row[D.BLANK] = p
        rows = [np.log(row)] * 3
    return np.array(rows)


class FakeRecognizer:
    """Spells word N as the Nth entry of `words`, so tests know what each finished word should become."""
    def __init__(self, words):
        self.words, self.seen = list(words), []

    def log_probs(self, clip):
        self.seen.append(len(clip.mask))
        w = self.words.pop(0)
        return sharp_output(w) if isinstance(w, str) else w


rng = np.random.default_rng(0)


def feed(session, frames, fps=30, start=0.0):
    for i, f in enumerate(frames):
        session.on_frame(rng.random((21, 3)) if f == "H" else None, start + i / fps)


results = []

s = LiveSession(FakeRecognizer(["HELLO"]))
feed(s, "H" * 20)
results.append(check("while signing, nothing is added yet", s.text, ""))
results.append(check("status says a word is being signed", s.signing, True))
feed(s, "." * 31, start=1.0)
results.append(check("after 1 s without a hand the word appears", s.text, "HELLO"))
results.append(check("status is back to waiting", s.signing, False))
results.append(check("last word is remembered for the overlay", s.last_word, "HELLO"))

s = LiveSession(FakeRecognizer(["HI", "THERE"]))
feed(s, "H" * 20 + "." * 40 + "H" * 20 + "." * 40)
results.append(check("words are separated by spaces", s.text, "HI THERE"))

s = LiveSession(FakeRecognizer(["CAT"]))
feed(s, "H" * 20)
s.end_word()
results.append(check("space key ends the word right away", s.text, "CAT"))

s = LiveSession(FakeRecognizer(["A", "B"]))
feed(s, "H" * 20 + "." * 40 + "H" * 20 + "." * 40)
s.delete_word()
results.append(check("backspace removes the last word", s.text, "A"))
s.clear()
results.append(check("c clears everything", (s.text, s.last_word), ("", "")))

s = LiveSession(FakeRecognizer([""]))
feed(s, "H" * 20 + "." * 40)
results.append(check("a word the model reads as empty adds nothing", s.text, ""))

fake = FakeRecognizer(["X"])
s = LiveSession(fake)
feed(s, "." * 5 + "H" * 3 + "." * 40)
results.append(check("a hand passing through briefly is not sent to the model", fake.seen, []))

heard = []
s = LiveSession(FakeRecognizer(["HI", "YO"]), on_word=lambda word, frames: heard.append((word, frames)))
feed(s, "H" * 20 + "." * 40 + "H" * 12 + "." * 40)
results.append(check("on_word is told each word and its frame count (for the terminal log)",
                     heard, [("HI", 20), ("YO", 12)]))

# --- Step 6 Part 6: beam search, confidence, next guesses, optional word list ---
s = LiveSession(FakeRecognizer(["CAT"]))
feed(s, "H" * 20 + "." * 40)
results.append(check("a clear word gets high confidence (> 0.9)", s.confidence > 0.9, True))
results.append(check("up to 2 next-best guesses, not including the word itself",
                     (len(s.next_guesses) <= 2, "CAT" not in [w for w, _ in s.next_guesses]), (True, True)))
results.append(check("guesses come with their confidence, best first",
                     [c for _, c in s.next_guesses] == sorted([c for _, c in s.next_guesses], reverse=True), True))

s = LiveSession(FakeRecognizer(["SCHOL"]), words=["SCHOOL", "CAT", "HELLO"])
results.append(check("word list is off by default", s.show_word_list, False))
feed(s, "H" * 20 + "." * 40)
results.append(check("closest known word is worked out for the overlay", s.known_word, "SCHOOL"))
results.append(check("the text bar keeps the model's own spelling", s.text, "SCHOL"))
s.toggle_word_list()
results.append(check("w turns the word list on", s.show_word_list, True))
s.toggle_word_list()
results.append(check("w again turns it off", s.show_word_list, False))

s = LiveSession(FakeRecognizer(["CAT"]), words=["CAT"], show_word_list=True)
results.append(check("--word-list starts with it on", s.show_word_list, True))

s = LiveSession(FakeRecognizer(["CAT"]))
feed(s, "H" * 20 + "." * 40)
results.append(check("without a word list there is no known word", s.known_word, ""))
s.clear()
results.append(check("c also clears the overlay", (s.confidence, s.next_guesses, s.known_word), (0.0, [], "")))

s = LiveSession(FakeRecognizer([]))
results.append(check("the on-screen guide is shown by default", s.show_help, True))
s.toggle_help()
results.append(check("h hides the guide", s.show_help, False))
results.append(check("'how it works' box is short (fits top right)", 2 <= len(HOW_LINES) <= 6, True))
keys = key_lines(LiveSession(FakeRecognizer([])))
results.append(check("keys box: one key per line, every key the app uses",
                     [line.split()[0] for line in keys], ["space", "backspace", "c", "w", "l", "p", "h", "q"]))
s = LiveSession(FakeRecognizer([]))
results.append(check("keys box shows the practice-word list is off",
                     any("practice" in line and "OFF" in line for line in key_lines(s)), True))
s.toggle_word_list()
results.append(check("keys box shows it is on after w",
                     any("practice" in line and "ON" in line for line in key_lines(s)), True))

# --- Step 9 Part 1: the letter language model (Step 8, lm.py) in the live app ---
import lm as LM
tiny_lm = LM.CharLM(order=4).fit(["BOOK", "LOOK", "COOK", "BOOT", "LOVE", "MOVE", "DOVE", "QUIZ", "QUICK"])


def unclear_booook():
    """The sign model slightly prefers BOOOK (an unsure third O); spelling knowledge says BOOK."""
    rows = [{"B": .9}, {"O": .9}, {"-": .9}, {"O": .9}, {"-": .75, "O": .2}, {"O": .75, "-": .2}, {"K": .9}]
    out = []
    for row in rows:
        p = np.full(D.NUM_CLASSES, 1e-4)
        for k, v in row.items():
            p[D.BLANK if k == "-" else D.encode(k)[0]] = v
        out.append(np.log(p / p.sum()))
    return np.array(out)


s = LiveSession(FakeRecognizer([unclear_booook()]))
feed(s, "H" * 20 + "." * 40)
results.append(check("without a language model: BOOOK (as before)", s.text, "BOOOK"))
results.append(check("without a language model, l does nothing", (s.toggle_lm(), s.lm_on)[1], False))

s = LiveSession(FakeRecognizer([unclear_booook()]), lm=tiny_lm)
results.append(check("--lm: the language model starts on", s.lm_on, True))
feed(s, "H" * 20 + "." * 40)
results.append(check("language model on: BOOOK becomes BOOK", s.text, "BOOK"))
results.append(check("language model on: confidence still between 0 and 1", 0 < s.confidence <= 1, True))
results.append(check("language model on: guesses still sorted, word not repeated",
                     ([c for _, c in s.next_guesses] == sorted([c for _, c in s.next_guesses], reverse=True),
                      "BOOK" not in [w for w, _ in s.next_guesses]), (True, True)))

s = LiveSession(FakeRecognizer([unclear_booook(), unclear_booook()]), lm=tiny_lm)
s.toggle_lm()
results.append(check("l turns it off", s.lm_on, False))
feed(s, "H" * 20 + "." * 40)
results.append(check("turned off: same output as without a language model", s.text, "BOOOK"))
s.toggle_lm()
feed(s, "H" * 20 + "." * 40, start=10.0)
results.append(check("turned back on: BOOK again", s.text, "BOOOK BOOK"))

results.append(check("keys box shows the language model ON",
                     any(line.startswith("l ") and "ON" in line for line in key_lines(s)), True))
s.toggle_lm()
results.append(check("keys box shows it OFF after l",
                     any(line.startswith("l ") and "OFF" in line for line in key_lines(s)), True))
results.append(check("keys box says when no language model is loaded",
                     any(line.startswith("l ") and "not loaded" in line for line in key_lines(LiveSession(FakeRecognizer([])))), True))

# --- timing: milliseconds to decode each finished word, without and with the language model ---
clip_stub = type("Clip", (), {"mask": np.ones(20, bool)})()
t = time_decoding(FakeRecognizer(["CAT", "DOG", "CAT", "DOG"]), [clip_stub, clip_stub], tiny_lm)
results.append(check("timing: one number per word for each decoder", {k: len(v) for k, v in t.items()},
                     {"beam": 2, "beam + language model": 2}))
results.append(check("timing: all times are positive milliseconds", all(x > 0 for v in t.values() for x in v), True))

# --- Step 10: the live app defaults to the best system (Kaggle-pretrained final model + language model on) ---
import predict_live_ctc as PL
d = PL.parse_args([])
results.append(check("default model is the Step 10 final model", d.model, "models/step10_final.pt"))
results.append(check("language model on by default", PL.wants_lm(d), True))
results.append(check("--no-lm starts without it", PL.wants_lm(PL.parse_args(["--no-lm"])), False))
results.append(check("old --lm flag still accepted (and still on)", PL.wants_lm(PL.parse_args(["--lm"])), True))
results.append(check("--time always loads it (compares with and without)", PL.wants_lm(PL.parse_args(["--time", "--no-lm"])), True))
results.append(check("live setting is the one picked on the Kaggle runs", (PL.LM_WEIGHT, PL.LM_BONUS), (1.5, 1.5)))
results.append(check("a session uses that setting unless told otherwise",
                     (LiveSession(FakeRecognizer([]), lm=tiny_lm).lm_weight, LiveSession(FakeRecognizer([]), lm=tiny_lm).lm_bonus), (1.5, 1.5)))

# --- "spelling so far" (p): the same model on the frames so far, a few times a second ---
class GrowingRecognizer:
    """Spells more of HELLO the more frames it is given (one letter per 5 frames), and counts its calls."""
    def __init__(self):
        self.calls = []

    def log_probs(self, clip):
        self.calls.append(len(clip.mask))
        return sharp_output("HELLO"[:max(1, len(clip.mask) // 5)])


g = GrowingRecognizer()
s = LiveSession(g)
feed(s, "H" * 20)
results.append(check("so far: off by default, so the model isn't run mid-word", (s.so_far, g.calls), ("", [])))
results.append(check("so far: --so-far starts it on", (PL.parse_args([]).so_far, PL.parse_args(["--so-far"]).so_far), (False, True)))

g = GrowingRecognizer()
s = LiveSession(g, show_so_far=True)
feed(s, "H" * 4)
results.append(check("so far: nothing until the hand has been seen 5 frames", (s.so_far, g.calls), ("", [])))
feed(s, "H" * 16, start=4 / 30)
results.append(check("so far: updated every 0.25 s, not every frame (frames 5 and 13 of 20)", g.calls, [5, 13]))
results.append(check("so far: spelling and the current letter", (s.so_far, s.current_letter), ("HE", "E")))
results.append(check("so far: the text bar is unchanged while signing", s.text, ""))
feed(s, "." * 31, start=20 / 30)
results.append(check("so far: the finished word is still read from the whole word", (s.text, g.calls[-1]), ("HELL", 20)))
results.append(check("so far: cleared once the word ends", (s.so_far, s.current_letter), ("", "")))

g = GrowingRecognizer()
s = LiveSession(g, show_so_far=True)
feed(s, "H" * 10)
s.end_word()
results.append(check("so far: space (end word now) clears it too", (s.so_far, s.text), ("", "HE")))
s.toggle_so_far()
results.append(check("p turns it off", (s.show_so_far, "spelling so far: OFF" in "\n".join(key_lines(s))), (False, True)))
s.toggle_so_far()
results.append(check("p turns it back on", (s.show_so_far, "spelling so far: ON" in "\n".join(key_lines(s))), (True, True)))
results.append(check("the guide mentions p", any("p = " in line for line in HOW_LINES), True))

print("\nPASS: all predict_live_ctc tests passed" if all(results) else "\nFAIL: some predict_live_ctc tests failed")
