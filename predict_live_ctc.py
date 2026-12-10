"""
Live fingerspelling with the temporal model (LSTM + CTC). predict_live.py (the static model) is unchanged.

Run: python predict_live_ctc.py [--model models/<name>.pt] [--word-list] [--no-lm] [--so-far]
  Fingerspell a word, then drop your hand (or press space): after 1 s the word appears in the text bar.
  The model reads the whole word at once, so words appear when you finish them, not letter by letter.
  The overlay shows the word from beam search, its confidence and the next two guesses.
  "Spelling so far" mode (p, or --so-far): while you sign, the same model reads the frames so far a few times a
  second and shows its spelling, with the letter it thinks you're signing now. That newest letter can change: the
  model hasn't seen what comes after it yet. The word in the text bar is still decided once the word ends.
Keys: space = end the word now, backspace = delete last word, c = clear,
      w = show/hide the closest word from word_list.txt (off by default), h = show/hide the on-screen guide,
      l = letter language model (spelling model) on/off, p = spelling so far on/off (off by default), q = quit.

The word-list line only ever picks one of our 55 practice words, so it can't spell a new word (a name, say);
the text bar always keeps the model's own spelling.
Default (Step 10, the best system): models/step10_final.pt (Kaggle pretraining, then all three of us) with the
letter language model on (models/char_lm.json: python lm.py build). --no-lm starts with it off.
For an honest test of yourself, use a model that never trained on you:
--model models/step10_kaggle4_<yourname>.pt (Kaggle + the other two signers).
"""
import argparse
import time
import torch
import decode as DE
import lm_decode as LD
import model_ctc as MC
from live_ctc import WordBuilder, Recognizer

DEFAULT_MODEL = "models/step10_final.pt"
WORD_LIST = "word_list.txt"
# Step 10: the setting with the lowest CER over all three of us on the 3 Kaggle-pretrained runs (step10_lm_kaggle4*:
# 11.8%; Step 8's 1.5, 3.0 gives 12.3% there). Fixed before any outside-signer test.
LM_WEIGHT, LM_BONUS = 1.5, 1.5
SO_FAR_EVERY = 0.25  # seconds between "spelling so far" updates (each is one model run, about 2 ms)
HOW_LINES = [  # top-right box of the on-screen guide (h hides both boxes)
    "1. Fingerspell a whole word",
    "2. Drop your hand: it appears in 1 s",
    "% = how sure the model is",
    "Other guesses = next most likely spellings",
    "p = see the spelling so far as you sign",
]


def key_lines(session):
    """Bottom-right box: one key per line, with the practice-word list's current state."""
    return ["space       end the word now",
            "backspace   delete last word",
            "c           clear all",
            f"w           practice words: {'ON' if session.show_word_list else 'OFF'}",
            f"l           spelling model: {'not loaded' if session.lm is None else 'ON' if session.lm_on else 'OFF'}",
            f"p           spelling so far: {'ON' if session.show_so_far else 'OFF'}",
            "h           hide this guide",
            "q           quit"]


class LiveSession:
    """Webcam frames in, text and overlay out. Free of camera code so it can be tested (test_predict_live_ctc.py)."""

    def __init__(self, recognizer, builder=None, on_word=None, words=None, show_word_list=False, lm=None,
                 lm_weight=LM_WEIGHT, lm_bonus=LM_BONUS, show_so_far=False, so_far_every=SO_FAR_EVERY):
        self.recognizer = recognizer
        self.lm, self.lm_on = lm, lm is not None  # Step 9: letter language model (lm.py); starts on when given
        self.lm_weight, self.lm_bonus = lm_weight, lm_bonus
        self.builder = builder or WordBuilder()
        self.on_word = on_word  # called with (word, frames) for every finished word, e.g. to log it
        self.words = list(words or [])
        self.show_word_list = show_word_list
        self.show_help = True
        self.show_so_far, self.so_far_every = show_so_far, so_far_every
        self.so_far, self._so_far_at = "", None  # spelling of the word in progress, and when it was last updated
        self.text = ""
        self._clear_overlay()

    def _clear_overlay(self):
        self.last_word, self.confidence, self.next_guesses, self.known_word = "", 0.0, [], ""

    @property
    def signing(self):
        return self.builder.in_word

    @property
    def current_letter(self):
        """The letter the model thinks is being signed now: the last letter of the spelling so far."""
        return self.so_far[-1:]

    def on_frame(self, points, now):
        self._add(self.builder.add(points, now))
        self._update_so_far(now)

    def end_word(self):
        self._add(self.builder.finish())
        self._update_so_far(None)

    def _update_so_far(self, now):
        """
        p mode: every so_far_every seconds while a word is being signed, read the frames so far with the same model
        (greedy: the most likely letter per frame, no spelling model). Cleared when no word is in progress.
        """
        if not (self.show_so_far and self.builder.in_word):
            self.so_far, self._so_far_at = "", None
            return
        if self._so_far_at is not None and now - self._so_far_at < self.so_far_every:
            return
        clip = self.builder.partial()
        if clip is not None:
            self.so_far = MC.greedy_decode(torch.from_numpy(self.recognizer.log_probs(clip)))
            self._so_far_at = now

    def toggle_so_far(self):
        """p key: spelling so far on/off."""
        self.show_so_far = not self.show_so_far
        self.so_far, self._so_far_at = "", None

    def _add(self, clip):
        if clip is None:
            return
        lp = self.recognizer.log_probs(clip)
        if self.lm_on:  # same output format as plain beam search, so confidence and guesses work unchanged
            ranked = DE.confidence(LD.lm_beam_search(lp, self.lm, self.lm_weight, self.lm_bonus, prune=LD.PRUNE))
        else:
            ranked = DE.confidence(DE.beam_search(lp))
        word, conf = ranked[0]
        if word:
            self.last_word, self.confidence = word, conf
            self.next_guesses = [(w, c) for w, c in ranked[1:] if w][:2]
            self.known_word = DE.lexicon_decode(lp, self.words)[0][0] if self.words else ""
            self.text = f"{self.text} {word}".strip()
        if self.on_word:  # after the overlay is updated, so a logger can read confidence and known_word
            self.on_word(word, len(clip.mask))

    def toggle_word_list(self):
        self.show_word_list = not self.show_word_list

    def toggle_lm(self):
        """l key: language model on/off (does nothing if none was loaded)."""
        self.lm_on = self.lm is not None and not self.lm_on

    def toggle_help(self):
        self.show_help = not self.show_help

    def delete_word(self):
        self.text = " ".join(self.text.split()[:-1])

    def clear(self):
        self.text = ""
        self._clear_overlay()


def time_decoding(recognizer, clips, lm, weight=LM_WEIGHT, bonus=LM_BONUS):
    """
    Milliseconds from a finished word to its answer (model + decoding), per clip, for plain beam search and for
    beam search + language model. What a user waits for after the 1 s pause.
    """
    out = {"beam": [], "beam + language model": []}
    for clip in clips:
        for name in out:
            start = time.perf_counter()
            lp = recognizer.log_probs(clip)
            if name == "beam":
                DE.beam_search(lp)
            else:
                LD.lm_beam_search(lp, lm, weight, bonus, prune=LD.PRUNE)
            out[name].append((time.perf_counter() - start) * 1000)
    return out


def parse_args(argv=None):
    """Command-line options (a function so the defaults can be tested)."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"saved model (default {DEFAULT_MODEL})")
    p.add_argument("--word-list", action="store_true", help="start with the closest-known-word line shown (w toggles)")
    p.add_argument("--no-lm", action="store_true",
                   help="start with the letter language model off (it is on by default; l toggles it)")
    p.add_argument("--so-far", action="store_true", help="start with the spelling-so-far line shown (p toggles)")
    p.add_argument("--lm", action="store_true", help=argparse.SUPPRESS)  # old flag (Step 9): now the default
    p.add_argument("--time", action="store_true",
                   help="no webcam: replay every recorded clip and report ms per word with and without the language model")
    return p.parse_args(argv)


def wants_lm(args):
    """The letter language model is loaded unless --no-lm (and always for --time, which compares with and without)."""
    return not args.no_lm or args.time


def main():
    import cv2
    import hand_utils as h
    import features as F
    from collect_sequences import load_word_list

    args = parse_args()
    lm = None
    if wants_lm(args):
        import lm as LM
        lm = LM.CharLM.load()
    if args.time:
        import numpy as np
        import dataset as D
        from live_ctc import replay
        clips = [c for p_ in sorted(D.load_clips(), key=lambda c: c.path) for c in replay(p_.path, WordBuilder())]
        t = time_decoding(Recognizer.load(args.model), clips, lm)
        print(f"{len(clips)} replayed words, model {args.model}:")
        for name, ms in t.items():
            print(f"  {name:<24} median {np.median(ms):6.1f} ms   90th percentile {np.percentile(ms, 90):6.1f} ms"
                  f"   max {max(ms):6.1f} ms")
        return
    start = time.time()

    def log(word, frames):
        extra = (f"  conf {session.confidence:.0%}" if word else "") + \
                (f"  known word: {session.known_word}" if word and session.known_word else "") + \
                ("  [spelling model on]" if session.lm_on else "")
        print(f"[{time.time() - start:6.1f}s] {word or '(nothing)':<12} ({frames} frames){extra}")

    session = LiveSession(Recognizer.load(args.model), on_word=log, words=load_word_list(WORD_LIST),
                          show_word_list=args.word_list, lm=lm, show_so_far=args.so_far)
    font = cv2.FONT_HERSHEY_TRIPLEX

    def conf_color(c):  # BGR: green when sure, orange, red when unsure
        return (0, 200, 0) if c >= 0.8 else (0, 165, 255) if c >= 0.5 else (0, 0, 255)

    def draw_box(frame, title, lines, top=None, bottom=None, columns=False, scale=0.7, pad=14):
        """
        A see-through box in the top- or bottom-right corner, sized to its text (the hand stays visible).
        columns=True: each line is "key   description", drawn as two aligned columns.
        """
        mono, line_h = cv2.FONT_HERSHEY_SIMPLEX, int(42 * scale)
        size = lambda t: cv2.getTextSize(t, mono, scale, 2)[0][0]
        rows = [line.split(None, 1) if columns else [line] for line in lines]
        key_w = max(size(r[0]) for r in rows) + 25 if columns else 0
        box_w = max([size(title)] + [key_w + size(r[-1]) if columns else size(r[0]) for r in rows]) + 2 * pad
        box_h = line_h * (len(lines) + 1) + pad
        y0 = top if top is not None else bottom - box_h
        x0 = frame.shape[1] - box_w - 15
        overlay = frame.copy()
        cv2.rectangle(overlay, (x0, y0), (x0 + box_w, y0 + box_h), (40, 40, 40), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
        cv2.putText(frame, title, (x0 + pad, y0 + line_h), mono, scale, (0, 215, 255), 2, cv2.LINE_AA)
        for i, row in enumerate(rows, start=2):
            color = (255, 200, 0) if "ON" in row[-1] else (255, 255, 255)
            y = y0 + i * line_h
            if columns:
                cv2.putText(frame, row[0], (x0 + pad, y), mono, scale, (0, 215, 255), 2, cv2.LINE_AA)
                cv2.putText(frame, row[1], (x0 + pad + key_w, y), mono, scale, color, 2, cv2.LINE_AA)
            else:
                cv2.putText(frame, row[0], (x0 + pad, y), mono, scale, color, 2, cv2.LINE_AA)

    def process_frame(frame, results):
        h.draw_hand_landmarks(frame, results)
        session.on_frame(F.raw_landmarks(results), time.time())
        status, color = (("Signing...", (0, 0, 255)) if session.signing
                         else ("Fingerspell a word, then drop your hand", (0, 200, 0)))
        cv2.putText(frame, status, (20, 40), font, 0.8, color, 2, cv2.LINE_AA)
        if session.show_so_far and session.so_far:  # the word so far, with the newest letter large
            label = f"So far: {session.so_far[:-1]}"
            cv2.putText(frame, label, (20, 230), font, 1.0, (255, 255, 0), 2, cv2.LINE_AA)
            x = 20 + cv2.getTextSize(label, font, 1.0, 2)[0][0] + 10
            cv2.putText(frame, session.current_letter, (x, 240), font, 2.0, (0, 255, 255), 3, cv2.LINE_AA)
        if session.last_word:
            cv2.putText(frame, f"Model spelled: {session.last_word}  {session.confidence:.0%} sure", (20, 90), font,
                        1.1, conf_color(session.confidence), 2, cv2.LINE_AA)
            if session.next_guesses:
                guesses = "   ".join(f"{w} {c:.0%}" for w, c in session.next_guesses)
                cv2.putText(frame, f"Other guesses: {guesses}", (20, 125), font, 0.7, (220, 220, 220), 1, cv2.LINE_AA)
            if session.show_word_list and session.known_word:
                cv2.putText(frame, f"Closest practice word: {session.known_word}", (20, 165), font, 0.9,
                            (255, 200, 0), 2, cv2.LINE_AA)
        height, width = frame.shape[:2]
        if session.show_help:
            draw_box(frame, "HOW IT WORKS", HOW_LINES, top=15)
            draw_box(frame, "KEYS", key_lines(session), bottom=height - 75, columns=True)
        cv2.rectangle(frame, (0, height - 60), (width, height), (0, 0, 0), -1)
        cv2.putText(frame, session.text[-30:] + "_", (20, height - 20), font, 1.1, (255, 255, 255), 2, cv2.LINE_AA)

    def handle_key(key):
        if key == ord(" "):
            session.end_word()
        elif key in (8, 127):  # backspace: 8 on Windows, 127 on macOS
            session.delete_word()
        elif key == ord("c"):
            session.clear()
        elif key == ord("w"):
            session.toggle_word_list()
        elif key == ord("h"):
            session.toggle_help()
        elif key == ord("l"):
            session.toggle_lm()
        elif key == ord("p"):
            session.toggle_so_far()
        return False

    print(f"Model: {args.model}\nKeys: space = end word, backspace = delete word, c = clear, "
          f"w = practice-word list on/off, l = spelling model on/off, p = spelling so far on/off, "
          f"h = guide on/off, q = quit.\n")
    h.start_video(h.init_hands(static_mode=False), process_frame, handle_key)
    session.end_word()
    if session.text:
        print(f"Final text: {session.text}")


if __name__ == "__main__":
    main()
