"""
Beam search with the letter language model (Step 8), and its evaluation on our held-out signers.

lm_beam_search(lp, lm, weight, bonus)
    The same CTC prefix beam search as decode.beam_search, plus, for every letter added to a word:
        + weight * log P_lm(letter | letters before it)  + bonus
    and at the end + weight * log P_lm(end of word | the word). weight says how much to trust spelling
    knowledge over the sign model; bonus (per letter) offsets the language model's preference for short words.
    With no language model, or weight = bonus = 0, it is exactly decode.beam_search.

python lm_decode.py --model step5_speed --out step8_lm
    Scores greedy decoding, plain beam search and beam search + language model on every clip, each held-out
    signer decoded by the saved model that never saw them (models/<model>_<signer>.pt, from train_ctc.py --save).
    weight and bonus come from GRID (fixed before any results). For each held-out signer they are chosen
    using only the OTHER two signers' clips, so the test signer never picks its own settings.
    Writes results/<out>.md and .json. Needs models/char_lm.json (python lm.py build).
Tests: python test_lm_decode.py
"""
import argparse
import json
import math
import os
import time
from datetime import date
import numpy as np
import dataset as D
import decode as DEC
import lm as L
import metrics as M

GRID = [(w, b) for w in (0.0, 0.25, 0.5, 0.75, 1.0, 1.5) for b in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0)]  # (weight, bonus)
PRUNE = 1e-3            # letters below this probability in a frame aren't tried (speed); fixed before results
RESULTS_DIR = "./results"


def _lse(*xs):
    return DEC._logsumexp(*xs)


def lm_beam_search(log_probs, lm, weight=0.0, bonus=0.0, width=DEC.BEAM_WIDTH, prune=None):
    """CTC prefix beam search with a letter language model. Returns [(word, score)] best first."""
    lp = np.asarray(log_probs, dtype=np.float64)
    if lm is None:
        weight = bonus = 0.0
    lm_cache = {(): 0.0}

    def lm_score(prefix):  # weight * log P_lm(letters so far) + bonus * number of letters
        if prefix not in lm_cache:
            before = prefix[:-1]
            letter = D.ALPHABET[prefix[-1] - 1]
            lm_cache[prefix] = lm_score(before) + bonus + (weight * lm.logprob(D.decode(before), letter) if weight else 0.0)
        return lm_cache[prefix]

    floor = math.log(prune) if prune else -np.inf
    beams = {(): (0.0, -np.inf)}
    for t in range(len(lp)):
        nxt = {}

        def add(prefix, b=-np.inf, nb=-np.inf):
            ob, onb = nxt.get(prefix, (-np.inf, -np.inf))
            nxt[prefix] = (_lse(ob, b), _lse(onb, nb))

        letters = [k for k in range(1, D.NUM_CLASSES) if lp[t, k] >= floor]
        for prefix, (pb, pnb) in beams.items():
            total = _lse(pb, pnb)
            add(prefix, b=total + lp[t, D.BLANK])
            if prefix:
                add(prefix, nb=pnb + lp[t, prefix[-1]])
            for k in letters:
                if prefix and k == prefix[-1]:
                    add(prefix + (k,), nb=pb + lp[t, k])
                else:
                    add(prefix + (k,), nb=total + lp[t, k])
        beams = dict(sorted(nxt.items(), key=lambda kv: -(_lse(*kv[1]) + lm_score(kv[0])))[:width])

    def final(prefix, s):
        end = weight * lm.logprob(D.decode(prefix), L.END) if weight else 0.0
        return _lse(*s) + lm_score(prefix) + end

    return sorted(((D.decode(p), final(p, s)) for p, s in beams.items()), key=lambda ws: -ws[1])


def choose_weights(table, test_signer):
    """(weight, bonus) with the lowest pooled CER over every signer EXCEPT test_signer. Ties: smallest first.
    table: {(weight, bonus): {signer: (edits, letters)}}"""
    best, best_cer = None, None
    for cfg in sorted(table):
        rows = [v for s, v in table[cfg].items() if s != test_signer]
        cer = sum(e for e, _ in rows) / max(sum(n for _, n in rows), 1)
        if best_cer is None or cer < best_cer:
            best, best_cer = cfg, cer
    return best


def _scores(truths, preds, signer_of):
    out = {}
    for s in sorted(set(signer_of)) + ["all"]:
        idx = [i for i, g in enumerate(signer_of) if s == "all" or g == s]
        sc = M.score([truths[i] for i in idx], [preds[i] for i in idx])
        out[s] = {k: sc[k] for k in ("cer", "word_acc", "letter_recall", "n")}
    return out


def new_word_scores(truths, preds_by_method, held_words):
    """
    Step 9: for a sign model trained with --holdout-words, scores per decoding method split into the held-out
    ("new words") and the rest ("seen words"). {} when there are no held-out words.
    """
    held = {w.strip().upper() for w in held_words if w.strip()}
    if not held:
        return {}
    out = {}
    for m, preds in preds_by_method.items():
        out[m] = {}
        for group, keep in (("new words", True), ("seen words", False)):
            idx = [i for i, t in enumerate(truths) if (t in held) == keep]
            sc = M.score([truths[i] for i in idx], [preds[i] for i in idx])
            out[m][group] = {k: sc[k] for k in ("cer", "word_acc", "letter_recall", "n")}
    return out


def run(model_name, out, lm_path=L.DEFAULT_PATH, log=print, holdout_words=()):
    import torch
    import model_ctc as MC

    start = time.time()
    lm = L.CharLM.load(lm_path)
    clips = [D.resample(c, 15.0) for c in D.load_clips()]
    truths, signer_of, paths, greedy, beam = [], [], [], [], []
    lm_preds = {cfg: [] for cfg in GRID}
    for fold in D.signer_splits(clips):
        path = os.path.join("models", f"{model_name}_{fold.test_signer}.pt")
        if not os.path.exists(path):
            raise SystemExit(f"Missing {path}. Make it with: python train_ctc.py ... --save --name {model_name}")
        model, stats, info = MC.load_model(path)
        if info.get("test_signer") != fold.test_signer:
            raise SystemExit(f"{path} was not trained without {fold.test_signer}; refusing to score it on them")
        log(f"{fold.test_signer}: decoding {len(fold.test)} clips with {path}")
        for c in fold.test:
            x = torch.from_numpy(MC.clip_inputs(c, *stats)).unsqueeze(0)
            with torch.no_grad():
                lp = model(x, torch.tensor([x.shape[1]]))[0]
            greedy.append(MC.greedy_decode(lp))
            lp = lp.double().numpy()
            beam.append(DEC.beam_search(lp)[0][0])
            for cfg in GRID:
                lm_preds[cfg].append(lm_beam_search(lp, lm, *cfg, prune=PRUNE)[0][0])
            truths.append(c.word)
            signer_of.append(c.signer)
            paths.append(c.path)

    table = {cfg: {s: (sum(M.edit_distance(truths[i], p[i]) for i in range(len(p)) if signer_of[i] == s),
                       sum(len(truths[i]) for i in range(len(p)) if signer_of[i] == s))
                   for s in set(signer_of)} for cfg, p in lm_preds.items()}
    chosen = {s: choose_weights(table, s) for s in sorted(set(signer_of))}
    with_lm = [lm_preds[chosen[signer_of[i]]][i] for i in range(len(truths))]

    methods = {"Greedy": greedy, "Beam search": beam, "Beam search + language model": with_lm}
    res = {"date": date.today().isoformat(), "model": model_name, "lm": lm_path, "lm_order": lm.order,
           "grid": GRID, "prune": PRUNE, "chosen": {s: list(c) for s, c in chosen.items()},
           "grid_cer": {f"{w},{b}": {s: v for s, v in t.items()} for (w, b), t in table.items()},
           "scores": {m: _scores(truths, p, signer_of) for m, p in methods.items()},
           "holdout_words": list(holdout_words), "new_words": new_word_scores(truths, methods, holdout_words),
           "predictions": [{"path": paths[i], "word": truths[i], "signer": signer_of[i], "greedy": greedy[i],
                            "beam": beam[i], "beam_lm": with_lm[i]} for i in range(len(truths))]}
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, f"{out}.json"), "w") as f:
        json.dump(res, f, indent=1)
    write_markdown(res, os.path.join(RESULTS_DIR, f"{out}.md"))
    log(open(os.path.join(RESULTS_DIR, f"{out}.md")).read())
    log(f"Wrote results/{out}.md and .json ({time.time() - start:.0f}s)")
    return res


def write_markdown(res, path):
    pct = lambda x: f"{100 * x:.1f}%"
    signers = [s for s in next(iter(res["scores"].values())) if s != "all"]
    L_ = [f"# Letter language model in beam search ({res['date']})", "",
          f"Sign model: `models/{res['model']}_<signer>.pt` (each held-out signer decoded by the model that never "
          f"saw them). Language model: {res['lm_order']}-gram over letters, `{res['lm']}`, built from a word list "
          "without our 55 recorded words.", "",
          "Settings (weight, bonus) for each held-out signer were chosen from a fixed grid using only the other two "
          "signers' clips: " + ", ".join(f"{s} {tuple(c)}" for s, c in res["chosen"].items()) + ".", "",
          "| Decoding | " + " | ".join(signers) + " | all | Word acc (all) | Letter recall (all) |",
          "|---" * (len(signers) + 4) + "|"]
    for m, sc in res["scores"].items():
        L_.append(f"| {m} | " + " | ".join(pct(sc[s]["cer"]) for s in signers)
                  + f" | **{pct(sc['all']['cer'])}** | {pct(sc['all']['word_acc'])} | {pct(sc['all']['letter_recall'])} |")
    L_ += ["", "CER per held-out signer (lower is better).", ""]
    if res.get("new_words"):
        L_ += ["## New words vs seen words", "",
               f"The sign model never trained on these words: {', '.join(res['holdout_words'])}. "
               "(The language model never contains any of our 55 words.)", "",
               "| Decoding | New words: CER | New words: word acc | Seen words: CER | Seen words: word acc |",
               "|---|---|---|---|---|"]
        for m, g in res["new_words"].items():
            L_.append(f"| {m} | {pct(g['new words']['cer'])} | {pct(g['new words']['word_acc'])} "
                      f"| {pct(g['seen words']['cer'])} | {pct(g['seen words']['word_acc'])} |")
        L_ += [""]
    preds = res["predictions"]
    fixed = [p for p in preds if p["beam"] != p["word"] and p["beam_lm"] == p["word"]]
    broke = [p for p in preds if p["beam"] == p["word"] and p["beam_lm"] != p["word"]]
    L_ += [f"## What the language model changed", "",
           f"It turned {len(fixed)} wrong words right and {len(broke)} right words wrong "
           f"(out of {len(preds)} clips).", "", "| Word | Signer | Beam search | + language model |", "|---|---|---|---|"]
    for p in (fixed[:12] + broke[:6]):
        L_.append(f"| {p['word']} | {p['signer']} | {p['beam']} | {p['beam_lm']} |")
    with open(path, "w") as f:
        f.write("\n".join(L_) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="step5_speed", help="saved per-signer models models/<model>_<signer>.pt")
    p.add_argument("--out", default="step8_lm")
    p.add_argument("--lm", default=L.DEFAULT_PATH)
    p.add_argument("--holdout-words", default="",
                   help="the words the sign model was trained without (train_ctc.py --holdout-words): adds new vs seen rows")
    a = p.parse_args()
    run(a.model, a.out, a.lm, holdout_words=[w for w in a.holdout_words.split(",") if w.strip()])


if __name__ == "__main__":
    main()
