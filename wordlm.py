"""
Word-level step on top of the letter language model (Step 9): re-rank beam search's candidate words by how
common each whole word is in English.

The letter model (lm.py) knows how words are spelled, but not which real words are common: it can't tell MY
from MAY, or YES from YESS, on short words where spelling patterns give it little to go on. This adds, for each
of the top candidates from lm_decode.lm_beam_search:
    + weight * Zipf frequency of the whole word
(Zipf scale from the `wordfreq` package: 0 = unknown, about 3 = rare, 5 = common, 7 = very common.) Unknown
words (names) get 0, so they are never ruled out; they only lose close calls to common words.

  WordFreq(exclude=...)          word -> Zipf frequency; excluded words (our 55) count as unknown
  rerank(candidates, wf, weight) -> [(word, score)] best first
  python wordlm.py --model step5_speed --lm-results step9_lm_step5 --out step9_wordlm_step5
      Evaluates it on our held-out signers: the candidates come from lm_beam_search with each signer's
      language-model setting from results/<lm-results>.json (python lm_decode.py ...); the word weight is chosen
      from WEIGHTS for each held-out signer using only the other two signers. Run twice in one go: with the full
      frequency list, and with our 55 words removed from it (they are all common words, so they'd flatter it).
Tests: python test_wordlm.py
"""
import argparse
import json
import os
import time
from datetime import date

WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)  # fixed before any results; 0 = word step off
TOP_K = 10  # candidates re-ranked (beam width)


class WordFreq:
    def __init__(self, lookup=None, exclude=()):
        if lookup is None:
            from wordfreq import zipf_frequency
            lookup = lambda w: zipf_frequency(w.lower(), "en")
        self._lookup = lookup
        self._exclude = {w.strip().upper() for w in exclude}
        self._cache = {}

    def zipf(self, word):
        if not word or word in self._exclude:
            return 0.0
        if word not in self._cache:
            self._cache[word] = float(self._lookup(word))
        return self._cache[word]


def rerank(candidates, wf, weight):
    """[(word, score)] -> [(word, score + weight * zipf(word))], best first. weight 0 returns them unchanged."""
    if weight == 0:
        return list(candidates)
    return sorted(((w, s + weight * wf.zipf(w)) for w, s in candidates), key=lambda ws: -ws[1])


# ---------- evaluation on our held-out signers ----------

def _length_group(word):
    return "2-3 letters" if len(word) <= 3 else "4-5 letters" if len(word) <= 5 else "6+ letters"


def run(model_name, lm_results, out, log=print):
    import torch
    import dataset as D
    import lm as L
    import lm_decode as LD
    import metrics as M
    import model_ctc as MC
    from collect_sequences import load_word_list

    start = time.time()
    prev = json.load(open(os.path.join("results", f"{lm_results}.json")))
    if prev["model"] != model_name:
        raise SystemExit(f"results/{lm_results}.json is for model {prev['model']}, not {model_name}")
    chosen_lm = {s: tuple(c) for s, c in prev["chosen"].items()}
    lm = L.CharLM.load(prev["lm"])
    clips = [D.resample(c, 15.0) for c in D.load_clips()]
    truths, signer_of, cands = [], [], []
    for fold in D.signer_splits(clips):
        model, stats, info = MC.load_model(os.path.join("models", f"{model_name}_{fold.test_signer}.pt"))
        if info.get("test_signer") != fold.test_signer:
            raise SystemExit(f"{model_name}_{fold.test_signer}.pt was not trained without {fold.test_signer}")
        w, b = chosen_lm[fold.test_signer]
        log(f"{fold.test_signer}: top {TOP_K} candidates from beam search + language model {(w, b)}")
        for c in fold.test:
            x = torch.from_numpy(MC.clip_inputs(c, *stats)).unsqueeze(0)
            with torch.no_grad():
                lp = model(x, torch.tensor([x.shape[1]]))[0].double().numpy()
            cands.append(LD.lm_beam_search(lp, lm, w, b, width=TOP_K, prune=LD.PRUNE))
            truths.append(c.word)
            signer_of.append(c.signer)

    base = [cs[0][0] for cs in cands]
    # sanity check: same clips in the same order, and word step off = lm_decode's answers exactly
    if [(q["word"], q["signer"]) for q in prev["predictions"]] != list(zip(truths, signer_of)):
        raise SystemExit(f"clips differ from results/{lm_results}.json")
    if base != [q["beam_lm"] for q in prev["predictions"]]:
        raise SystemExit(f"word step off does not reproduce results/{lm_results}.json; models or data differ")
    log(f"check: word step off reproduces all {len(base)} beam + language model answers from results/{lm_results}.json")

    signers = sorted(set(signer_of))
    variants = {"all English words": WordFreq(), "without our 55 words": WordFreq(exclude=load_word_list("word_list.txt"))}
    res = {"date": date.today().isoformat(), "model": model_name, "lm_results": lm_results, "lm_chosen": prev["chosen"],
           "weights": list(WEIGHTS), "top_k": TOP_K, "variants": {}}
    methods = {"Beam search + language model": base}
    for name, wf in variants.items():
        table = {(wt,): {s: (sum(M.edit_distance(truths[i], rerank(cands[i], wf, wt)[0][0])
                                 for i in range(len(truths)) if signer_of[i] == s),
                             sum(len(truths[i]) for i in range(len(truths)) if signer_of[i] == s)) for s in signers}
                 for wt in WEIGHTS}
        pick = {s: LD.choose_weights(table, s)[0] for s in signers}
        preds = [rerank(cands[i], wf, pick[signer_of[i]])[0][0] for i in range(len(truths))]
        methods[f"+ word step ({name})"] = preds
        res["variants"][name] = {"chosen_weight": pick}

    def scores(preds):
        out_ = {}
        groups = signers + ["all", "2-3 letters", "4-5 letters", "6+ letters"]
        for g in groups:
            idx = [i for i in range(len(truths)) if g == "all" or signer_of[i] == g or _length_group(truths[i]) == g]
            sc = M.score([truths[i] for i in idx], [preds[i] for i in idx])
            out_[g] = {k: sc[k] for k in ("cer", "word_acc", "n")}
        return out_

    res["scores"] = {m: scores(p) for m, p in methods.items()}
    broke = [i for i in range(len(truths))
             if prev["predictions"][i]["beam"] == truths[i] and prev["predictions"][i]["beam_lm"] != truths[i]]
    res["letter_model_broke"] = [{"word": truths[i], "signer": signer_of[i], "beam_lm": base[i],
                                  **{m: p[i] for m, p in methods.items() if m.startswith("+")}} for i in broke]
    res["predictions"] = [{"word": truths[i], "signer": signer_of[i], **{m: p[i] for m, p in methods.items()}}
                          for i in range(len(truths))]
    with open(os.path.join("results", f"{out}.json"), "w") as f:
        json.dump(res, f, indent=1)
    write_markdown(res, os.path.join("results", f"{out}.md"))
    log(open(os.path.join("results", f"{out}.md")).read())
    log(f"Wrote results/{out}.md and .json ({time.time() - start:.0f}s)")
    return res


def write_markdown(res, path):
    pct = lambda x: f"{100 * x:.1f}%"
    first = next(iter(res["scores"].values()))
    signers = [g for g in first if g not in ("all", "2-3 letters", "4-5 letters", "6+ letters")]
    cols = signers + ["all", "2-3 letters", "4-5 letters", "6+ letters"]
    L_ = [f"# Word-frequency step on top of the letter language model ({res['date']})", "",
          f"Sign model `models/{res['model']}_<signer>.pt` (each held-out signer decoded by the model that never saw "
          f"them). Candidates: top {res['top_k']} from beam search + letter language model, with each signer's setting "
          f"from `results/{res['lm_results']}.json`. Each candidate gets + weight × its Zipf frequency (`wordfreq`).",
          "", "The word weight is chosen for each held-out signer from " + ", ".join(map(str, res["weights"]))
          + " using only the other two signers: " + "; ".join(
              f"{n}: " + ", ".join(f"{s} {w}" for s, w in v["chosen_weight"].items()) for n, v in res["variants"].items())
          + ". *Without our 55 words* removes them from the frequency list (all 55 are common English words, so "
          "keeping them flatters the step).", "",
          "| Decoding | " + " | ".join(cols) + " | Word acc (all) |", "|---" * (len(cols) + 2) + "|"]
    for m, sc in res["scores"].items():
        L_.append(f"| {m} | " + " | ".join(pct(sc[g]["cer"]) for g in cols) + f" | {pct(sc['all']['word_acc'])} |")
    L_ += ["", "CER (lower is better). Signer columns are held-out signers; the last three group words by length.", ""]
    if res["letter_model_broke"]:
        names = [m for m in res["scores"] if m.startswith("+")]
        L_ += ["## Words the letter language model broke (right with plain beam search, wrong with it)", "",
               "| Word | Signer | + language model | " + " | ".join(names) + " |", "|---" * (3 + len(names)) + "|"]
        for r in res["letter_model_broke"]:
            L_.append(f"| {r['word']} | {r['signer']} | {r['beam_lm'] or '∅'} | " + " | ".join(r[n] or "∅" for n in names) + " |")
    with open(path, "w") as f:
        f.write("\n".join(L_) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="step5_speed")
    p.add_argument("--lm-results", required=True, help="results/<name>.json from lm_decode.py for the same model")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    run(a.model, a.lm_results, a.out)


if __name__ == "__main__":
    main()
