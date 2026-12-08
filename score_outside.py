"""
Scores the final models ONCE on the outside signers (Step 11): people who never trained the model, signing
word_list_outside.txt one clip per word. This is the project's final, fully fair test.

  python score_outside.py --check   -> lists the clips found (who, which words, hand seen %); scores nothing
  python score_outside.py           -> scores them; writes results/step11_outside.md and .json

Each clip is decoded by each of the 3 final models (models/step10*_final.pt: Kaggle pretraining + all three of us)
with greedy decoding, plain beam search, and beam search + the letter language model at the live app's setting
(predict_live_ctc.LM_WEIGHT / LM_BONUS, fixed in Step 10 before this test). Scores are reported as the mean and
range over the 3 models, for all clips, per outside signer, and for known words (in word_list.txt, so the model
trained on them from us) vs new words (never trained on). Clips are scored as recorded, the same way as every
held-out-signer number in results/.

Scored once: it refuses to overwrite results/<out>.json, so nothing can be tuned on these people afterwards.
Tests: python test_score_outside.py
"""
import argparse
import json
import os
from datetime import date
import numpy as np
import dataset as D
import metrics as M
from collect_sequences import OUTSIDE_DIR, TEAM, load_word_list

FINAL_MODELS = ["models/step10_final.pt", "models/step10_seed1_final.pt", "models/step10_seed2_final.pt"]
OUTSIDE_WORDS = "word_list_outside.txt"
METHODS = ("Greedy", "Beam search", "Beam search + language model")
RESULTS_DIR = "./results"


def check_clips(clips, outside_words):
    """Problems that must be fixed before scoring (empty list = ready)."""
    problems = []
    if not clips:
        problems.append("no clips found")
    team = sorted({c.signer for c in clips if c.signer in TEAM})
    if team:
        problems.append(f"team members' clips are in the outside folder: {', '.join(team)}")
    odd = sorted({c.word for c in clips if c.word not in outside_words})
    if odd:
        problems.append(f"words not on {OUTSIDE_WORDS}: {', '.join(odd)}")
    return problems


def group_index(truths, signers, known_words):
    """{group name: clip indices}: all, each signer, known words, new words (empty groups left out)."""
    groups = {"all": list(range(len(truths)))}
    for s in sorted(set(signers)):
        groups[s] = [i for i, g in enumerate(signers) if g == s]
    groups["known words"] = [i for i, t in enumerate(truths) if t in known_words]
    groups["new words"] = [i for i, t in enumerate(truths) if t not in known_words]
    return {k: v for k, v in groups.items() if v}


def summarize(truths, signers, known_words, preds):
    """
    preds: {model path: {method: [prediction per clip]}}.
    -> {method: {group: {"cer": [per model], "word_acc": [...], "cer_mean", "cer_min", "cer_max", "word_acc_mean", "n"}}}
    """
    groups = group_index(truths, signers, known_words)
    out = {}
    for m in METHODS:
        out[m] = {}
        for g, idx in groups.items():
            per = [M.score([truths[i] for i in idx], [p[m][i] for i in idx]) for p in preds.values()]
            cer, acc = [s["cer"] for s in per], [s["word_acc"] for s in per]
            out[m][g] = {"cer": cer, "word_acc": acc, "cer_mean": float(np.mean(cer)), "cer_min": min(cer),
                         "cer_max": max(cer), "word_acc_mean": float(np.mean(acc)), "n": len(idx)}
    return out


def decode_all(clips, model_paths, lm, weight, bonus):
    """{model path: {method: [prediction per clip]}}."""
    import torch
    import decode as DEC
    import lm_decode as LD
    import model_ctc as MC
    preds = {}
    for path in model_paths:
        model, stats, info = MC.load_model(path)
        fps = info.get("config", {}).get("fps", 15.0)
        got = {m: [] for m in METHODS}
        for c in clips:
            x = torch.from_numpy(MC.clip_inputs(D.resample(c, fps), *stats)).unsqueeze(0)
            with torch.no_grad():
                lp = model(x, torch.tensor([x.shape[1]]))[0]
            got["Greedy"].append(MC.greedy_decode(lp))
            lp = lp.double().numpy()
            got["Beam search"].append(DEC.beam_search(lp)[0][0])
            got["Beam search + language model"].append(LD.lm_beam_search(lp, lm, weight, bonus, prune=LD.PRUNE)[0][0])
        preds[path] = got
    return preds


def run(root=OUTSIDE_DIR, out="step11_outside", models=FINAL_MODELS, lm_path=None, log=print, results_dir=RESULTS_DIR):
    import lm as L
    import predict_live_ctc as PL
    json_path = os.path.join(results_dir, f"{out}.json")
    if os.path.exists(json_path):
        raise SystemExit(f"{json_path} already exists: the outside signers are scored once. "
                         "(To score a different set of clips on purpose, use a new --out name.)")
    missing = [p for p in models if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"Missing {', '.join(missing)}: unzip SignSense_models_step10.zip into models/")
    clips = D.load_clips(root)
    outside = load_word_list(OUTSIDE_WORDS)
    problems = check_clips(clips, outside)
    if problems:
        raise SystemExit("Not scoring: " + "; ".join(problems))
    known = set(load_word_list("word_list.txt"))
    lm = L.CharLM.load(lm_path or L.DEFAULT_PATH)
    log(f"Scoring {len(clips)} clips from {len(D.signers(clips))} outside signers with {len(models)} models")
    preds = decode_all(clips, models, lm, PL.LM_WEIGHT, PL.LM_BONUS)
    truths, signers = [c.word for c in clips], [c.signer for c in clips]
    res = {"date": date.today().isoformat(), "models": list(models), "lm": lm_path or L.DEFAULT_PATH,
           "lm_setting": [PL.LM_WEIGHT, PL.LM_BONUS], "n_clips": len(clips), "signers": sorted(set(signers)),
           "known_words": sorted(known & set(truths)), "new_words": sorted(set(truths) - known),
           "scores": summarize(truths, signers, known, preds),
           "predictions": [{"path": c.path, "word": c.word, "signer": c.signer,
                            "hand_pct": float(c.mask.mean()),
                            **{f"{m} ({os.path.basename(p)})": preds[p][m][i] for p in models for m in METHODS}}
                           for i, c in enumerate(clips)]}
    os.makedirs(results_dir, exist_ok=True)
    with open(json_path, "w") as f:
        json.dump(res, f, indent=1)
    md = os.path.join(results_dir, f"{out}.md")
    write_markdown(res, md)
    log(open(md).read())
    log(f"Wrote {md} and {json_path}")
    return res


def write_markdown(res, path):
    pct = lambda x: f"{100 * x:.1f}%"
    sc = res["scores"]
    lm_m = "Beam search + language model"
    groups = list(sc[lm_m])
    L_ = [f"# Outside-signer test ({res['date']})", "",
          f"{res['n_clips']} clips (one per word) from {len(res['signers'])} people outside the team, who never trained "
          "the model. Each clip decoded by the 3 final models "
          f"({', '.join('`' + os.path.basename(m) + '`' for m in res['models'])}); mean over the 3, range in brackets. "
          f"Language model setting {tuple(res['lm_setting'])}, fixed in Step 10 before this test. Lower CER is better.", "",
          "| Decoding | CER (range over models) | Words fully right | Known words: CER | New words: CER |",
          "|---|---|---|---|---|"]
    for m in METHODS:
        a = sc[m]["all"]
        kn = pct(sc[m]["known words"]["cer_mean"]) if "known words" in sc[m] else "-"
        nw = pct(sc[m]["new words"]["cer_mean"]) if "new words" in sc[m] else "-"
        L_.append(f"| {m} | **{pct(a['cer_mean'])}** ({pct(a['cer_min'])}-{pct(a['cer_max'])}) "
                  f"| {pct(a['word_acc_mean'])} | {kn} | {nw} |")
    L_ += ["", f"Known words ({len(res['known_words'])}): {', '.join(res['known_words'])}. "
           f"New words ({len(res['new_words'])}): {', '.join(res['new_words'])}.", "",
           "## By person and word group (beam search + language model)", "",
           "| Group | Clips | CER (range over models) | Words fully right |", "|---|---|---|---|"]
    for g in groups:
        v = sc[lm_m][g]
        L_.append(f"| {g} | {v['n']} | {pct(v['cer_mean'])} ({pct(v['cer_min'])}-{pct(v['cer_max'])}) "
                  f"| {pct(v['word_acc_mean'])} |")
    first = os.path.basename(res["models"][0])
    L_ += ["", f"## Every clip (`{first}`)", "",
           "| Signer | Word | Hand seen | Greedy | Beam search | + language model |", "|---|---|---|---|---|---|"]
    for p in res["predictions"]:
        L_.append(f"| {p['signer']} | {p['word']} | {100 * p['hand_pct']:.0f}% | {p[f'Greedy ({first})'] or '∅'} "
                  f"| {p[f'Beam search ({first})'] or '∅'} | {p[f'{lm_m} ({first})'] or '∅'} |")
    with open(path, "w") as f:
        f.write("\n".join(L_) + "\n")


def show_clips(root=OUTSIDE_DIR, log=print):
    """--check: what has been recorded so far, and anything that would stop scoring."""
    clips = D.load_clips(root) if os.path.isdir(root) else []
    outside = load_word_list(OUTSIDE_WORDS)
    for s in sorted({c.signer for c in clips}):
        mine = [c for c in clips if c.signer == s]
        missing = [w for w in outside if w not in {c.word for c in mine}]
        low = [f"{c.word} ({100 * c.mask.mean():.0f}%)" for c in mine if c.mask.mean() < 0.5]
        log(f"{s}: {len(mine)} clips" + (f"; missing {', '.join(missing)}" if missing else "; all words")
            + (f"; hand seen in under half the frames: {', '.join(low)}" if low else ""))
    problems = check_clips(clips, outside)
    log("Ready to score." if not problems else "Not ready: " + "; ".join(problems))
    return problems


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=OUTSIDE_DIR, help=f"outside signers' clips (default {OUTSIDE_DIR})")
    p.add_argument("--out", default="step11_outside", help="results/<out>.md and .json (never overwritten)")
    p.add_argument("--check", action="store_true", help="list the recorded clips; score nothing")
    a = p.parse_args()
    if a.check:
        show_clips(a.dir)
    else:
        run(a.dir, a.out)


if __name__ == "__main__":
    main()
