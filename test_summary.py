"""
Tests for summary.py: the one-table summary of every step, read from results/*.json.
Fake result files in a temp folder: no real results needed. Run: python test_summary.py
"""
import json
import os
import tempfile
import summary as S


def check(name, got, want):
    ok = got == want
    print(f"{'ok  ' if ok else 'FAIL'} {name}: got {got!r}, want {want!r}")
    return ok


results = []

# --- reading values out of nested result files ---
d = {"scores": {"all": {"cer": 0.25, "word_acc": 0.4}}}
results.append(check("get follows a key path", S.get(d, ("scores", "all", "cer")), 0.25))

with tempfile.TemporaryDirectory() as root:
    def write(name, cer, acc, new=None):
        res = {"scores": {"all": {"cer": cer, "word_acc": acc}}}
        if new is not None:
            res["new_words"] = {"held_out_signer_new_words": {"cer": new}}
        json.dump(res, open(os.path.join(root, f"{name}.json"), "w"))

    write("run", 0.20, 0.40, new=0.30)
    write("run_seed1", 0.30, 0.20, new=0.40)
    write("new", 0.0, 0.0, new=0.30)
    write("new_seed1", 0.0, 0.0, new=0.40)
    row = {"label": "LSTM", "step": "4", "files": ["run", "run_seed1"],
           "cer": ("scores", "all", "cer"), "acc": ("scores", "all", "word_acc"),
           "new": {"files": ["new", "new_seed1"], "path": ("new_words", "held_out_signer_new_words", "cer")}}
    v = S.row_values(row, root)
    results.append(check("CER is the mean over runs", round(v["cer"], 4), 0.25))
    results.append(check("word accuracy is the mean over runs", round(v["acc"], 4), 0.30))
    results.append(check("number of runs is reported", v["runs"], 2))
    results.append(check("CER range over runs", (round(v["cer_min"], 4), round(v["cer_max"], 4)), (0.2, 0.3)))
    results.append(check("new-word CER is the mean of its own runs", round(v["new"], 4), 0.35))
    results.append(check("a row without new-word runs has none", S.row_values({**row, "new": None}, root)["new"], None))

    table = S.build_table([row], root)
    results.append(check("the table has a row for each step", "| 4 | LSTM |" in table, True))
    results.append(check("the table shows mean CER and its range", "25.0% (20.0–30.0%)" in table, True))

    try:
        S.build_table([{**row, "files": ["run", "missing_run"]}], root)
        results.append(check("a missing result file stops with an error", "no error", "SystemExit"))
    except SystemExit as e:
        results.append(check("a missing result file stops with an error", "SystemExit", "SystemExit"))
        results.append(check("the error names the missing file", "missing_run.json" in str(e), True))

# --- the real table definition covers every step, in order ---
results.append(check("rows go from the static baseline to the word step",
                     (S.ROWS[0]["step"], S.ROWS[-1]["label"].startswith("+ word")), ("3", True)))
results.append(check("every multi-run row has 3 runs", all(len(r["files"]) == 3 for r in S.ROWS + S.KAGGLE_ROWS
                                                           if r["files"] != ["baseline"]), True))
results.append(check("the Kaggle comparison has the same decoding with and without Kaggle",
                     len(S.KAGGLE_ROWS) % 2 == 0 and all("Kaggle" in r["label"] for r in S.KAGGLE_ROWS), True))

print("\nPASS: all summary tests passed" if all(results) else "\nFAIL: some summary tests failed")
