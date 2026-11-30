"""
Tests for wordlm.py (Step 9): re-ranking beam search's candidate words by how common they are in English.
Made-up frequency tables, so no data, sign model or webcam needed (one check uses the real wordfreq list).
Run: python test_wordlm.py
"""
import wordlm as WL


def check(name, got, want):
    ok = got == want
    print(f"{'ok  ' if ok else 'FAIL'} {name}: got {got!r}, want {want!r}")
    return ok


# Zipf scale: 0 = unknown, about 3 = rare, 5 = common, 7 = very common ("the", "I")
table = {"CAT": 4.8, "FAT": 3.0, "THIS": 6.5, "MY": 6.6, "MAY": 6.0, "BOOK": 5.4}
wf = WL.WordFreq(lookup=lambda w: table.get(w, 0.0))
results = []

# --- the frequency lookup ---
results.append(check("known word gets its frequency", wf.zipf("CAT"), 4.8))
results.append(check("unknown word (a name) gets 0, not an error", wf.zipf("THURUSHI"), 0.0))
results.append(check("empty word gets 0", wf.zipf(""), 0.0))
no_ours = WL.WordFreq(lookup=lambda w: table.get(w, 0.0), exclude=["cat", "BOOK"])
results.append(check("excluded words (our 55) count as unknown", (no_ours.zipf("CAT"), no_ours.zipf("BOOK")), (0.0, 0.0)))
results.append(check("other words unaffected by the exclusion", no_ours.zipf("FAT"), 3.0))

# --- re-ranking: score + weight * frequency ---
close = [("FAT", -5.0), ("CAT", -5.1)]  # the sign + letter models barely prefer FAT
results.append(check("a much more common word wins a close call", WL.rerank(close, wf, weight=1.0)[0][0], "CAT"))
results.append(check("weight 0 changes nothing (same words, same scores)", WL.rerank(close, wf, weight=0.0), close))
results.append(check("re-ranked output is best first",
                     [s for _, s in WL.rerank(close, wf, 1.0)] == sorted([s for _, s in WL.rerank(close, wf, 1.0)], reverse=True), True))
clear_name = [("THURUSHI", -2.0), ("THIS", -20.0)]  # clearly signed name vs a common word the signs don't support
results.append(check("a clearly signed name not in the list survives", WL.rerank(clear_name, wf, weight=1.0)[0][0], "THURUSHI"))
results.append(check("a lone unknown word survives", WL.rerank([("THURUSHI", -9.0)], wf, weight=3.0)[0][0], "THURUSHI"))
results.append(check("re-ranking keeps every candidate", len(WL.rerank(clear_name, wf, 1.0)), 2))
results.append(check("empty candidate list stays empty", WL.rerank([], wf, 1.0), []))

# --- the weight grid is fixed in the code and includes 'off' ---
results.append(check("weight grid includes 0 (word step off)", 0.0 in WL.WEIGHTS, True))

# --- the real word list (wordfreq): spelling mistakes are rare or unknown ---
real = WL.WordFreq()
results.append(check("real list: BOOK is common, BOOOK unknown", (real.zipf("BOOK") > 4, real.zipf("BOOOK")), (True, 0.0)))
results.append(check("real list: MY beats MAY, YES beats YESS",
                     (real.zipf("MY") > real.zipf("MAY"), real.zipf("YES") > real.zipf("YESS")), (True, True)))

print("\nPASS: all wordlm tests passed" if all(results) else "\nFAIL: some wordlm tests failed")
