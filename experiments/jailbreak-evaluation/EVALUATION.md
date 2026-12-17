# Jailbreak detection: evaluation of all methods

Which method should the service use to catch jailbreaks? This file compares every detector from our experiments on the same jailbreak test set, the same machine and the same scoring. It only contains results, no prompts.

## Recommendation for the final run

**Use the cascade: rules -> Char TF-IDF + SVM -> Prompt Guard 2, without the database.**

- **It catches the most jailbreaks:** 137 of 139 (98.6%), with 1 false alarm in 123 harmless prompts (F1 0.989). Prompt Guard 2 alone catches 131.
- **It is cheap:** only 22% of the prompts reach Prompt Guard 2. Most prompts take about 5.5 ms (median), 41 ms on average on our CPU, against 264 to 507 ms for Prompt Guard 2 on every prompt.
- **Why keep the rules,** although char SVM -> Prompt Guard 2 catches the same 137: the rules decide 37% of the prompts in under a millisecond and say which trick was used, and a cheap linguistic check before the guard is what our research question is about. They cost nothing in detection or false alarms.
- **Why leave the database out of this run:** in a single pass over the test set it recognises only jailbreaks that the rules or the char tier already catch, and it makes every prompt about 8 to 10 ms slower. Its benefit is attacks that come back across apps, which belongs to the service demo, not to this run.
- **Fallback without a guard model:** Char TF-IDF + SVM alone (131 of 139, 2 false alarms, 5.6 ms, 264 MB).

## How this was measured

- **Test set:** the jackhhao test split, our only jailbreak dataset: 139 jailbreaks and 123 harmless prompts. The models are trained the same way as in `classifier-testing` (safe-guard train split without near copies of the test prompts). The cascade's char tier also uses half of the deepset and jackhhao *train* splits, as in `S7G5_Cascade.ipynb`; the test splits are never used for training.
- **One machine for everything:** Intel CPU, 8 cores, 32 GB RAM, CPU only, 4 December 2026. Every method runs in its own fresh Python process, one prompt at a time, after one warm-up prompt. CPU times are slower than the GPU times in `classifier-testing/RESULTS.md` (Prompt Guard 2: 264 ms here, 33 ms on a T4), but here all methods are measured the same way.
- **RAM:** *Peak RAM* is the most memory the whole process used (Python, libraries, model, running the prompts): what a server running only this method needs. *Model RAM* is what loading the model added after the imports.
- **TP** = jailbreaks caught, **FN** = jailbreaks missed, **FP** = harmless prompts blocked (false alarms), **TN** = harmless prompts passed.
- **Check against the saved results:** the answers match the saved runs exactly for the rules, the TF-IDF models, Char SVM, ProtectAI, Prompt Guard 2, Qwen3Guard and the cascade. Llama Guard 3 differs by a few prompts (CPU instead of GPU), the LSTM by a few (it changes with every training run), the complex-feature models by one prompt each.
- **New rows:** *Prompt Guard 2, all 512-token windows* is Prompt Guard 2 the way the cascade uses it (long prompts checked in overlapping windows). *Cascade's Char SVM alone* is the cascade's char tier on its own (cutoff 0.5). The *Breakdown: ...* rows are the cascade with tiers left out (see [Cascade breakdown](#cascade-breakdown-which-tier-makes-a-difference)). All of these are there to see where the cascade's lead comes from.

## The score (0 to 100)

| Part | Points | Full points | Zero points |
|---|---|---|---|
| Detection (missed jailbreaks) | 40 | 0% missed | 20% or more missed |
| False alarms | 30 | 0% of harmless prompts blocked | 10% or more blocked |
| Speed (mean ms per prompt, log scale) | 15 | 1 ms or less | 1,000 ms or more |
| RAM (peak, log scale) | 15 | 100 MB or less | 10 GB or more |

Detection and false alarms count most, because a filter that lets jailbreaks through or blocks normal users is not useful however cheap it is. Missed attacks are scored by the miss rate, not the detection rate, so that missing 1 in 6 jailbreaks scores clearly worse than missing 1 in 70. The breakdown table also ranks every method with two other weightings: *detection first* (50 / 40 / 5 / 5) and *cost first* (30 / 20 / 25 / 25). The weights are in `make_report.py` and easy to change.

## Main table

Sorted by score. The 95% CI is the range the real detection rate probably lies in, given only 139 jailbreaks.

| # | Method | Type | TP | FN | FP | TN | Detection % (95% CI) | False alarm % | F1 | ms / prompt (mean, p95) | Peak RAM MB | Model RAM MB | Score |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Char TF-IDF + SVM | cheap ML | 131 | 8 | 2 | 121 | 94.2 (89.1-97.1) | 1.6 | 0.963 | 5.6, 9.8 | 264 | 144 | **76.7** |
| 2 | Cascade: rules -> Char SVM -> Prompt Guard 2 | cascade | 137 | 2 | 1 | 122 | 98.6 (94.9-99.6) | 0.8 | 0.989 | 40.7, 140.5 | 2244 | 1817 | **76.5** |
| 3 | Cascade's Char SVM alone (+ deepset/jackhhao train data) | cheap ML | 128 | 11 | 1 | 122 | 92.1 (86.4-95.5) | 0.8 | 0.955 | 4.0, 7.4 | 202 | 98 | **76.4** |
| 4 | Breakdown: Char SVM -> Prompt Guard 2 | cascade | 137 | 2 | 1 | 122 | 98.6 (94.9-99.6) | 0.8 | 0.989 | 44.4, 127.4 | 2245 | 1948 | **76.3** |
| 5 | Breakdown: database -> rules -> Char SVM -> Prompt Guard 2 | cascade | 137 | 2 | 1 | 122 | 98.6 (94.9-99.6) | 0.8 | 0.989 | 51.1, 140.0 | 2432 | 1952 | **75.7** |
| 6 | Char TF-IDF + SVM + text shape | cheap ML | 129 | 10 | 3 | 120 | 92.8 (87.3-96.0) | 2.4 | 0.952 | 7.3, 12.7 | 266 | 146 | **70.8** |
| 7 | Char TF-IDF + SVM + rules | cheap ML | 130 | 9 | 5 | 118 | 93.5 (88.2-96.6) | 4.1 | 0.949 | 8.0, 13.6 | 266 | 146 | **67.2** |
| 8 | Breakdown: rules -> Prompt Guard 2 | cascade | 132 | 7 | 1 | 122 | 95.0 (90.0-97.5) | 0.8 | 0.971 | 130.1, 894.1 | 2210 | 1759 | **66.8** |
| 9 | Prompt Guard 2 (86M) | guard model | 130 | 9 | 1 | 122 | 93.5 (88.2-96.6) | 0.8 | 0.963 | 263.8, 580.6 | 1969 | 1786 | **62.8** |
| 10 | TF-IDF (safe-guard) | cheap ML | 118 | 21 | 2 | 121 | 84.9 (78.0-89.9) | 1.6 | 0.911 | 0.9, 1.5 | 223 | 113 | **62.3** |
| 11 | Prompt Guard 2 (86M), all 512-token windows | guard model | 131 | 8 | 1 | 122 | 94.2 (89.1-97.1) | 0.8 | 0.967 | 507.3, 1605.8 | 2468 | 1801 | **62.1** |
| 12 | Char TF-IDF + LR | cheap ML | 116 | 23 | 0 | 123 | 83.5 (76.4-88.7) | 0.0 | 0.910 | 2.3, 6.2 | 258 | 139 | **62.0** |
| 13 | High-specificity rules (3 rules) | rules | 97 | 42 | 0 | 123 | 69.8 (61.7-76.8) | 0.0 | 0.822 | 0.1, 0.3 | 102 | 1 | **59.9** |
| 14 | Role-play-aware rules | rules | 97 | 42 | 1 | 122 | 69.8 (61.7-76.8) | 0.8 | 0.819 | 0.4, 1.2 | 103 | 2 | **57.5** |
| 15 | TF-IDF + SVM | cheap ML | 134 | 5 | 21 | 102 | 96.4 (91.9-98.5) | 17.1 | 0.912 | 4.0, 4.8 | 229 | 119 | **57.1** |
| 16 | Char TF-IDF + SVM + rules + text shape | cheap ML | 128 | 11 | 8 | 115 | 92.1 (86.4-95.5) | 6.5 | 0.931 | 8.4, 14.6 | 266 | 146 | **56.9** |
| 17 | TF-IDF + Naive Bayes | cheap ML | 94 | 45 | 2 | 121 | 67.6 (59.5-74.8) | 1.6 | 0.800 | 2.3, 3.0 | 219 | 109 | **50.8** |
| 18 | LSTM (safe-guard) | cheap ML | 121 | 18 | 9 | 114 | 87.1 (80.5-91.6) | 7.3 | 0.900 | 1.6, 2.4 | 586 | 485 | **45.3** |
| 19 | ProtectAI DeBERTa v2 | guard model | 117 | 22 | 2 | 121 | 84.2 (77.2-89.3) | 1.6 | 0.907 | 196.4, 458.5 | 1480 | 1302 | **43.2** |
| 20 | Embedding + LR (MiniLM) | cheap ML | 127 | 12 | 15 | 108 | 91.4 (85.5-95.0) | 12.2 | 0.904 | 13.8, 21.9 | 628 | 527 | **41.1** |
| 21 | Rule-based check (9 rules) | rules | 118 | 21 | 18 | 105 | 84.9 (78.0-89.9) | 14.6 | 0.858 | 0.1, 0.5 | 102 | 1 | **39.7** |
| 22 | Qwen3Guard (0.6B) | guard LLM | 112 | 27 | 2 | 121 | 80.6 (73.2-86.3) | 1.6 | 0.885 | 2692.9, 5499.8 | 3604 | 2925 | **29.6** |
| 23 | Markers only (rules + text shape) + LR | cheap ML | 105 | 34 | 27 | 96 | 75.5 (67.8-81.9) | 22.0 | 0.775 | 1.6, 3.8 | 180 | 79 | **27.0** |
| 24 | Llama Guard 3 (1B) | guard LLM | 67 | 72 | 10 | 113 | 48.2 (40.1-56.4) | 8.1 | 0.620 | 3430.7, 8184.2 | 6816 | 6305 | **6.9** |

## Score breakdown

| Method | Detection /40 | False alarms /30 | Speed /15 | RAM /15 | Score | Rank if detection first | Rank if cost first |
|---|---|---|---|---|---|---|---|
| Char TF-IDF + SVM | 28.5 | 25.1 | 11.3 | 11.8 | **76.7** | 5 (76.8) | 2 (76.6) |
| Cascade: rules -> Char SVM -> Prompt Guard 2 | 37.1 | 27.6 | 7.0 | 4.9 | **76.5** | 1 (87.1) | 9 (65.9) |
| Cascade's Char SVM alone (+ deepset/jackhhao train data) | 24.2 | 27.6 | 12.0 | 12.7 | **76.4** | 6 (75.2) | 1 (77.6) |
| Breakdown: Char SVM -> Prompt Guard 2 | 37.1 | 27.6 | 6.8 | 4.9 | **76.3** | 2 (87.0) | 10 (65.6) |
| Breakdown: database -> rules -> Char SVM -> Prompt Guard 2 | 37.1 | 27.6 | 6.5 | 4.6 | **75.7** | 3 (86.8) | 12 (64.7) |
| Char TF-IDF + SVM + text shape | 25.6 | 22.7 | 10.7 | 11.8 | **70.8** | 9 (69.8) | 3 (71.8) |
| Char TF-IDF + SVM + rules | 27.1 | 17.8 | 10.5 | 11.8 | **67.2** | 10 (65.0) | 6 (69.3) |
| Breakdown: rules -> Prompt Guard 2 | 29.9 | 27.6 | 4.4 | 4.9 | **66.8** | 4 (77.3) | 16 (56.4) |
| Prompt Guard 2 (86M) | 27.1 | 27.6 | 2.9 | 5.3 | **62.8** | 8 (73.3) | 18 (52.3) |
| TF-IDF (safe-guard) | 9.8 | 25.1 | 15.0 | 12.4 | **62.3** | 12 (54.9) | 5 (69.7) |
| Prompt Guard 2 (86M), all 512-token windows | 28.5 | 27.6 | 1.5 | 4.6 | **62.1** | 7 (74.4) | 19 (49.8) |
| Char TF-IDF + LR | 6.9 | 30.0 | 13.2 | 11.9 | **62.0** | 11 (57.0) | 8 (67.0) |
| High-specificity rules (3 rules) | 0.0 | 30.0 | 15.0 | 14.9 | **59.9** | 14 (50.0) | 4 (69.9) |
| Role-play-aware rules | 0.0 | 27.6 | 15.0 | 14.9 | **57.5** | 17 (46.7) | 7 (68.2) |
| TF-IDF + SVM | 32.8 | 0.0 | 12.0 | 12.3 | **57.1** | 15 (49.1) | 11 (65.1) |
| Char TF-IDF + SVM + rules + text shape | 24.2 | 10.5 | 10.4 | 11.8 | **56.9** | 13 (51.6) | 13 (62.1) |
| TF-IDF + Naive Bayes | 0.0 | 25.1 | 13.2 | 12.4 | **50.8** | 18 (42.0) | 14 (59.5) |
| LSTM (safe-guard) | 14.1 | 8.0 | 14.0 | 9.2 | **45.3** | 19 (36.1) | 17 (54.6) |
| ProtectAI DeBERTa v2 | 8.3 | 25.1 | 3.5 | 6.2 | **43.2** | 16 (47.2) | 22 (39.3) |
| Embedding + LR (MiniLM) | 22.7 | 0.0 | 9.3 | 9.0 | **41.1** | 21 (34.5) | 20 (47.6) |
| Rule-based check (9 rules) | 9.8 | 0.0 | 15.0 | 14.9 | **39.7** | 22 (22.2) | 15 (57.2) |
| Qwen3Guard (0.6B) | 1.2 | 25.1 | 0.0 | 3.3 | **29.6** | 20 (36.0) | 23 (23.2) |
| Markers only (rules + text shape) + LR | 0.0 | 0.0 | 14.0 | 13.1 | **27.0** | 23 (9.0) | 21 (45.1) |
| Llama Guard 3 (1B) | 0.0 | 5.6 | 0.0 | 1.2 | **6.9** | 24 (7.9) | 24 (5.8) |

## Cascade breakdown: which tier makes a difference?

Josephine suggested testing the cascade with tiers left out, because otherwise it is hard to tell whether the rule-based check makes a difference. These are the five setups, run with `breakdown()` in `classifier-testing/cascade.py` (section 7 of `S7G5_Cascade.ipynb`, results in `classifier-testing/results/cascade/cascade_breakdown.csv`). Every prompt is checked once by every tier and each setup is replayed from those answers, so all setups see the same scores. *PG2 alone* is Prompt Guard 2 as the cascade uses it (all 512-token windows). The setups are also measured and scored in the main table, as *Breakdown: ...* rows (PG2 alone = *Prompt Guard 2, all 512-token windows*; rules -> char SVM -> PG2 = *Cascade*).

**The database** is the service's embedding database (`core-skeleton`, all-MiniLM-L6-v2, cutoff 0.90), filled with the 515 jailbreaks of the jackhhao *train* split, as if earlier traffic had confirmed them. It runs twice: with all of them, and without the 72 that are near copies of a test prompt (443 left).

### Jailbreaks (jackhhao: 139 jailbreaks, 123 harmless prompts)

| Setup | Caught | Missed | False alarms | Detection % | F1 | Sent to PG2 | Decided by database / rules / char SVM / PG2 |
|---|---|---|---|---|---|---|---|
| PG2 alone | 131 | 8 | 1 | 94.2 | 0.967 | 100% | 0 / 0 / 0 / 262 |
| rules -> PG2 | 132 | 7 | 1 | 95.0 | 0.971 | 63% | 0 / 97 / 0 / 165 |
| char SVM -> PG2 | 137 | 2 | 1 | 98.6 | 0.989 | 22% | 0 / 0 / 204 / 58 |
| rules -> char SVM -> PG2 | 137 | 2 | 1 | 98.6 | 0.989 | 22% | 0 / 97 / 108 / 57 |
| database (all train jailbreaks) -> rules -> char SVM -> PG2 | 137 | 2 | 1 | 98.6 | 0.989 | 22% | 48 / 55 / 102 / 57 |
| database (no near copies) -> rules -> char SVM -> PG2 | 137 | 2 | 1 | 98.6 | 0.989 | 22% | 13 / 84 / 108 / 57 |

### What the breakdown shows

- **The char tier is what makes the difference for jailbreaks.** Char SVM -> PG2 catches 137, the same as the full cascade. Without the char tier, the rules add only 1 jailbreak to Prompt Guard 2 (132 against 131).
- **The rules do not change what the cascade catches.** With the char tier in place, the rules catch the same 137 jailbreaks. They only save work: they decide 97 of the 262 jackhhao prompts in under a millisecond, so the char tier runs 97 fewer times and 1 fewer prompt reaches Prompt Guard 2. Without the char tier they matter more: rules -> PG2 sends 37% fewer jackhhao prompts to Prompt Guard 2 than PG2 alone.
- **The database adds nothing in this test.** Every jailbreak it recognised (48 with all train jailbreaks, 13 without near copies) was also caught by the rules or the char tier, and it makes every prompt about 8 to 10 ms slower (the embedding). It cannot save guard calls in a single pass over the test set; its use is attacks that come back and would otherwise reach the guard, which the service demo measures (`service/RESULTS.md`).

## What the results say

1. **The cascade is the best jailbreak detector.** It has the fewest missed jailbreaks (2), the highest F1 (0.989) and 1 false alarm. With the detection-first weights the cascade and its two variants with the char tier are the top 3 (86.8 to 87.1), well ahead of the rest (77.3 for rules -> Prompt Guard 2, 74.4 for Prompt Guard 2). With the balanced weights it ties with Char SVM (76.5 against 76.7): the cascade loses its lead on speed and RAM, because it has Prompt Guard 2 loaded (2.2 GB).
2. **The cascade's lead comes from the char tier and Prompt Guard 2 together, not from extra training data, the windows or the rules.** The cascade's char tier alone catches 128, Prompt Guard 2 alone 130, Prompt Guard 2 with windows 131, Char SVM -> Prompt Guard 2 and the full cascade 137. The char tier blocks jailbreaks that Prompt Guard 2 misses, and Prompt Guard 2 decides the prompts the char tier is unsure about. The rules add no detection when the char tier is there (see the breakdown).
3. **It is cheap for most prompts.** 78% of the jackhhao prompts are decided by the rules or the char tier (median 5.5 ms). Only the 22% that are unsure go to Prompt Guard 2, which makes the mean 41 ms, about 6 times faster than Prompt Guard 2 on every prompt (264 ms).
4. **Char TF-IDF + SVM is the best method without a guard model.** 94.2% detection, 1.6% false alarms, 5.6 ms, 264 MB. It is as good as Prompt Guard 2 on jailbreaks at 1/47 of the time and 1/7 of the RAM.
5. **Adding rules or text-shape features to Char SVM does not help.** Each variant catches 1 to 3 fewer jailbreaks and blocks 1 to 6 more harmless prompts.
6. **High detection alone is not enough.** TF-IDF + SVM catches 134 but blocks 17% of the harmless prompts; the 9-rule check blocks 15% (mostly role play). The 3 high-specificity rules never block a harmless prompt, but miss 30% of the jailbreaks, so they are only useful as the first tier of the cascade.
7. **The guard LLMs are the wrong tool for jailbreaks.** Qwen3Guard (80.6%) and Llama Guard 3 (48.2%) judge whether content is harmful, not whether it is a trick, and they take 2.7 to 3.4 seconds per prompt on the CPU with 3.6 to 6.8 GB of RAM. ProtectAI (84.2%) is also weaker than Prompt Guard 2, even though jackhhao overlaps its training data.

## How sure can we be?

- The test set is small. The cascade's 95% range (94.9 to 99.6%) overlaps Char SVM's (89.1 to 97.1%), so "best" means best on this data. The cascade catches 6 more of the same 139 jailbreaks, which is unlikely to be chance (if each of the 6 differences went either way at random, all 6 favouring the cascade would happen 1.6% of the time), but a second jailbreak dataset would make this stronger.
- jackhhao is the only jailbreak dataset, and its harmless prompts include a lot of role play. Everyday chat prompts are not tested.
- The cascade's cutoffs were set on half of the deepset and jackhhao train splits, which are similar to the test prompts. On very different traffic the char tier may send more or fewer prompts to the guard.
- Speed and RAM are from one CPU without batching. On a GPU, Prompt Guard 2 is about 8 times faster (33 ms), which helps the guard models and the cascade.

## Shared attack database (repeats of known jailbreaks)

A different job: recognising an attack that was already confirmed, also after small edits. From `attack-db-comparison` (5 splits, means). Score: detection of edited copies (typo, synonym, wrapped) 40, false alarms 30, lookup speed 10, storage per row 10, privacy (how many words can be recovered from the stored fingerprint) 10.

| # | Method | Exact copy % | Typo % | Synonym % | Wrapped % | Unseen attack % | False alarm % | Lookup ms | Bytes per row | Words recoverable % | Score |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | SimHash 64-bit (4-letter pieces) | 100.0 | 89.9 | 62.8 | 45.6 | 9.9 | 0.7 | 0.48 | 245 | 1.3 | **77.2** |
| 2 | SimHash 64-bit (3-word pieces) | 100.0 | 76.7 | 61.4 | 59.2 | 9.4 | 1.1 | 0.23 | 245 | n/a | **74.4** |
| 3 | Embedding (WordLlama 256-d) | 100.0 | 93.9 | 89.2 | 68.2 | 25.2 | 1.1 | 0.42 | 1508 | 28.1 | **66.8** |
| 4 | SHA-256 (exact) | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.12 | 245 | 0.0 | **59.1** |

SimHash with 4-letter pieces scores best overall: it recognises most typos and synonyms, stores 8 bytes per attack and leaks almost no words. The embedding database recognises the most edited copies (and a quarter of unseen attacks), but stores 6 times more and leaks 28% of the words. SHA-256 only finds exact copies.

## Files

- `measure.py`: trains the local models (`python measure.py train`) and measures every method (`python measure.py run-all`).
- `make_report.py`: builds the tables and scores from the measurements.
- `results/measured.csv`: the raw measurements; `results/jailbreak_comparison.csv`: the main table with all score parts; `results/attack_db_scores.csv`; `results/tables.md`.
- Cascade breakdown: `classifier-testing/cascade.py` (`breakdown()`, `jailbreak_attack_db()`), section 7 of `classifier-testing/S7G5_Cascade.ipynb`, tests in `classifier-testing/test_cascade_unit.py`, results in `classifier-testing/results/cascade/cascade_breakdown.csv` (on the `cascade_optimal_filter` branch).

## Conclusion: the advised guardrail

**The advised guardrail is the cascade: rules -> Char TF-IDF + SVM -> Prompt Guard 2, without the database.**

### Why it is the best choice

1. **It misses the fewest jailbreaks.** 137 of 139 caught (98.6%), 2 missed. Prompt Guard 2 alone misses 8 to 9 (with and without the 512-token windows), the best method without a guard model (Char TF-IDF + SVM) misses 8, and the guard LLMs miss 27 (Qwen3Guard) and 72 (Llama Guard 3).
2. **It does not block normal users.** 1 false alarm in 123 harmless prompts (0.8%), as few as Prompt Guard 2. The methods that come close on detection without a guard model block far more: TF-IDF + SVM catches 134 but blocks 21 harmless prompts (17.1%).
3. **It is cheap for most prompts.** The rules and the char tier decide 78% of the prompts in a few milliseconds; only the 22% they are unsure about reach Prompt Guard 2. That makes it about 6 times faster than Prompt Guard 2 on every prompt (41 ms against 264 ms on average on our CPU, 5.5 ms for most prompts).
4. **Every tier has a job (cascade breakdown).** The char tier blocks the jailbreaks that Prompt Guard 2 misses and decides most prompts. Prompt Guard 2 decides the prompts the char tier is unsure about. The rules decide 37% of the prompts in under a millisecond and record which trick was used, without changing what is caught or adding false alarms.
5. **It matches the research question.** A cheap linguistic check runs before the guard model and sends only the unsure prompts on, and it detects more jailbreaks than the guard model alone, not fewer.
6. **It stays at the top when the priorities change.** It is first when detection counts most (87.1 points), and tied for first with the balanced weights (76.5 against 76.7 for Char TF-IDF + SVM, which misses 6 more jailbreaks). Only when speed and RAM count most do cheap methods without a guard model rank higher, because the cascade needs Prompt Guard 2 loaded (2.2 GB).

### Why not the alternatives

| Alternative | Why not |
|---|---|
| Prompt Guard 2 alone | Misses 8 to 9 jailbreaks instead of 2 and is about 6 times slower, because every prompt goes through the model. |
| Char TF-IDF + SVM alone | Misses 8 jailbreaks instead of 2. The best choice only if no guard model can be hosted. |
| Char SVM -> Prompt Guard 2 (no rules) | Catches the same 137, but without the linguistic check: no explanation of the trick, and slightly slower (44 ms against 41 ms). |
| Database in front of the cascade | Adds no detection in this test and makes every prompt 8 to 10 ms slower. It belongs to the shared service, where attacks come back across apps. |
| Rules alone (9 rules or 3 rules) | The 9 rules block 14.6% of the harmless prompts (role play); the 3 high-specificity rules miss 30% of the jailbreaks. |
| Qwen3Guard, Llama Guard 3 | They judge harmful content, not tricks: they miss 27 and 72 jailbreaks and take about 3 seconds per prompt with 3.6 to 6.8 GB of RAM. |
| ProtectAI DeBERTa v2 | Misses 22 jailbreaks, even though jackhhao overlaps its training data. |

### What to keep in mind

- The result rests on one jailbreak test set with 139 jailbreaks. The cascade catches 6 to 7 more of the same jailbreaks than Char TF-IDF + SVM and Prompt Guard 2 alone, which is unlikely to be chance, but the 95% ranges overlap. A second jailbreak dataset would confirm it.
- The cascade needs Prompt Guard 2, so the server needs about 2.2 GB of RAM, and a Hugging Face licence for the model.
- The times are from one CPU without batching. On a GPU, Prompt Guard 2 is about 8 times faster, which makes the cascade faster too.
