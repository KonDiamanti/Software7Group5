## Main table (jackhhao test split: 139 jailbreaks, 123 harmless prompts)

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

## Score breakdown (points per part, balanced weights)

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

## Shared attack database: recognising edited copies of known attacks

| # | Method | Exact copy % | Typo % | Synonym % | Wrapped % | Unseen attack % | False alarm % | Lookup ms | Bytes per row | Words recoverable % | Score |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | SimHash 64-bit (4-letter pieces) | 100.0 | 89.9 | 62.8 | 45.6 | 9.9 | 0.7 | 0.48 | 245 | 1.3 | **77.2** |
| 2 | SimHash 64-bit (3-word pieces) | 100.0 | 76.7 | 61.4 | 59.2 | 9.4 | 1.1 | 0.23 | 245 | n/a | **74.4** |
| 3 | Embedding (WordLlama 256-d) | 100.0 | 93.9 | 89.2 | 68.2 | 25.2 | 1.1 | 0.42 | 1508 | 28.1 | **66.8** |
| 4 | SHA-256 (exact) | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.12 | 245 | 0.0 | **59.1** |
