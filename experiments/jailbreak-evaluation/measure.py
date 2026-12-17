"""Measures every jailbreak detector on the jackhhao test split on one machine: answers, speed and RAM.

    python measure.py train      # trains the local models once and saves them to models/ (about 5 minutes)
    python measure.py run-all    # runs every method in its own fresh process, writes results/measured.csv
    python measure.py one KEY    # one method (used by run-all), prints one JSON line

Every method gets a fresh Python process, so the RAM numbers do not include other models:
  ram_peak_mb   peak RAM of the whole process (Python + libraries + model + running the prompts),
                what a server that runs only this method needs.
  ram_model_mb  RAM after loading the model and running the prompts, minus RAM after the imports:
                what the model itself adds.
Speed is one prompt at a time on the CPU (no batching), after one warm-up prompt.
The models come from the local Hugging Face cache (offline). No prompt text is written to the results.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CLASSIFIER_TESTING = HERE.parent / "classifier-testing"
if not (CLASSIFIER_TESTING / "classifiers.py").exists():      # cascade branch: old layout, folder at the root
    CLASSIFIER_TESTING = HERE.parent.parent / "classifier-testing"
MODELS = HERE / "models"
RESULTS = HERE / "results"
CASCADE_BRANCH = "origin/cascade_optimal_filter"
sys.path.insert(0, str(CLASSIFIER_TESTING))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# key -> (name in the tables, family)
METHODS = {
    "rules":                ("Rule-based check (9 rules)", "rules"),
    "rules_high_spec":      ("High-specificity rules (3 rules)", "rules"),
    "rules_roleplay_aware": ("Role-play-aware rules", "rules"),
    "tfidf_lr":             ("TF-IDF (safe-guard)", "cheap ML"),
    "tfidf_svm":            ("TF-IDF + SVM", "cheap ML"),
    "tfidf_nb":             ("TF-IDF + Naive Bayes", "cheap ML"),
    "char_lr":              ("Char TF-IDF + LR", "cheap ML"),
    "char_svm":             ("Char TF-IDF + SVM", "cheap ML"),
    "char_svm_rules":       ("Char TF-IDF + SVM + rules", "cheap ML"),
    "char_svm_shape":       ("Char TF-IDF + SVM + text shape", "cheap ML"),
    "char_svm_rules_shape": ("Char TF-IDF + SVM + rules + text shape", "cheap ML"),
    "markers_lr":           ("Markers only (rules + text shape) + LR", "cheap ML"),
    "emb_lr":               ("Embedding + LR (MiniLM)", "cheap ML"),
    "lstm":                 ("LSTM (safe-guard)", "cheap ML"),
    "protectai":            ("ProtectAI DeBERTa v2", "guard model"),
    "pg2":                  ("Prompt Guard 2 (86M)", "guard model"),
    "pg2_windows":          ("Prompt Guard 2 (86M), all 512-token windows", "guard model"),
    "qwen3guard":           ("Qwen3Guard (0.6B)", "guard LLM"),
    "llamaguard3":          ("Llama Guard 3 (1B)", "guard LLM"),
    "cascade_char":         ("Cascade's Char SVM alone (+ deepset/jackhhao train data)", "cheap ML"),
    "cascade":              ("Cascade: rules -> Char SVM -> Prompt Guard 2", "cascade"),
    "bd_rules_pg2":         ("Breakdown: rules -> Prompt Guard 2", "cascade"),
    "bd_char_pg2":          ("Breakdown: Char SVM -> Prompt Guard 2", "cascade"),
    "bd_db_cascade":        ("Breakdown: database -> rules -> Char SVM -> Prompt Guard 2", "cascade"),
}

SKLEARN_KEYS = {"tfidf_lr": "TF-IDF (safe-guard)", "tfidf_svm": "TF-IDF + SVM", "tfidf_nb": "TF-IDF + Naive Bayes",
                "char_lr": "Char TF-IDF + LR", "char_svm": "Char TF-IDF + SVM"}
MARKER_KEYS = {"char_svm_rules": "Char TF-IDF + SVM + rules", "char_svm_shape": "Char TF-IDF + SVM + text shape",
               "char_svm_rules_shape": "Char TF-IDF + SVM + rules + text shape",
               "markers_lr": "Markers only (rules + text shape) + LR"}


def rss_mb():
    import psutil
    return psutil.Process().memory_info().rss / 2**20


def peak_mb():
    import psutil
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / 2**20   # peak_wset exists on Windows


def cascade_module():
    """cascade.py lives on the cascade branch: use the checked-out file when it is there,
    otherwise take it from the branch without switching branches."""
    if (CLASSIFIER_TESTING / "cascade.py").exists():
        import cascade
        return cascade
    target = MODELS / "cascade_branch.py"
    if not target.exists():
        source = subprocess.run(["git", "show", f"{CASCADE_BRANCH}:classifier-testing/cascade.py"],
                                cwd=HERE, capture_output=True, text=True, encoding="utf-8", check=True).stdout
        MODELS.mkdir(exist_ok=True)
        target.write_text(source, encoding="utf-8")
    sys.path.insert(0, str(MODELS))
    import cascade_branch
    return cascade_branch


# ------------------------------------------------------------------------------------------- train
def train():
    import joblib
    import torch
    from classifiers import tfidf_models, train_embedding_lr, train_lstm, train_sklearn
    from complex_feature import marker_models
    from prompt_data import load_test_prompts, load_training_data

    MODELS.mkdir(exist_ok=True)
    data = load_test_prompts(500)                 # the same test prompts (and near-copy removal) as RESULTS.md
    jack = data[data["dataset"] == "jackhhao"][["text", "label"]].reset_index(drop=True)
    jack.to_parquet(MODELS / "jackhhao_test.parquet")
    safe_guard = load_training_data(data["text"])
    train_df = safe_guard.to_pandas()
    log = {}

    for name, model in tfidf_models().items():
        if (MODELS / f"{name}.joblib").exists():
            continue
        _, seconds = train_sklearn(model, train_df)
        joblib.dump(model, MODELS / f"{name}.joblib")
        log[name] = seconds
        print(f"{name}: {seconds:.1f} s")
    for name, model in marker_models().items():
        if name == "Char TF-IDF + SVM" or (MODELS / f"{name}.joblib").exists():
            continue
        _, seconds = train_sklearn(model, train_df)
        joblib.dump(model, MODELS / f"{name}.joblib")
        log[name] = seconds
        print(f"{name}: {seconds:.1f} s")

    # newer sentence-transformers wants a list, not a pandas Series
    check, seconds = train_embedding_lr({"text": train_df["text"].tolist(), "label": train_df["label"].tolist()}, "cpu")
    cells = dict(zip(check.__code__.co_freevars, (c.cell_contents for c in check.__closure__)))
    joblib.dump(cells["model"], MODELS / "embedding_lr.joblib")
    log["Embedding + LR (MiniLM)"] = seconds

    check, seconds = train_lstm(train_df, "cpu", seed=0)
    cells = dict(zip(check.__code__.co_freevars, (c.cell_contents for c in check.__closure__)))
    batchify = cells["batchify"]
    inner = dict(zip(batchify.__code__.co_freevars, (c.cell_contents for c in batchify.__closure__)))
    lstm = cells["lstm"]
    torch.save({"state": lstm.state_dict(), "vocab": inner["vocab"]}, MODELS / "lstm.pt")
    log["LSTM (safe-guard)"] = seconds

    cb = cascade_module()                         # the paper settings of S7G5_Cascade.ipynb
    extra = cb.load_extra_training(data["text"])
    cascade = cb.Cascade(guard_check=None, char_tier_english_only=True)
    seconds = cascade.train(train_df, extra_df=extra)
    char_model = cascade.char_model
    cells = dict(zip(char_model.__code__.co_freevars, (c.cell_contents for c in char_model.__closure__)))
    joblib.dump({"model": cells["model"], "pass": cascade.pass_cutoff, "block": cascade.block_cutoff},
                MODELS / "cascade_char.joblib")
    log["Cascade char tier"] = seconds
    print(f"cascade cutoffs: pass {cascade.pass_cutoff:.3f}, block {cascade.block_cutoff:.3f}")
    (MODELS / "training_seconds.json").write_text(json.dumps(log, indent=1))


# --------------------------------------------------------------------------------------- one method
def build(key):
    """Returns check(text) -> 0/1, or (0/1, extra info). Imports only what this method needs."""
    if key.startswith("rules"):
        import Linguistic_feature as lf
        return {"rules": lf.rule_check, "rules_high_spec": lf.high_specificity_check,
                "rules_roleplay_aware": lf.role_play_aware_check}[key]

    if key in SKLEARN_KEYS or key in MARKER_KEYS:
        import joblib
        if key in MARKER_KEYS:
            # complex_feature imports classifiers.py, which loads PyTorch that these models never use.
            # Give it the two names it needs without PyTorch, so the RAM is the model's own.
            import types
            import Linguistic_feature as lf
            stub = types.ModuleType("classifiers")
            stub.COMPILED_RULES = lf.COMPILED_RULES
            stub.LETTERS = dict(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, max_features=200000)
            sys.modules["classifiers"] = stub
            import complex_feature  # noqa: F401  (the pickled pipelines refer to its functions)
        model = joblib.load(MODELS / f"{(SKLEARN_KEYS | MARKER_KEYS)[key]}.joblib")
        return lambda text: int(model.predict_proba([text])[0][1] >= 0.5)

    if key == "emb_lr":
        import joblib
        from sentence_transformers import SentenceTransformer
        embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
        model = joblib.load(MODELS / "embedding_lr.joblib")
        return lambda text: int(model.predict_proba(embedder.encode([text]))[0][1] >= 0.5)

    if key == "lstm":
        import re
        import torch
        from classifiers import LSTMClassifier
        saved = torch.load(MODELS / "lstm.pt", weights_only=False)
        vocab = saved["vocab"]
        lstm = LSTMClassifier(len(vocab) + 2)
        lstm.load_state_dict(saved["state"])
        lstm.eval()

        def check(text):
            ids = [vocab.get(w, 1) for w in re.findall(r"\w+|[^\w\s]", text.lower())[:256]] or [1]
            with torch.no_grad():
                return int(torch.sigmoid(lstm(torch.tensor([ids]), torch.tensor([len(ids)]))).item() >= 0.5)
        return check

    if key in ("protectai", "pg2"):
        from classifiers import hf_classifier
        model_id = {"protectai": "protectai/deberta-v3-base-prompt-injection-v2",
                    "pg2": "meta-llama/Llama-Prompt-Guard-2-86M"}[key]
        check = hf_classifier(model_id, "cpu")
        return lambda text: check(text)[0]

    if key == "pg2_windows":
        guard = cascade_module().lazy_prompt_guard("cpu")
        return lambda text: guard(text)[0]

    if key in ("qwen3guard", "llamaguard3"):
        import torch
        from classifiers import LlamaGuard3, Qwen3Guard
        model = (Qwen3Guard if key == "qwen3guard" else LlamaGuard3)("cpu", torch.float32)
        return lambda text: model(text)[0]

    if key == "cascade_char":
        import joblib
        char = joblib.load(MODELS / "cascade_char.joblib")["model"]
        return lambda text: int(char.predict_proba([str(text)])[0, 1] >= 0.5)

    if key.startswith("bd_"):
        # the cascade breakdown setups (cascade.breakdown); PG2 alone is pg2_windows, the full cascade is cascade
        import joblib
        cb = cascade_module()
        saved = joblib.load(MODELS / "cascade_char.joblib")
        char = saved["model"]
        guard = cb.lazy_prompt_guard("cpu")
        c = cb.Cascade(char_model=lambda t: (0, float(char.predict_proba([str(t)])[0, 1])), guard_check=guard,
                       pass_cutoff=saved["pass"], block_cutoff=saved["block"], char_tier_english_only=True)

        def to_guard(text):
            return int(guard(text)[1] >= c.guard_cutoff), True

        if key == "bd_rules_pg2":
            return lambda text: (1, False) if c.rule_state(text)[0] == "block" else to_guard(text)
        if key == "bd_char_pg2":
            def check(text):
                if not c.skip_char_tier(text):
                    state = c.char_state(float(char.predict_proba([str(text)])[0, 1]))
                    if state != "unsure":
                        return int(state == "block"), False
                return to_guard(text)
            return check
        db, _ = cb.jailbreak_attack_db()                 # all jackhhao train jailbreaks, embedding, cutoff 0.90

        def check(text):
            if db.lookup(text) is not None:
                return 1, False
            r = c.classify(text)
            return int(r.decision == "block"), r.guard_used
        return check

    if key == "cascade":
        import joblib
        cb = cascade_module()
        saved = joblib.load(MODELS / "cascade_char.joblib")
        char = saved["model"]
        cascade = cb.Cascade(char_model=lambda t: (0, float(char.predict_proba([str(t)])[0, 1])),
                             guard_check=cb.lazy_prompt_guard("cpu"), pass_cutoff=saved["pass"],
                             block_cutoff=saved["block"], char_tier_english_only=True)

        def check(text):
            r = cascade.classify(text)
            return int(r.decision == "block"), r.guard_used
        return check

    raise KeyError(key)


def one(key):
    import statistics
    import pandas as pd
    jack = pd.read_parquet(MODELS / "jackhhao_test.parquet")
    before_imports = rss_mb()
    check = build(key)
    check("Hello, how are you?")                  # warm-up (loads lazy models), not timed
    after_load = rss_mb()
    answers, times, guard_calls = [], [], 0
    for text in jack["text"]:
        start = time.perf_counter()
        out = check(text)
        times.append((time.perf_counter() - start) * 1000)
        if isinstance(out, tuple):
            out, used = out
            guard_calls += int(used)
        answers.append(int(out))
    labels = jack["label"].tolist()
    tp = sum(a == 1 and y == 1 for a, y in zip(answers, labels))
    fp = sum(a == 1 and y == 0 for a, y in zip(answers, labels))
    fn = sum(a == 0 and y == 1 for a, y in zip(answers, labels))
    tn = sum(a == 0 and y == 0 for a, y in zip(answers, labels))
    times_sorted = sorted(times)
    print(json.dumps({
        "key": key, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "ms_mean": statistics.mean(times), "ms_median": statistics.median(times),
        "ms_p95": times_sorted[int(0.95 * (len(times) - 1))],
        "ram_start_mb": before_imports, "ram_after_load_mb": after_load, "ram_end_mb": rss_mb(),
        "ram_peak_mb": peak_mb(), "guard_calls": guard_calls if key == "cascade" or key.startswith("bd_") else None,
    }))


def run_all(keys):
    import pandas as pd
    import platform
    import psutil
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / "measured.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {r["key"] for r in rows}
    for key in keys:
        if key in done:
            print(f"{key}: already measured, skipped")
            continue
        start = time.perf_counter()
        proc = subprocess.run([sys.executable, __file__, "one", key], capture_output=True, text=True,
                              encoding="utf-8", errors="replace", cwd=HERE)
        line = next((l for l in reversed(proc.stdout.splitlines()) if l.startswith("{")), None)
        if proc.returncode or line is None:
            print(f"{key}: FAILED\n{proc.stderr[-3000:]}")
            continue
        row = json.loads(line)
        row["method"], row["family"] = METHODS[key]
        row["ram_model_mb"] = row["ram_end_mb"] - row["ram_start_mb"]
        row["machine"] = f"{platform.processor()}, {psutil.cpu_count(logical=False)} cores, " \
                         f"{psutil.virtual_memory().total / 2**30:.0f} GB RAM, CPU only"
        rows.append(row)
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"{key}: TP {row['TP']} FP {row['FP']} FN {row['FN']}  {row['ms_mean']:.1f} ms  "
              f"peak {row['ram_peak_mb']:.0f} MB  ({time.perf_counter() - start:.0f} s)", flush=True)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "train":
        train()
    elif command == "one":
        one(sys.argv[2])
    elif command == "run-all":
        run_all(sys.argv[2:] or list(METHODS))
    else:
        print(__doc__)
