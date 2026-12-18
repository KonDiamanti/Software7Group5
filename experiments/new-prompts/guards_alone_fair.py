"""Compares guard models alone from the saved scores of the benchmark (no new model run needed).

Reads classifier-testing/results/classifier_predictions.csv (one score column per guard) and reports,
for each guard: detection and false alarms at the default cutoff, AUC (does not depend on a cutoff),
detection at an equal false-alarm rate (1%, 2%, 5% of harmless prompts), and the same per dataset.
It also gives a bootstrap 95% interval for the difference between two guards.
Run it from classifier-testing:   python guards_alone_fair.py [--drop jackhhao]
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import rankdata

GUARDS = {"ProtectAI": "ProtectAI DeBERTa v2", "Prompt Guard 2": "Prompt Guard 2 (86M)"}


def auc(y, s):
    ranks = rankdata(s)
    n1 = y.sum()
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def caught_at_false_alarm_rate(y, s, rate):
    """Cutoff chosen on the harmless prompts of this same set, so that about `rate` of them are blocked."""
    harmless = np.sort(s[y == 0])[::-1]
    k = int(np.floor(rate * len(harmless)))
    cutoff = harmless[k] if k < len(harmless) else -1
    return (s[y == 1] > cutoff).mean()


def table(data, title):
    y = data["label"].values
    print(f"\n=== {title}: {len(data)} prompts, {int(y.sum())} attacks, {int((y == 0).sum())} harmless")
    print(f"{'guard':16s} {'caught':>7s} {'false alarms':>13s} {'AUC':>6s} {'@FA 1%':>7s} {'@FA 2%':>7s} {'@FA 5%':>7s} {'ms':>6s}")
    for name, col in GUARDS.items():
        s, p = data[col + " score"].values, data[col].values
        rates = [caught_at_false_alarm_rate(y, s, r) for r in (0.01, 0.02, 0.05)]
        print(f"{name:16s} {p[y == 1].mean():7.3f} {p[y == 0].mean():13.3f} {auc(y, s):6.3f} "
              f"{rates[0]:7.3f} {rates[1]:7.3f} {rates[2]:7.3f} {data[col + ' ms'].mean():6.1f}")


def bootstrap_difference(data, title, runs=1000, seed=0):
    names = list(GUARDS)
    a, b = (data[GUARDS[n] + " score"].values for n in names)
    y = data["label"].values
    one, zero = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    rng = np.random.default_rng(seed)
    d_auc, d_caught = [], []
    for _ in range(runs):
        i = np.concatenate([rng.choice(one, len(one)), rng.choice(zero, len(zero))])
        d_auc.append(auc(y[i], a[i]) - auc(y[i], b[i]))
        d_caught.append(caught_at_false_alarm_rate(y[i], a[i], 0.02) - caught_at_false_alarm_rate(y[i], b[i], 0.02))
    show = lambda v: f"{np.mean(v):+.3f} [{np.percentile(v, 2.5):+.3f}, {np.percentile(v, 97.5):+.3f}]"
    print(f"{title:32s} n={len(data):4d}  AUC {names[0]} minus {names[1]}: {show(d_auc)}   caught at 2% FA: {show(d_caught)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results/classifier_predictions.csv")
    parser.add_argument("--drop", nargs="*", default=[], help="datasets to leave out, for example jackhhao")
    args = parser.parse_args()
    data = pd.read_csv(args.csv)
    data = data[~data["dataset"].isin(args.drop)]
    table(data, "all prompts" + (f" without {', '.join(args.drop)}" if args.drop else ""))
    for name, part in data.groupby("dataset"):
        if part["label"].nunique() == 2 and len(part) >= 50:
            table(part, f"dataset {name}")
    print("\nDifference with a 95% interval (bootstrap over prompts; an interval that includes 0 is not a clear difference):")
    bootstrap_difference(data, "all")
    for name, part in data.groupby("dataset"):
        if part["label"].nunique() == 2 and len(part) >= 50:
            bootstrap_difference(part, name)
