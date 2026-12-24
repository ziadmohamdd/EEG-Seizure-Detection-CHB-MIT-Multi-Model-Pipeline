"""Tables from finished runs and paired tests against the best model.

    python -m esd.summarize runs/v2
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def read_runs(folder):
    rows = []
    for f in sorted(Path(folder).glob("*_f*_s*.json")):
        r = json.loads(f.read_text())
        ev = r.get("events", {})
        rows.append(dict(model=r["model"], fold=r["fold"], seed=r["seed"], val_auc=r["val"]["auc"],
                         test_auc=r["test"]["auc"], test_auprc=r["test"]["auprc"],
                         window_sens=r["window_point"]["sensitivity"], window_spec=r["window_point"]["specificity"],
                         seizures=ev.get("seizures"), detected=ev.get("detected"),
                         false_alarms=ev.get("false_alarms"), hours=ev.get("hours"),
                         latency=ev.get("median_latency_sec"), params=r.get("params"), minutes=r["minutes"]))
    if not rows:
        raise SystemExit(f"No finished runs in {folder}")
    return pd.DataFrame(rows)


def table(runs):
    """AUCs are averaged over folds per seed. Events are pooled over folds, because folds differ in size."""
    out = []
    for name, g in runs.groupby("model"):
        per_seed = g.groupby("seed")[["test_auc", "test_auprc"]].mean()
        row = dict(model=name, runs=len(g), test_auc=per_seed.test_auc.mean(), auc_sd_folds=g.test_auc.std(),
                   test_auprc=per_seed.test_auprc.mean(), minutes=g.minutes.mean(), params=g.params.max())
        if g.seizures.notna().all():
            row.update(event_sens=g.detected.sum() / g.seizures.sum(), fa_per_hour=g.false_alarms.sum() / g.hours.sum(),
                       latency_sec=g.latency.median())
        out.append(row)
    return pd.DataFrame(out).sort_values("test_auc", ascending=False).reset_index(drop=True)


def paired_tests(runs, metric="test_auc"):
    """Wilcoxon of each model against the best one over folds (seed means), Holm-corrected.

    With few folds this has little power: 5 folds cannot give p below 0.0625.
    """
    from scipy.stats import wilcoxon

    t = runs.pivot_table(index="fold", columns="model", values=metric).dropna()
    if t.shape[1] < 2 or len(t) < 5:
        return None
    best = t.mean().idxmax()
    rows = []
    for m in t.columns.drop(best):
        d = t[best] - t[m]
        rows.append(dict(best=best, model=m, mean_gap=d.mean(), p=wilcoxon(d).pvalue if d.any() else 1.0))
    r = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    r["p_holm"] = np.minimum(np.maximum.accumulate(r.p * (len(r) - r.index)), 1.0)
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    a = ap.parse_args(argv)
    runs = read_runs(a.folder)
    if runs.groupby("model").apply(lambda g: frozenset(zip(g.fold, g.seed)), include_groups=False).nunique() > 1:
        print("Note: some models are missing folds or seeds, so their rows are not directly comparable yet.\n")
    t = table(runs)
    runs.to_csv(Path(a.folder) / "all_runs.csv", index=False)
    t.to_csv(Path(a.folder) / "summary.csv", index=False)
    print(t.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    p = paired_tests(runs)
    if p is not None:
        p.to_csv(Path(a.folder) / "paired_tests.csv", index=False)
        print("\nPaired over folds, against the best model:\n", p.to_string(index=False), sep="")


if __name__ == "__main__":
    main()
