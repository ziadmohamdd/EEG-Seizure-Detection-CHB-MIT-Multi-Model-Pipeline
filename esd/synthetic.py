"""Made-up feature files for tests and smoke runs. Results on them say nothing about real EEG.

    python -m esd.synthetic --out demo_features
"""
import argparse
from pathlib import Path

import numpy as np

from .constants import CHANNELS, FEATURE_NAMES, STEP_SEC
from .preprocess import window_labels


def write(out, patients=6, records=3, minutes=30, seed=0, effect=1.0):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    n = int(minutes * 60 / STEP_SEC) - 1
    start = np.arange(n) * STEP_SEC
    for p in range(1, patients + 1):
        offset = rng.normal(0, 0.3, (len(CHANNELS), len(FEATURE_NAMES)))
        focus = rng.choice(len(CHANNELS), 6, replace=False)
        for r in range(1, records + 1):
            X = offset + rng.normal(0, 0.5, (n, len(CHANNELS), len(FEATURE_NAMES)))
            iv = []
            if r < records:                                   # the last record has no seizure
                s = float(rng.integers(120, minutes * 60 - 200))
                iv = [(s, s + float(rng.integers(30, 80)))]
            y = window_labels(start, iv)
            X[np.ix_(y == 1, focus, [0, 1, 5, 6])] += effect
            np.savez_compressed(out / f"chb{p:02d}_{r:02d}.npz", X=X.astype(np.float32), y=y,
                                start=start.astype(np.float32), ptp=np.full(n, 100, np.float32),
                                intervals=np.array(iv, np.float32).reshape(-1, 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    write(ap.parse_args().out)
