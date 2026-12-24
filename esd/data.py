"""Loading, scaling and splitting."""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .constants import BAND_NAMES, CHANNELS, FEATURE_NAMES, SAME_SUBJECT, STEP_SEC, WINDOW_SEC
from .features import log_power


@dataclass
class Windows:
    """X is (n, 18 channels, features). NaN marks a channel the record does not have."""
    X: np.ndarray
    y: np.ndarray
    patient: np.ndarray
    record: np.ndarray
    start: np.ndarray
    ptp: np.ndarray
    intervals: dict = field(default_factory=dict)     # record -> [(start, end)] in seconds
    feature_names: list = field(default_factory=lambda: list(BAND_NAMES))

    def __len__(self):
        return len(self.y)

    @property
    def subject(self):
        return np.array([SAME_SUBJECT.get(p, p) for p in self.patient])


def intervals_from_labels(record, start, y):
    """Approximate seizure times when only window labels are known (old CSV files)."""
    out = {}
    for r in np.unique(record[y == 1]):
        s = np.sort(start[(record == r) & (y == 1)])
        runs = np.split(s, np.where(np.diff(s) > 2 * STEP_SEC)[0] + 1)
        out[str(r)] = [(float(q[0]), float(q[-1] + WINDOW_SEC)) for q in runs]
    return out


def load_csv(path, power="log", drop_empty=True):
    """Read dataset_A.csv or dataset_B.csv written by notebook 01 (power in V^2/Hz).

    power="log": log10 of uV^2/Hz (recommended). power="raw": values exactly as stored.
    drop_empty: drop windows with no EEG at all, and mark all-zero channels as missing.
    """
    import pandas as pd

    cols = [f"{b}_{c}" for c in CHANNELS for b in BAND_NAMES]
    parts = []
    for df in pd.read_csv(path, usecols=["patient", "record", "window_start_sec", "label"] + cols,
                          chunksize=100_000, low_memory=False):
        df = df[df["patient"].astype(str).str.fullmatch(r"chb\d\d")].dropna()
        P = df[cols].to_numpy(np.float64).reshape(-1, len(CHANNELS), len(BAND_NAMES))
        meta = df[["patient", "record", "window_start_sec", "label"]]
        if drop_empty:
            empty = (P == 0).all(axis=2)
            keep = ~empty.all(axis=1)
            P[empty] = np.nan
            P, meta = P[keep], meta[keep]
        X = log_power(P * 1e12) if power == "log" else P
        parts.append((X.astype(np.float32), meta))
    meta = pd.concat([m for _, m in parts], ignore_index=True)
    y = meta["label"].astype(int).to_numpy(np.int8)
    rec = meta["record"].astype(str).to_numpy()
    start = meta["window_start_sec"].to_numpy(np.float32)
    return Windows(np.concatenate([x for x, _ in parts]), y, meta["patient"].astype(str).to_numpy(), rec,
                   start, np.zeros(len(y), np.float32), intervals_from_labels(rec, start, y))


def load_features(folder):
    """Read the per-record files written by esd.preprocess."""
    files = sorted(f for f in Path(folder).glob("chb*.npz") if not f.name.endswith(".tmp.npz"))
    if not files:
        raise FileNotFoundError(f"No feature files in {folder}. Run esd.preprocess first.")
    X, y, start, ptp, rec, pat, iv = [], [], [], [], [], [], {}
    for f in files:
        with np.load(f) as z:
            X.append(z["X"]); y.append(z["y"]); start.append(z["start"]); ptp.append(z["ptp"])
            n = len(z["y"])
            if len(z["intervals"]):
                iv[f.stem] = [tuple(map(float, r)) for r in z["intervals"]]
        rec.append(np.full(n, f.stem)); pat.append(np.full(n, f.stem[:5]))
    return Windows(np.concatenate(X), np.concatenate(y), np.concatenate(pat), np.concatenate(rec),
                   np.concatenate(start), np.concatenate(ptp), iv, list(FEATURE_NAMES))


def load(path, power="log", drop_empty=True):
    return load_csv(path, power, drop_empty) if str(path).lower().endswith(".csv") else load_features(path)


class Scaler:
    """Per-channel, per-feature z-score fitted on training windows.

    The notebooks divided by (std + 1e-8). Band power in V^2/Hz has a standard deviation
    below 1e-8, so that constant dominated and squashed the features towards zero.
    legacy_eps=True reproduces that behaviour, for before/after comparisons only.
    """

    def __init__(self, legacy_eps=False):
        self.legacy_eps = legacy_eps

    def fit(self, X, idx=None, chunk=100_000):
        """Fit on X[idx]. Works in chunks so that large datasets fit in memory."""
        idx = np.arange(len(X)) if idx is None else np.asarray(idx)
        parts = [idx[i:i + chunk] for i in range(0, len(idx), chunk)]
        n = sum((~np.isnan(X[p])).sum(axis=0) for p in parts)
        n = np.maximum(n, 1)
        self.mean = sum(np.nansum(X[p].astype(np.float64), axis=0) for p in parts) / n
        std = np.sqrt(sum(np.nansum((X[p] - self.mean) ** 2, axis=0) for p in parts) / n)
        self.scale = std + 1e-8 if self.legacy_eps else np.where(std > 0, std, 1.0)
        return self

    def transform(self, X, chunk=100_000):
        """Missing channels become 0, which is the training mean."""
        out = np.empty(X.shape, dtype=np.float32)
        for i in range(0, len(X), chunk):
            out[i:i + chunk] = np.nan_to_num((X[i:i + chunk] - self.mean) / self.scale, nan=0.0)
        return out


# ── splits ───────────────────────────────────────────────────────────────────
def random_split(y, seed=42):
    """The 70/15/15 window split of the notebooks. Overlapping windows leak across it."""
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(y))
    trv, te = train_test_split(idx, test_size=0.15, stratify=y, random_state=seed)
    tr, va = train_test_split(trv, test_size=0.15 / 0.85, stratify=y[trv], random_state=seed)
    return tr, va, te


def group_folds(groups, y, k, seed=0):
    """k disjoint sets of groups with balanced seizure windows, as (train, val, test) indices.

    Fold i is tested once and is the validation set once, so thresholds never see test groups.
    """
    names = np.unique(groups)
    pos = {g: int(y[groups == g].sum()) for g in names}
    size = {g: int((groups == g).sum()) for g in names}
    with_seizure = sum(v > 0 for v in pos.values())
    if k < 3 or with_seizure < k:
        raise ValueError(f"{k} folds need at least 3 folds and {k} groups with seizures; "
                         f"this data has {with_seizure}")
    order = np.random.default_rng(seed).permutation(names)
    fold, p_load, n_load = {}, np.zeros(k), np.zeros(k)
    for g in sorted(order, key=lambda g: -pos[g]):
        # groups with seizures balance the positives, the others balance the size
        f = np.lexsort((n_load, p_load))[0] if pos[g] else int(np.argmin(n_load))
        fold[g] = f
        p_load[f] += pos[g]
        n_load[f] += size[g]
    fid = np.array([fold[g] for g in groups])
    for i in range(k):
        v = (i + 1) % k
        yield np.where((fid != i) & (fid != v))[0], np.where(fid == v)[0], np.where(fid == i)[0]


def make_splits(w, kind, folds=5, seed=42):
    if kind == "random":
        return [random_split(w.y, seed)]
    if kind == "patient":
        return list(group_folds(w.subject, w.y, folds, seed))
    if kind == "record":
        return list(group_folds(w.record, w.y, folds, seed))
    raise ValueError(f"Unknown split {kind!r}")


def sequence_index(record, start, length):
    """(n, length) window indices ending at each window, using only its own past.

    Where the recording starts or has a gap, the earliest available window is repeated.
    Windows must be stored in time order within a record.
    """
    n = len(record)
    new = np.ones(n, dtype=bool)
    new[1:] = (record[1:] != record[:-1]) | (np.abs(np.diff(start) - STEP_SEC) > 0.5 * STEP_SEC)
    seg_start = np.maximum.accumulate(np.where(new, np.arange(n), 0))
    idx = np.arange(n)[:, None] + np.arange(-length + 1, 1)[None, :]
    return np.maximum(idx, seg_start[:, None]).astype(np.int32)
