import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import train_test_split

from esd import metrics as M
from esd.constants import BAND_NAMES, CHANNELS
from esd.data import Scaler, group_folds, load_csv, random_split, sequence_index


def volt_power(n=4000, seed=0):
    """Band power as notebook 01 stores it: V^2/Hz, so about 1e-12 to 1e-9."""
    base = np.array([-10.0, -11.0, -11.5, -12.2, -13.0])
    return 10 ** (base + np.random.default_rng(seed).normal(0, 0.4, (n, 18, 5)))


def test_scaling_bug_and_fix():
    P = volt_power()
    old = Scaler(legacy_eps=True).fit(P).transform(P).std(axis=0)
    new = Scaler().fit(P).transform(P).std(axis=0)
    assert old.max() < 0.05
    np.testing.assert_allclose(new, 1, atol=1e-3)


def test_scaler_uses_only_training_rows_and_handles_missing():
    X = np.random.default_rng(0).normal(5, 2, (500, 18, 5)).astype(np.float32)
    X[:, 3] = np.nan
    X[400:] += 100
    s = Scaler().fit(X, np.arange(400), chunk=64)
    np.testing.assert_allclose(s.mean[0], X[:400, 0].mean(axis=0), rtol=1e-4)
    Z = s.transform(X, chunk=100)
    assert (Z[:, 3] == 0).all() and np.isfinite(Z).all()


def test_random_split_is_the_notebook_split():
    y = (np.random.default_rng(0).random(5000) < 0.02).astype(int)
    X = np.arange(5000)
    trv, te, ytrv, _ = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)
    tr, va = train_test_split(trv, test_size=0.15 / 0.85, stratify=ytrv, random_state=42)
    for a, b in zip(random_split(y), (tr, va, te)):
        np.testing.assert_array_equal(a, b)


def test_group_folds_are_disjoint_and_complete():
    g = np.repeat([f"s{i}" for i in range(12)], 100)
    y = np.zeros(1200, int)
    y[::100] = 1
    y[(g == "s3") | (g == "s4")] = 0                      # two subjects without seizures
    tested = []
    for tr, va, te in group_folds(g, y, 5):
        assert not (set(g[tr]) & set(g[va]) or set(g[tr]) & set(g[te]) or set(g[va]) & set(g[te]))
        assert len(tr) + len(va) + len(te) == 1200
        assert all(y[i].sum() for i in (tr, va, te))
        tested += sorted(set(g[te]))
    assert sorted(tested) == sorted(set(g))
    with pytest.raises(ValueError):
        list(group_folds(g, y, 11))


def test_sequences_stay_in_their_recording():
    record = np.array(["a"] * 5 + ["b"] * 4)
    start = np.array([0, 2, 4, 10, 12, 0, 2, 4, 6], float)  # gap in record a
    s = sequence_index(record, start, 3)
    assert s[2].tolist() == [0, 1, 2]
    assert s[3].tolist() == [3, 3, 3]                        # after the gap
    assert s[5].tolist() == [5, 5, 5]                        # new record
    assert (s <= np.arange(9)[:, None]).all()                # never the future


def test_csv_loader(tmp_path):
    P = volt_power(6)
    P[4] = 0                                                 # window without any EEG
    P[:, 2] = 0                                              # channel that was zero-filled
    cols = [f"{b}_{c}" for c in CHANNELS for b in BAND_NAMES]
    df = pd.DataFrame(P.reshape(6, -1), columns=cols)
    df.insert(0, "label", [0, 1, 1, 0, 1, 0])
    df.insert(0, "window_start_sec", np.arange(6) * 2.0)
    df.insert(0, "record", "chb04_28")
    df.insert(0, "patient", "chb04")
    df.loc[5, "Delta_FP1-F7"] = np.nan
    f = tmp_path / "d.csv"
    df.sample(frac=1, axis=1, random_state=0).to_csv(f, index=False)   # column order must not matter
    w = load_csv(f)
    assert len(w) == 4 and np.isnan(w.X[:, 2]).all()
    np.testing.assert_allclose(w.X[0, 0], np.log10(P[0, 0] * 1e12 + 1e-6), rtol=1e-4)
    assert w.intervals == {"chb04_28": [(2.0, 8.0)]}
    assert len(load_csv(f, "raw", drop_empty=False)) == 5


def grid(n):
    return np.array(["r"] * n), np.arange(n) * 2.0


def test_event_scoring_by_hand():
    rec, start = grid(900)                                   # half an hour
    p = np.zeros(900)
    p[100:105] = 1                                           # 200-214 s, inside the seizure
    p[400:402] = p[405] = 1                                  # 800 s and 810 s: one false alarm
    p[700] = 1                                               # another false alarm
    m = M.event_metrics(p, rec, start, {"r": [(195, 230), (1700, 1750)]}, 0.5)
    assert (m["seizures"], m["detected"], m["false_alarms"]) == (2, 1, 2)
    assert m["false_alarms_per_hour"] == pytest.approx(4)
    assert m["median_latency_sec"] == pytest.approx(9)       # raised at 204 s


def test_alarms_do_not_cross_records():
    rec = np.array(["a"] * 3 + ["b"] * 3)
    start = np.array([0, 2, 4, 0, 2, 4.0])
    assert len(M.find_alarms(np.ones(6, bool), rec, start, 30)) == 2


def test_smoothing_is_causal_and_restarts():
    rec = np.array(["a"] * 4 + ["b"] * 3)
    start = np.array([0, 2, 4, 6, 0, 2, 4.0])
    p = np.array([0, 0, 3, 0, 6, 0, 0.0])
    np.testing.assert_allclose(M.smooth(p, M.split_runs(rec, start), 3), [0, 0, 1, 1, 6, 3, 2])


def test_event_threshold_respects_budget():
    rng = np.random.default_rng(0)
    rec, start = grid(9000)                                  # five hours
    p = rng.random(9000) * 0.6
    p[1000:1010] = 0.9
    p[rng.choice(np.arange(2000, 9000), 40, replace=False)] = 0.8
    iv = {"r": [(2000, 2020)]}
    thr = M.choose_event_threshold(p, rec, start, iv, 1.0)
    m = M.event_metrics(p, rec, start, iv, thr)
    assert m["detected"] == 1 and m["false_alarms_per_hour"] <= 1
    # an undetectable seizure must not produce a flood of alarms
    q = np.where(np.arange(9000) // 10 == 100, 0.0, p)
    assert M.event_metrics(q, rec, start, iv, M.choose_event_threshold(q, rec, start, iv, 0.0))["false_alarms"] == 0


def test_window_operating_point():
    y = np.array([0] * 98 + [1, 1])
    p = np.r_[np.linspace(0, 0.5, 98), 0.9, 0.1]
    m = M.operating_point(y, p, 0.5)
    assert (m["sensitivity"], m["precision"]) == (0.5, 0.5)
    assert m["fp_windows_per_hour"] == pytest.approx(1800 / 98)
