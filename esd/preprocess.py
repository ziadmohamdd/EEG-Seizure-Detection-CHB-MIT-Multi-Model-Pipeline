"""EDF records -> one feature file per record.

    python -m esd.preprocess --data-root <chbmit/1.0.0> --out <features dir> --jobs 2

Differences from notebook 01:
  * no average reference: the derivations are already bipolar, and the old average
    also mixed ECG and other non-EEG channels into the EEG;
  * a 60 Hz notch, because mains noise falls inside the gamma band;
  * windows are never deleted. Peak-to-peak amplitude is stored, so a rejection rule can
    be applied to training data only and the recording stays continuous;
  * a derivation that is missing but can be rebuilt from a common reference
    (F7-X minus T7-X = F7-T7) is rebuilt; anything else is marked missing, not zero-filled.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

from .constants import CHANNELS, ECG_LABELS, FEATURE_NAMES, FS, MIN_OVERLAP, STEP_SEC, WINDOW_SEC
from .features import log_power, window_features


def parse_summary(text):
    """chbXX-summary.txt -> {file name: [(start, end), ...]} in seconds."""
    out = {}
    for block in re.split(r"(?=File Name:)", text):
        name = re.search(r"File Name:\s*(\S+)", block)
        if not name:
            continue
        starts = [int(v) for v in re.findall(r"Seizure\s*\d*\s*Start Time:\s*(\d+)", block)]
        ends = [int(v) for v in re.findall(r"Seizure\s*\d*\s*End Time:\s*(\d+)", block)]
        if len(starts) != len(ends):
            raise ValueError(f"{name.group(1)}: {len(starts)} seizure starts but {len(ends)} ends")
        out[name.group(1)] = list(zip(starts, ends))
    return out


def resolve_montage(names):
    """Map each standard derivation to ('direct', i), ('diff', i, j) or None.

    MNE renames duplicated labels with a running number (T8-P8 -> T8-P8-0, T8-P8-1).
    In chb12_28 and chb12_29 the O1 electrode is typed "01", with a zero.
    """
    index = {}
    for i, raw_name in enumerate(names):
        name = raw_name.upper().strip()
        name = re.sub(r"^01(?=-|$)", "O1", name)
        index.setdefault(name, i)
        index.setdefault(re.sub(r"-\d+$", "", name), i)
    refs = {}
    for name, i in index.items():
        parts = name.split("-")
        if len(parts) == 2 and parts[1]:
            refs.setdefault(parts[1], {})[parts[0]] = i
        elif len(parts) == 1:
            refs.setdefault("", {})[name] = i
    out = {}
    for ch in CHANNELS:
        a, b = ch.split("-")
        if ch in index:
            out[ch] = ("direct", index[ch])
            continue
        out[ch] = next((("diff", m[a], m[b]) for m in refs.values() if a in m and b in m), None)
    return out


def window_labels(starts, intervals):
    """A window is ictal if at least MIN_OVERLAP of it lies inside annotated seizures."""
    inside = np.zeros(len(starts))
    for s, e in intervals:
        inside += np.clip(np.minimum(starts + WINDOW_SEC, e) - np.maximum(starts, s), 0, None)
    return (inside / WINDOW_SEC >= MIN_OVERLAP).astype(np.int8)


def _windows(x, fs):
    view = np.lib.stride_tricks.sliding_window_view(x, int(WINDOW_SEC * fs), axis=-1)
    return view[..., :: int(STEP_SEC * fs), :]


def process_raw(raw, intervals, chunk=512):
    """MNE Raw -> dict of arrays for one record, or None if no derivation is usable."""
    import mne

    fs = raw.info["sfreq"]
    montage = resolve_montage(raw.ch_names)
    if not any(montage.values()):
        return None
    data = raw.get_data() * 1e6                      # volts -> microvolts
    eeg = np.zeros((len(CHANNELS), data.shape[1]))
    present = np.zeros(len(CHANNELS), dtype=bool)
    for k, ch in enumerate(CHANNELS):
        src = montage[ch]
        if src is None:
            continue
        eeg[k] = data[src[1]] if src[0] == "direct" else data[src[1]] - data[src[2]]
        present[k] = True

    upper = [c.upper().strip() for c in raw.ch_names]
    ecg_i = next((upper.index(n) for n in ECG_LABELS if n in upper), None)
    ecg = None if ecg_i is None else mne.filter.filter_data(data[ecg_i], fs, 5.0, 40.0, verbose=False)
    if fs != FS:
        eeg = mne.filter.resample(eeg, up=FS, down=fs, verbose=False)
        ecg = None if ecg is None else mne.filter.resample(ecg, up=FS, down=fs, verbose=False)
    if eeg.shape[1] < WINDOW_SEC * FS:
        return None
    eeg = mne.filter.notch_filter(eeg, FS, 60.0, verbose=False)
    eeg = mne.filter.filter_data(eeg, FS, 0.5, 70.0, verbose=False)

    win = _windows(eeg, FS).transpose(1, 0, 2)       # (n, channels, samples), a view
    n = len(win)
    X = np.empty((n, len(CHANNELS), len(FEATURE_NAMES)), dtype=np.float32)
    ptp = np.empty(n, dtype=np.float32)
    for i in range(0, n, chunk):
        w = win[i:i + chunk]
        X[i:i + chunk] = window_features(w, FS)
        ptp[i:i + chunk] = np.ptp(w, axis=-1).max(axis=1)
    X[:, ~present] = np.nan
    start = np.arange(n) * STEP_SEC
    ecg_power = np.full(n, np.nan, dtype=np.float32)
    if ecg is not None:
        ecg_power = log_power((_windows(ecg, FS) ** 2).mean(axis=-1)).astype(np.float32)
    return dict(
        X=X, y=window_labels(start, intervals), start=start.astype(np.float32), ptp=ptp,
        ecg_power=ecg_power, present=present,
        rebuilt=np.array([m is not None and m[0] == "diff" for m in montage.values()]),
        intervals=np.array(intervals, dtype=np.float32).reshape(-1, 2),
    )


def process_file(edf, intervals, out_dir):
    """Returns a short status dict. Finished records are skipped, so a run can be resumed."""
    import mne

    out = Path(out_dir) / f"{Path(edf).stem}.npz"
    if out.exists():
        return dict(record=out.stem, status="exists")
    try:
        raw = mne.io.read_raw_edf(edf, preload=True, verbose="ERROR")
        rec = process_raw(raw, intervals)
    except Exception as err:                          # one bad file must not stop the others
        return dict(record=out.stem, status="failed", error=f"{type(err).__name__}: {err}")
    if rec is None:
        return dict(record=out.stem, status="no usable derivation or too short")
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez_compressed(tmp, **rec)
    tmp.replace(out)                                  # never leave a half-written record
    return dict(record=out.stem, status="ok", windows=len(rec["y"]), seizure=int(rec["y"].sum()),
                missing=[c for c, p in zip(CHANNELS, rec["present"]) if not p],
                rebuilt=int(rec["rebuilt"].sum()))


def main(argv=None):
    from joblib import Parallel, delayed

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--patients", default="", help="comma-separated, e.g. chb01,chb12 (default: all)")
    ap.add_argument("--jobs", type=int, default=2, help="records in parallel; each needs about 1 to 3 GB RAM")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    wanted = {p for p in a.patients.split(",") if p}
    jobs = []
    for pdir in sorted(Path(a.data_root).glob("chb[0-9][0-9]")):
        if wanted and pdir.name not in wanted:
            continue
        summary = pdir / f"{pdir.name}-summary.txt"
        if not summary.exists():
            raise FileNotFoundError(f"{summary} is needed for the seizure times")
        seizures = parse_summary(summary.read_text(errors="ignore"))
        for edf in sorted(pdir.glob("*.edf")):
            jobs.append((str(edf), seizures.get(edf.name, [])))
    if not jobs:
        raise SystemExit(f"No EDF files found under {a.data_root}")
    log = Parallel(n_jobs=a.jobs, verbose=5)(delayed(process_file)(e, s, out) for e, s in jobs)
    (out / "preprocess_log.json").write_text(json.dumps(log, indent=1))
    bad = [r for r in log if r["status"] not in ("ok", "exists")]
    print(f"{len(log) - len(bad)} of {len(log)} records ready, {len(bad)} not usable")
    for r in bad:
        print("  ", r)


if __name__ == "__main__":
    main()
