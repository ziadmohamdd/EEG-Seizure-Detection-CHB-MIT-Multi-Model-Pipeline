"""Check the raw CHB-MIT folder and the old CSV files. Reads only; never changes the data.

    python check_data.py --raw <chbmit/1.0.0> --csv dataset_A.csv dataset_B.csv --out report.txt

Stands alone on purpose (numpy and pandas only), so it can be pasted into a notebook.
"""
import argparse
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

BANDS = ["Delta", "Theta", "Alpha", "Beta", "Gamma"]
CHANNELS = ("FP1-F7 F7-T7 T7-P7 P7-O1 FP1-F3 F3-C3 C3-P3 P3-O1 FP2-F4 F4-C4 C4-P4 P4-O2 "
            "FP2-F8 F8-T8 T8-P8 P8-O2 FZ-CZ CZ-PZ").split()
FEATURES = [f"{b}_{c}" for c in CHANNELS for b in BANDS]
ECG = {"ECG", "EKG1-CHIN", "EKG1-EKG2"}
WIN, STEP = 4, 2
# Windows removed by the 500 uV rule, as printed by the final run of notebook 01.
REJECTED = dict(chb01=21552, chb02=19274, chb03=21681, chb04=86753, chb05=41736, chb06=103517, chb07=51597,
                chb08=22670, chb09=49724, chb10=65757, chb11=19193, chb12=10247, chb13=32100, chb14=24356,
                chb15=6153, chb16=18122, chb17=9877, chb18=13975, chb19=6189, chb20=7234, chb21=21124,
                chb22=26451, chb23=14769, chb24=16953)

LINES, COUNT = [], {"OK": 0, "WARN": 0, "PROBLEM": 0}


def say(text=""):
    print(text, flush=True)
    LINES.append(text)


def result(level, text, details=()):
    COUNT[level] += 1
    say(f"[{level}] {text}")
    details = list(details)
    for d in details[:30]:
        say(f"      {d}")
    if len(details) > 30:
        say(f"      ... and {len(details) - 30} more")


def check(bad, ok_text, bad_text, level="PROBLEM"):
    bad = list(bad)
    if bad:
        result(level, f"{bad_text}: {len(bad)}", bad)
    else:
        result("OK", ok_text)


def read_header(path):
    """EDF header only. A file whose size does not match its header was cut off or damaged."""
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            h = f.read(256)
            ns = int(h[252:256])
            sig = f.read(256 * ns)
        labels = [sig[i * 16:(i + 1) * 16].decode("latin-1").strip().upper() for i in range(ns)]
        samples = [int(sig[216 * ns + i * 8:216 * ns + (i + 1) * 8]) for i in range(ns)]
        n_rec, dur = int(h[236:244]), float(h[244:252])
        return dict(labels=labels, seconds=n_rec * dur, fs=max(samples) / dur, size=size,
                    expected=int(h[184:192]) + 2 * n_rec * sum(samples))
    except Exception as err:
        return dict(error=f"{type(err).__name__}: {err}")


def parse_summary(text):
    out = {}
    for block in re.split(r"(?=File Name:)", text):
        m = re.search(r"File Name:\s*(\S+)", block)
        if m:
            t = [[int(v) for v in re.findall(rf"Seizure\s*\d*\s*{k} Time:\s*(\d+)", block)] for k in ("Start", "End")]
            n = re.search(r"Number of Seizures in File:\s*(\d+)", block)
            out[m.group(1)] = (t[0], t[1], int(n.group(1)) if n else None)
    return out


def check_raw(root):
    """-> (headers by record, seizure times by record)"""
    say(f"\n===== RAW RECORDINGS: {root}")
    root = Path(root)
    if not root.is_dir():
        result("PROBLEM", "Folder not found. Check the path and that the shared folder is in My Drive.")
        return {}, {}
    files = {f.stem: f for d in sorted(root.glob("chb[0-9][0-9]")) for f in sorted(d.glob("*.edf"))}
    say(f"{len(files)} EDF files in {len({k[:5] for k in files})} cases")
    listed = root / "RECORDS"
    if listed.exists():
        want = {Path(x).stem for x in listed.read_text().split()}
        check(sorted(want - set(files)), f"All {len(want)} recordings on the official list are present",
              "Recordings missing from your folder")
        check(sorted(set(files) - want), "No unexpected recordings", "Recordings not on the official list", "WARN")
    else:
        result("WARN", "No RECORDS file, so the official list could not be compared (the database has 686)")
    with ThreadPoolExecutor(8) as ex:
        H = dict(zip(files, ex.map(read_header, files.values())))
    check([f"{k}: {h['error']}" for k, h in H.items() if "error" in h], "Every header can be read", "Unreadable files")
    H = {k: h for k, h in H.items() if "error" not in h}
    size = {k: f"{k}: {h['size']:,} bytes, header says {h['expected']:,}" for k, h in H.items()}
    check([size[k] for k, h in H.items() if h["size"] < h["expected"]],
          "Every file is complete", "Damaged or cut-off files")
    check([size[k] for k, h in H.items() if h["size"] > h["expected"]],
          "No file has extra bytes", "Files with extra bytes at the end (harmless, chb17b_69 is like this on PhysioNet)", "WARN")
    check([f"{k}: {h['fs']:g} Hz" for k, h in H.items() if h["fs"] != 256], "All recordings are 256 Hz",
          "Other sampling rates", "WARN")

    seizures, bad = {}, []
    for case in sorted({k[:5] for k in files}):
        p = root / case / f"{case}-summary.txt"
        if not p.exists():
            bad.append(f"{case}: summary file missing")
            continue
        summary = parse_summary(p.read_text(errors="ignore"))
        for name, (s, e, n) in summary.items():
            rec = Path(name).stem
            if len(s) != len(e) or (n is not None and n != len(s)):
                bad.append(f"{rec}: says {n} seizures, lists {len(s)} starts and {len(e)} ends")
            if s and rec not in files:
                bad.append(f"{rec}: has a seizure but there is no EDF file")
            for a, b in zip(s, e):
                if not 0 <= a < b:
                    bad.append(f"{rec}: impossible seizure time {a} to {b} s")
                elif rec in H and b > H[rec]["seconds"]:
                    bad.append(f"{rec}: seizure ends at {b} s, recording ends at {H[rec]['seconds']:.0f} s")
            if s:
                seizures[rec] = list(zip(s, e))
        for f in (root / case).glob("*.edf.seizures"):
            rec = f.name.split(".")[0]
            if rec not in seizures:
                bad.append(f"{rec}: has a .seizures file but no seizure in the summary")
    check(bad, "Seizure times are consistent", "Seizure annotation issues")
    say(f"{sum(map(len, seizures.values()))} seizures in {len(seizures)} recordings (the database has 198)")
    lacking = []
    for k, h in H.items():
        have = {re.sub(r"-\d$", "", x) if x.count("-") > 1 else x for x in h["labels"]}
        miss = [c for c in CHANNELS if c not in have]
        if miss:
            lacking.append(f"{k}: {len(miss)} of 18 missing" + (f", has e.g. {h['labels'][:4]}" if len(miss) == 18 else ""))
    check(lacking, "Every recording has all 18 channels", "Recordings without some standard channels", "WARN")
    return H, seizures


def expected_windows(seconds):
    return max(0, int((seconds - WIN) // STEP) + 1)


def check_csv(path, H, seizures):
    path = Path(path)
    say(f"\n===== {path.name}")
    if not path.exists():
        result("PROBLEM", f"File not found: {path}")
        return
    lines, last = 0, b"\n"
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            lines += block.count(b"\n")
            last = block[-1:]
    lines += last != b"\n"
    head = list(pd.read_csv(path, nrows=0).columns)
    lack = [c for c in FEATURES + ["patient", "record", "window_start_sec", "label"] if c not in head]
    check(lack, "All 90 feature columns are there", "Missing columns")
    if lack:
        return
    meta, garbled, zero_ch = [], [], {}
    low, top, zero_rows, rows = 0, 0.0, 0, 0
    has_ecg = "ECG_PROXY_mean_power" in head
    for df in pd.read_csv(path, chunksize=100_000, low_memory=False, on_bad_lines="skip"):
        rows += len(df)
        X = df[FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        num = df[["window_start_sec", "label"]].apply(pd.to_numeric, errors="coerce")
        name_ok = (df.patient.astype(str).str.fullmatch(r"chb\d\d")
                   & (df.record.astype(str).str[:5] == df.patient.astype(str))).to_numpy()
        ok = name_ok & num.notna().all(axis=1).to_numpy() & np.isfinite(X).all(axis=1) & num.label.isin([0, 1]).to_numpy()
        for i in np.flatnonzero(~ok):
            garbled.append(f"line {df.index[i] + 2}: starts with {str(df.patient.iloc[i])[:18]!r}, {str(df.record.iloc[i])[:18]!r}")
        X, good = X[ok], df.loc[ok, ["patient", "record"]].astype(str)
        good["start"], good["label"] = num.window_start_sec[ok], num.label[ok].astype(int)
        Z = (X == 0).reshape(-1, 18, 5).all(axis=2)
        good["empty"] = Z.all(axis=1)
        for p in good.patient.unique():
            zero_ch[p] = zero_ch.get(p, 0) + Z[(good.patient == p).to_numpy()].sum(axis=0)
        low += int((X < 0).sum())
        top = max(top, float(X.max(initial=0)))
        meta.append(good)
    m = pd.concat(meta, ignore_index=True)
    say(f"{rows:,} rows, {len(m):,} usable, {int(m.label.sum()):,} seizure windows, "
        f"{m.record.nunique()} recordings, {m.patient.nunique()} cases")
    check([f"{lines - 1 - rows:,} of {lines - 1:,} lines"] if lines - 1 != rows else [],
          "Every line could be read", "Lines pandas cannot read")
    check(garbled, "No broken rows", "Broken rows (cut-off text, missing or impossible values)")
    result("PROBLEM" if low else "OK", f"{low} negative power values" if low else "No negative power values")
    result("OK", f"Largest band power: {top * 1e12:,.0f} uV^2/Hz")
    dup = m.duplicated(["record", "start"])
    result("PROBLEM" if dup.any() else "OK", f"{int(dup.sum()):,} windows appear twice" if dup.any() else "No duplicate windows")
    e = m[m["empty"]]
    if len(e):
        result("PROBLEM", f"{len(e):,} windows have no EEG at all (all zeros), {int(e.label.sum())} of them seizure windows",
               [f"{r}: {len(g):,} windows, {int(g.label.sum())} seizure" for r, g in e.groupby("record")])
    else:
        result("OK", "No empty windows")
    n_pat = m.patient.value_counts()
    check([f"{p}: {CHANNELS[c]} zero in {z[c] / n_pat[p]:.0%} of windows" for p, z in sorted(zero_ch.items())
           for c in range(18) if z[c]], "No channel was filled with zeros", "Channels filled with zeros", "WARN")

    # Seizure labels against the annotation files.
    if seizures:
        s = m.start.to_numpy()
        inside = np.zeros(len(m))
        for rec, idx in m.groupby("record").indices.items():
            for a, b in seizures.get(rec, []):
                inside[idx] += np.clip(np.minimum(s[idx] + WIN, b) - np.maximum(s[idx], a), 0, None)
        diff = (inside / WIN >= 0.5).astype(int) != m.label
        check([f"{r}: {len(g)} windows" for r, g in m[diff].groupby("record")],
              "Every seizure label agrees with the annotation files", "Recordings whose labels disagree with the annotations")

    # Is anything missing compared with the raw recordings?
    if not H:
        return
    if has_ecg:
        want = {k for k, h in H.items() if ECG & set(h["labels"])}
        check(sorted(want - set(m.record)), f"All {len(want)} recordings with an ECG channel are included",
              "Recordings with ECG that are not in the file")
    else:
        rows_, lost = [], 0
        for p in sorted({k[:5] for k in H}):
            total = sum(expected_windows(h["seconds"]) for k, h in H.items() if k[:5] == p)
            want, have = total - REJECTED.get(p, 0), int(n_pat.get(p, 0))
            recs = {k for k in H if k[:5] == p}
            if want != have:
                lost += want - have
                rows_.append(f"{p}: has {have:,} of {want:,} windows, "
                             f"{len(recs & set(m.record))} of {len(recs)} recordings")
        check(rows_, "The file has every window the preprocessing kept",
              f"Cases with a different number of windows than preprocessing kept ({lost:,} windows missing in total)")
        sz = sorted(set(seizures) - set(m.record[m.label == 1]))
        check(sz, "Every recording with a seizure has seizure windows",
              "Recordings with a seizure but no seizure window in the file", "WARN")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="")
    ap.add_argument("--csv", nargs="*", default=[])
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    LINES.clear()
    COUNT.update(OK=0, WARN=0, PROBLEM=0)
    H, seizures = check_raw(a.raw) if a.raw else ({}, {})
    for c in a.csv:
        check_csv(c, H, seizures)
    say(f"\n===== DONE: {COUNT['PROBLEM']} problems, {COUNT['WARN']} warnings, {COUNT['OK']} checks passed")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text("\n".join(LINES), encoding="utf-8")


if __name__ == "__main__":
    main()
