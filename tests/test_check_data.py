"""Build a small, valid database, confirm it passes, then break it one way at a time."""
import mne
import numpy as np
import pandas as pd
import pytest

from esd import check_data as C

pytest.importorskip("edfio")


@pytest.fixture
def db(tmp_path, monkeypatch):
    root = tmp_path / "raw"
    rng = np.random.default_rng(0)
    rows = []
    for case in ("chb01", "chb02"):
        (root / case).mkdir(parents=True)
        text = ""
        for r in (1, 2):
            rec = f"{case}_{r:02d}"
            raw = mne.io.RawArray(rng.normal(0, 3e-5, (18, 60 * 256)), mne.create_info(C.CHANNELS, 256, "eeg"), verbose=False)
            mne.export.export_raw(root / case / f"{rec}.edf", raw, verbose=False)
            text += f"File Name: {rec}.edf\nNumber of Seizures in File: {int(r == 1)}\n"
            text += "Seizure Start Time: 20 seconds\nSeizure End Time: 30 seconds\n" if r == 1 else ""
            for i in range(29):
                rows.append([case, rec, 2.0 * i, 2.0 * i + 4, int(r == 1 and 18 <= 2 * i <= 28), *rng.uniform(1e-12, 1e-10, 90)])
        (root / case / f"{case}-summary.txt").write_text(text)
    (root / "RECORDS").write_text("\n".join(f"{c}/{c}_{r:02d}.edf" for c in ("chb01", "chb02") for r in (1, 2)))
    monkeypatch.setattr(C, "REJECTED", {})
    df = pd.DataFrame(rows, columns=["patient", "record", "window_start_sec", "window_end_sec", "label", *C.FEATURES])
    return root, df, tmp_path / "dataset_A.csv"


def run(db, df=None):
    root, base, path = db
    (base if df is None else df).to_csv(path, index=False)
    C.main(["--raw", str(root), "--csv", str(path), "--out", str(path.with_suffix(".txt"))])
    return path.with_suffix(".txt").read_text(encoding="utf-8")


def test_clean_data_passes(db):
    text = run(db)
    assert "0 problems, 0 warnings" in text, text


def test_lost_rows_are_found(db):
    text = run(db, db[1].drop(index=range(40, 70)))
    assert "30 windows missing in total" in text and "chb02: has 46 of 58" in text


def test_row_cut_in_the_middle(db):
    root, df, path = db
    df.to_csv(path, index=False)
    lines = path.read_text().splitlines()
    lines[10] = lines[10][:60] + lines[40][200:]            # what a lost block of a file looks like
    del lines[11:41]
    path.write_text("\n".join(lines) + "\n")
    C.main(["--raw", str(root), "--csv", str(path)])
    text = "\n".join(C.LINES)
    assert "Broken rows" in text and "missing in total" in text


@pytest.mark.parametrize("edit,expect", [
    (lambda d: d.__setitem__("label", d.label.where(d.index != 0, 1)), "labels disagree"),
    (lambda d: d.__setitem__(C.FEATURES[0], -1.0), "negative power"),
    (lambda d: d.__setitem__("window_start_sec", d.window_start_sec.where(d.index != 5, 0.0)), "appear twice"),
    (lambda d: [d.__setitem__(c, d[c].where(d.index != 12, 0.0)) for c in C.FEATURES], "1 windows have no EEG at all (all zeros), 1 of"),
    (lambda d: [d.__setitem__(c, 0.0) for c in C.FEATURES if c.endswith("T8-P8")], "T8-P8 zero in 100%"),
])
def test_bad_values(db, edit, expect):
    df = db[1].copy()
    edit(df)
    assert expect in run(db, df)


def test_raw_problems(db):
    root = db[0]
    f = root / "chb01" / "chb01_02.edf"
    f.write_bytes(f.read_bytes()[:-5000])
    (root / "chb02" / "chb02_02.edf").unlink()
    s = root / "chb02" / "chb02-summary.txt"
    s.write_text(s.read_text().replace("30 seconds", "90 seconds"))
    text = run(db)
    assert "Damaged or cut-off files: 1" in text
    assert "Recordings missing from your folder: 1" in text
    assert "seizure ends at 90 s, recording ends at 60 s" in text
