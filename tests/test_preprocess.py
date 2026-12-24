import mne
import numpy as np
import pytest

from esd.constants import BAND_NAMES, CHANNELS, FEATURE_NAMES
from esd.features import band_power
from esd.preprocess import parse_summary, process_file, process_raw, resolve_montage, window_labels

FS = 256


def make_raw(names, seconds=40, seed=0, uv=30.0):
    x = np.random.default_rng(seed).normal(0, uv * 1e-6, (len(names), seconds * FS))
    return mne.io.RawArray(x, mne.create_info(names, FS, "eeg"), verbose=False)


def test_summary_single_numbered_and_none():
    text = ("File Name: chb01_01.edf\nNumber of Seizures in File: 0\n\n"
            "File Name: chb01_03.edf\nNumber of Seizures in File: 1\n"
            "Seizure Start Time: 2996 seconds\nSeizure End Time: 3036 seconds\n\n"
            "File Name: chb06_01.edf\nSeizure 1 Start Time: 1724 seconds\nSeizure 1 End Time: 1738 seconds\n"
            "Seizure 2 Start Time: 7461 seconds\nSeizure 2 End Time: 7476 seconds\n")
    assert parse_summary(text) == {"chb01_01.edf": [], "chb01_03.edf": [(2996, 3036)],
                                   "chb06_01.edf": [(1724, 1738), (7461, 7476)]}


def test_montage_duplicate_reference_and_missing():
    m = resolve_montage(["T8-P8-0", "T8-P8-1", "F7-CS2", "T7-CS2", "Fp1-F7", "ECG"])
    assert m["T8-P8"] == ("direct", 0)
    assert m["F7-T7"] == ("diff", 2, 3)
    assert m["FP1-F7"] == ("direct", 4)
    assert m["CZ-PZ"] is None


def test_label_needs_half_a_window():
    starts = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    # [0,4) overlaps [3,9) by 1 s, [2,6) by 3 s, [6,10) by 3 s, [8,12) by 1 s
    assert window_labels(starts, [(3, 9)]).tolist() == [0, 1, 1, 1, 0, 0]


def test_band_power_finds_the_right_band():
    t = np.arange(4 * FS) / FS
    for freq, band in [(2, "Delta"), (6, "Theta"), (10, "Alpha"), (20, "Beta"), (45, "Gamma")]:
        p = band_power(50 * np.sin(2 * np.pi * freq * t)[None], FS)[0]
        assert BAND_NAMES[int(p.argmax())] == band


def test_ecg_does_not_leak_into_eeg():
    names = CHANNELS + ["ECG"]
    quiet = make_raw(names)
    loud = quiet.copy()
    loud._data[-1] *= 100
    a, b = process_raw(quiet, []), process_raw(loud, [])
    np.testing.assert_array_equal(a["X"], b["X"])
    assert (b["ecg_power"] > a["ecg_power"] + 3).all()


def test_missing_channel_is_nan_and_mains_noise_is_removed():
    names = [c for c in CHANNELS if c != "CZ-PZ"]
    raw = make_raw(names)
    noisy = raw.copy()
    noisy._data += 100e-6 * np.sin(2 * np.pi * 60 * np.arange(noisy.n_times) / FS)
    a, b = process_raw(raw, [(10, 20)]), process_raw(noisy, [(10, 20)])
    assert np.isnan(a["X"][:, CHANNELS.index("CZ-PZ")]).all()
    assert np.isfinite(a["X"][:, 0]).all() and a["y"].sum() == 6  # windows starting at 8 to 18 s
    g = FEATURE_NAMES.index("Gamma")
    mid = slice(4, -4)                                         # away from filter edges
    assert np.abs(a["X"][mid, 0, g] - b["X"][mid, 0, g]).max() < 0.15


def test_edf_round_trip_and_resume(tmp_path):
    pytest.importorskip("edfio")
    edf = tmp_path / "chb01_01.edf"
    mne.export.export_raw(edf, make_raw(CHANNELS), verbose=False)
    out = tmp_path / "f"
    out.mkdir()
    r = process_file(str(edf), [(10, 20)], out)
    assert (r["status"], r["windows"], r["seizure"], r["missing"]) == ("ok", 19, 6, [])
    assert process_file(str(edf), [(10, 20)], out)["status"] == "exists"
    with np.load(out / "chb01_01.npz") as z:
        assert z["X"].shape == (19, 18, len(FEATURE_NAMES))
        # 30 uV white noise: power density is variance / 128 Hz
        assert abs(z["X"][:, :, 3].mean() - np.log10(900 / 128)) < 0.1


def test_broken_file_is_reported(tmp_path):
    bad = tmp_path / "chb01_02.edf"
    bad.write_bytes(b"not an edf")
    assert process_file(str(bad), [], tmp_path)["status"] == "failed"
