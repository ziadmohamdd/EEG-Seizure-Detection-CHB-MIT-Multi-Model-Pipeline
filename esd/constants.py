"""Montage, bands and feature names shared by every module."""

BANDS = {
    "Delta": (0.5, 4.0),
    "Theta": (4.0, 8.0),
    "Alpha": (8.0, 13.0),
    "Beta": (13.0, 30.0),
    "Gamma": (30.0, 70.0),
}
BAND_NAMES = list(BANDS)
EXTRA_NAMES = ["LineLength", "Variance", "Mobility", "Complexity"]
FEATURE_NAMES = BAND_NAMES + EXTRA_NAMES

CHANNELS = [
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1",
    "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
    "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FZ-CZ", "CZ-PZ",
]
ECG_LABELS = ["ECG", "EKG1-CHIN", "EKG1-EKG2"]

FS = 256
WINDOW_SEC = 4.0
STEP_SEC = 2.0
MIN_OVERLAP = 0.5          # fraction of a window inside a seizure to label it 1
POWER_FLOOR_UV2 = 1e-6     # uV^2/Hz, far below any real EEG band power

# chb21 is the same person as chb01, recorded 1.5 years later.
SAME_SUBJECT = {"chb21": "chb01"}
