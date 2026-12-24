import json

import numpy as np
import pytest

from esd import summarize, synthetic
from esd.train import main, sample_epoch


@pytest.fixture(scope="module")
def features(tmp_path_factory):
    d = tmp_path_factory.mktemp("features")
    synthetic.write(d, patients=6, records=2, minutes=12)
    return d


def test_epoch_sampling():
    y = np.r_[np.ones(10, int), np.zeros(990, int)]
    idx = np.arange(5, 1000)
    s = sample_epoch(y, idx, 20, np.random.default_rng(0))
    assert len(s) == 105 and y[s].sum() == 5 and len(set(s)) == 105 and s.min() >= 5


def test_patient_run_resume_and_summary(features, tmp_path, capsys):
    out = tmp_path / "runs"
    args = ["--data", str(features), "--out", str(out), "--models", "boosting,mlp,tcn", "--folds", "3",
            "--epochs", "4", "--seq-len", "4"]
    main(args)
    files = sorted(out.glob("*_f*_s*.json"))
    assert len(files) == 9
    r = json.loads((out / "tcn_f0_s0.json").read_text())
    assert r["test"]["auc"] > 0.8 and r["events"]["seizures"] == 2
    before = {f: f.stat().st_mtime_ns for f in files}
    main(args)                                                # everything is done already
    assert before == {f: f.stat().st_mtime_ns for f in files}
    with pytest.raises(SystemExit):
        main(args + ["--optimizer", "nadam"])                 # other settings, same folder
    summarize.main([str(out)])
    assert "event_sens" in capsys.readouterr().out


def test_random_split_refuses_sequences(features, tmp_path, capsys):
    main(["--data", str(features), "--out", str(tmp_path / "r"), "--models", "logreg,tcn", "--split", "random"])
    assert "Skipping sequence models" in capsys.readouterr().out
    assert "events" not in json.loads((tmp_path / "r" / "logreg_f0_s0.json").read_text())


def test_same_seed_same_result(features, tmp_path):
    p = []
    for k in "ab":
        main(["--data", str(features), "--out", str(tmp_path / k), "--models", "mlp", "--folds", "3", "--epochs", "2"])
        p.append(np.load(tmp_path / k / "mlp_f0_s0.npz")["p_te"])
    np.testing.assert_allclose(p[0], p[1], atol=1e-5)
