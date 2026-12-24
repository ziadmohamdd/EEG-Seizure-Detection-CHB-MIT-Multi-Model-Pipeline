import keras
import numpy as np
import pytest

from esd.models import MODELS
from esd.models.blocks import SelectiveSSM, electrode_adjacency

KERAS = [n for n, s in MODELS.items() if s.family != "classical"]
# Total parameters printed by the original notebooks 03 to 08.
NOTEBOOK_PARAMS = dict(cnn2d=48577, conformer=395201, bilstm=432385, cnn_lstm=85761,
                       lstm_conformer=277249, complex_hybrid=406529)


@pytest.mark.parametrize("name,params", NOTEBOOK_PARAMS.items())
def test_ported_models_match_the_notebooks(name, params):
    assert MODELS[name].build((18, 5)).count_params() == params


@pytest.mark.parametrize("name", KERAS)
def test_learns_and_reloads(name, tmp_path):
    keras.utils.set_random_seed(0)
    seq = MODELS[name].family == "sequence"
    shape = (6, 18, 9) if seq else (18, 9)
    rng = np.random.default_rng(0)
    y = np.tile([0, 1], 32).astype("float32")
    x = rng.normal(size=(64, *shape)).astype("float32")
    x[y == 1] += 1.0
    m = MODELS[name].build(shape, bias=-1.0)
    m.compile(keras.optimizers.Adam(3e-3), "binary_crossentropy")
    h = m.fit(x, y[:, None], epochs=6, batch_size=32, verbose=0).history["loss"]
    assert np.isfinite(h).all() and h[-1] < h[0]
    p = m.predict(x, verbose=0)
    assert p.shape == (64, 1)
    f = tmp_path / "m.keras"
    m.save(f)
    np.testing.assert_allclose(keras.models.load_model(f).predict(x, verbose=0), p, atol=1e-5)


def test_ssm_is_causal():
    layer = SelectiveSSM(8, dr=0.0)
    x = np.random.default_rng(0).normal(size=(2, 10, 8)).astype("float32")
    a = np.array(layer(x))
    x[:, 6:] += 5
    b = np.array(layer(x))
    np.testing.assert_allclose(a[:, :6], b[:, :6], atol=1e-5)
    assert np.abs(a[:, 6:] - b[:, 6:]).max() > 0.1


def test_electrode_graph():
    A = electrode_adjacency()
    assert np.allclose(A, A.T)
    assert A[0, 1] > 0 and A[0, 4] > 0 and A[0, 16] == 0    # FP1-F7 touches F7-T7 and FP1-F3, not FZ-CZ
