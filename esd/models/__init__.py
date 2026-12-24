"""Model registry. Every Keras model takes (18, F) windows or (T, 18, F) sequences.

`original` models are the six from notebooks 03 to 08, unchanged. The rest are new.
"""
from dataclasses import dataclass
from typing import Callable

import keras
from keras import Input, layers, regularizers

from .blocks import AddPosition, ConformerBlock, GraphConv, SelectiveSSM


@dataclass(frozen=True)
class Spec:
    build: Callable
    family: str                # original | window | sequence | classical
    lr: float = 1e-3
    note: str = ""


def _finish(inp, x, name, units, dropout, l2, bias):
    reg = regularizers.l2(l2) if l2 else None
    x = layers.Dense(units, activation="relu", name="feature_vector", kernel_regularizer=reg)(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(1, activation="sigmoid", name="output",
                       bias_initializer=keras.initializers.Constant(bias))(x)
    return keras.Model(inp, out, name=name)


# ── the six original architectures ───────────────────────────────────────────
def cnn2d(shape, bias=0.0, dropout=0.4, l2=1e-4):
    inp = Input(shape)
    x = layers.Reshape((*shape, 1))(inp)
    for filters, pool, dr in [(32, True, dropout / 2), (64, True, dropout / 2), (128, False, dropout)]:
        x = layers.Conv2D(filters, (1, 3), padding="same", activation="relu",
                          kernel_regularizer=regularizers.l2(l2))(x)
        x = layers.BatchNormalization()(x)
        if pool:
            x = layers.MaxPooling2D((2, 1), padding="same")(x)
        x = layers.SpatialDropout2D(dr)(x)
    return _finish(inp, layers.GlobalAveragePooling2D()(x), "cnn2d", 128, dropout, l2, bias)


def conformer(shape, bias=0.0, d=64, blocks=4, dropout=0.1):
    inp = Input(shape)
    x = layers.Dense(d)(layers.Permute((2, 1))(inp))
    for _ in range(blocks):
        x = ConformerBlock(d, dr=dropout)(x)
    return _finish(inp, layers.GlobalAveragePooling1D()(x), "conformer", 128, dropout, 0, bias)


def bilstm(shape, bias=0.0, units=(128, 64, 64), dropout=0.3, l2=1e-4):
    inp = Input(shape)
    x = layers.Permute((2, 1))(inp)
    for i, u in enumerate(units):
        more = i < len(units) - 1
        x = layers.Bidirectional(layers.LSTM(u, return_sequences=more, dropout=dropout,
                                             kernel_regularizer=regularizers.l2(l2),
                                             recurrent_regularizer=regularizers.l2(l2)))(x)
        x = layers.BatchNormalization()(x)
        if more:
            x = layers.Dropout(dropout)(x)
    return _finish(inp, x, "bilstm", 128, dropout, l2, bias)


def cnn_lstm(shape, bias=0.0, filters=(32, 64), units=64, dropout=0.3, l2=1e-4):
    inp = Input(shape)
    x = layers.Permute((2, 1))(inp)
    x = layers.Reshape((shape[1], shape[0], 1))(x)
    for f in filters:
        x = layers.TimeDistributed(layers.Conv1D(f, 1, padding="same", activation="relu",
                                                 kernel_regularizer=regularizers.l2(l2)))(x)
        x = layers.TimeDistributed(layers.BatchNormalization())(x)
        x = layers.TimeDistributed(layers.Dropout(dropout / 2))(x)
    x = layers.Dropout(dropout)(layers.TimeDistributed(layers.GlobalAveragePooling1D())(x))
    x = layers.Bidirectional(layers.LSTM(units, dropout=dropout, kernel_regularizer=regularizers.l2(l2),
                                         recurrent_regularizer=regularizers.l2(l2)))(x)
    return _finish(inp, layers.BatchNormalization()(x), "cnn_lstm", 128, dropout, l2, bias)


def _lstm_branch(seq, d, units, dropout):
    x = layers.Bidirectional(layers.LSTM(units, return_sequences=True, dropout=dropout))(layers.Dense(d)(seq))
    return layers.Dense(d, activation="relu")(layers.BatchNormalization()(x))


def lstm_conformer(shape, bias=0.0, d=64, units=64, blocks=2, dropout=0.2):
    inp = Input(shape)
    x = _lstm_branch(layers.Permute((2, 1))(inp), d, units, dropout)
    for _ in range(blocks):
        x = ConformerBlock(d, dr=dropout)(x)
    return _finish(inp, layers.GlobalAveragePooling1D()(x), "lstm_conformer", 128, dropout, 0, bias)


def complex_hybrid(shape, bias=0.0, d=64, units=64, blocks=2, dropout=0.2):
    inp = Input(shape)
    seq = layers.Permute((2, 1))(inp)
    a = layers.Reshape((shape[1], shape[0], 1))(seq)
    for f in (32, 64):
        a = layers.TimeDistributed(layers.Conv1D(f, 3, padding="same", activation="relu"))(a)
        a = layers.TimeDistributed(layers.BatchNormalization())(a)
    a = layers.Dense(d, activation="relu")(layers.TimeDistributed(layers.GlobalAveragePooling1D())(a))
    b = _lstm_branch(seq, d, units, dropout)
    c = layers.Dense(d)(seq)
    for _ in range(blocks):
        c = ConformerBlock(d, dr=dropout)(c)
    x = layers.Dense(d, activation="relu")(layers.Concatenate()([a, b, c]))
    x = ConformerBlock(d, dr=dropout)(layers.Dropout(dropout)(x))
    return _finish(inp, layers.GlobalAveragePooling1D()(x), "complex_hybrid", 256, dropout, 0, bias)


# ── new models on one window: they know which electrode is which ─────────────
def mlp(shape, bias=0.0, dropout=0.3):
    inp = Input(shape)
    x = layers.Flatten()(inp)
    for u in (128, 64):
        x = layers.Dropout(dropout)(layers.LayerNormalization()(layers.Dense(u, activation="relu")(x)))
    return _finish(inp, x, "mlp", 64, dropout, 1e-4, bias)


def channel_transformer(shape, bias=0.0, d=48, blocks=2, dropout=0.2):
    """One token per derivation, with a learned embedding of its position on the scalp."""
    inp = Input(shape)
    x = AddPosition()(layers.Dense(d)(inp))
    for _ in range(blocks):
        h = layers.LayerNormalization()(x)
        x = x + layers.Dropout(dropout)(layers.MultiHeadAttention(4, d // 4, dropout=dropout)(h, h))
        h = layers.Dense(2 * d, activation="gelu")(layers.LayerNormalization()(x))
        x = x + layers.Dropout(dropout)(layers.Dense(d)(h))
    x = layers.LayerNormalization()(x)
    x = layers.Concatenate()([layers.GlobalAveragePooling1D()(x), layers.GlobalMaxPooling1D()(x)])
    return _finish(inp, x, "channel_transformer", 64, dropout, 0, bias)


def _graph_encoder(x, units=(32, 32), dropout=0.2):
    """(..., 18, F) -> (..., 18, units). Residual graph convolutions over the electrode layout."""
    for u in units:
        h = layers.Activation("gelu")(layers.LayerNormalization()(GraphConv(u)(x)))
        h = layers.Dropout(dropout)(h)
        x = h + x if x.shape[-1] == u else h
    return x


def gcn(shape, bias=0.0, dropout=0.2):
    inp = Input(shape)
    x = AddPosition()(_graph_encoder(inp, dropout=dropout))
    x = layers.Concatenate()([layers.GlobalAveragePooling1D()(x), layers.GlobalMaxPooling1D()(x)])
    return _finish(inp, x, "gcn", 64, dropout, 1e-4, bias)


# ── new models on a sequence of past windows: real temporal context ──────────
def _embed_steps(inp, d, dropout, graph=False):
    """(T, 18, F) -> (T, d), the same encoder for every time step."""
    T, C, F = inp.shape[1:]
    x = _graph_encoder(inp, dropout=dropout) if graph else inp
    x = layers.Reshape((T, C * x.shape[-1]))(x)
    return layers.Dropout(dropout)(layers.LayerNormalization()(layers.Dense(d, activation="gelu")(x)))



def seq_bilstm(shape, bias=0.0, d=64, dropout=0.3, graph=False):
    inp = Input(shape)
    x = _embed_steps(inp, d, dropout, graph)
    x = layers.Bidirectional(layers.LSTM(d))(x)
    return _finish(inp, x, "gcn_bilstm" if graph else "seq_bilstm", 64, dropout, 0, bias)


def gcn_bilstm(shape, bias=0.0):
    return seq_bilstm(shape, bias, graph=True)


def tcn(shape, bias=0.0, d=64, dropout=0.2):
    inp = Input(shape)
    x = _embed_steps(inp, d, dropout)
    for rate in (1, 2, 4):
        h = layers.Conv1D(d, 3, padding="causal", dilation_rate=rate, activation="gelu")(x)
        h = layers.Conv1D(d, 3, padding="causal", dilation_rate=rate)(layers.Dropout(dropout)(h))
        x = layers.LayerNormalization()(x + h)
    x = layers.Concatenate()([layers.Flatten()(layers.Cropping1D((shape[0] - 1, 0))(x)),
                              layers.GlobalAveragePooling1D()(x)])
    return _finish(inp, x, "tcn", 64, dropout, 0, bias)


def seq_conformer(shape, bias=0.0, d=64, blocks=2, dropout=0.2):
    inp = Input(shape)
    x = AddPosition()(_embed_steps(inp, d, dropout))
    for _ in range(blocks):
        x = ConformerBlock(d, k=5, dr=dropout)(x)
    return _finish(inp, layers.GlobalAveragePooling1D()(x), "seq_conformer", 64, dropout, 0, bias)


def mamba(shape, bias=0.0, d=64, blocks=2, dropout=0.2):
    inp = Input(shape)
    x = _embed_steps(inp, d, dropout)
    for _ in range(blocks):
        x = SelectiveSSM(d, dr=dropout)(x)
    x = layers.LayerNormalization()(x)
    x = layers.Concatenate()([layers.Flatten()(layers.Cropping1D((shape[0] - 1, 0))(x)),
                              layers.GlobalAveragePooling1D()(x)])
    return _finish(inp, x, "mamba", 64, dropout, 0, bias)


# ── classical baselines on the flattened window ──────────────────────────────
def logreg(seed):
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=seed)


def random_forest(seed):
    from sklearn.ensemble import RandomForestClassifier
    return RandomForestClassifier(300, min_samples_leaf=5, class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=seed)


def boosting(seed):
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, l2_regularization=1.0,
                                          class_weight="balanced", early_stopping=False, random_state=seed)


MODELS = {
    "cnn2d": Spec(cnn2d, "original"),
    "conformer": Spec(conformer, "original", 2e-4),
    "bilstm": Spec(bilstm, "original"),
    "cnn_lstm": Spec(cnn_lstm, "original"),
    "lstm_conformer": Spec(lstm_conformer, "original", 2e-4),
    "complex_hybrid": Spec(complex_hybrid, "original", 2e-4),
    "logreg": Spec(logreg, "classical"),
    "random_forest": Spec(random_forest, "classical"),
    "boosting": Spec(boosting, "classical"),
    "mlp": Spec(mlp, "window"),
    "channel_transformer": Spec(channel_transformer, "window", 5e-4),
    "gcn": Spec(gcn, "window"),
    "seq_bilstm": Spec(seq_bilstm, "sequence"),
    "gcn_bilstm": Spec(gcn_bilstm, "sequence"),
    "tcn": Spec(tcn, "sequence"),
    "seq_conformer": Spec(seq_conformer, "sequence", 3e-4),
    "mamba": Spec(mamba, "sequence", 5e-4),
}


def resolve(names):
    """'all', a family name or a comma-separated list -> list of model names."""
    out = []
    for n in names.split(","):
        n = n.strip()
        hit = list(MODELS) if n == "all" else [m for m, s in MODELS.items() if s.family == n] or [n]
        unknown = [m for m in hit if m not in MODELS]
        if unknown:
            raise SystemExit(f"Unknown model {unknown[0]!r}. Choose from: {', '.join(MODELS)}")
        out += [m for m in hit if m not in out]
    return out
