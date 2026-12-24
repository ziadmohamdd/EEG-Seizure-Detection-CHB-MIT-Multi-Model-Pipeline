"""Custom layers. All are registered, so saved .keras files load without custom_objects."""
import keras
import numpy as np
from keras import layers, ops

from ..constants import CHANNELS

register = keras.saving.register_keras_serializable(package="esd")


@register
class FeedForwardModule(layers.Layer):
    def __init__(self, d, ff=4, dr=0.1, **kw):
        super().__init__(**kw)
        self.cfg = dict(d=d, ff=ff, dr=dr)
        self.ln = layers.LayerNormalization()
        self.ff1 = layers.Dense(d * ff, activation="swish")
        self.dr1 = layers.Dropout(dr)
        self.ff2 = layers.Dense(d)
        self.dr2 = layers.Dropout(dr)

    def build(self, shape):
        self.ln.build(shape)
        self.ff1.build(shape)
        self.ff2.build((*shape[:-1], self.cfg["d"] * self.cfg["ff"]))
        super().build(shape)

    def call(self, x, training=False):
        h = self.dr1(self.ff1(self.ln(x)), training=training)
        return 0.5 * self.dr2(self.ff2(h), training=training) + x

    def get_config(self):
        return {**super().get_config(), **self.cfg}


@register
class ConvolutionModule(layers.Layer):
    def __init__(self, d, k=3, dr=0.1, **kw):
        super().__init__(**kw)
        self.cfg = dict(d=d, k=k, dr=dr)
        self.ln = layers.LayerNormalization()
        self.pw1 = layers.Conv1D(d * 2, 1)
        self.dw = layers.DepthwiseConv1D(k, padding="same", use_bias=False)
        self.bn = layers.BatchNormalization()
        self.pw2 = layers.Conv1D(d, 1)
        self.dr = layers.Dropout(dr)

    def build(self, shape):
        for layer in (self.ln, self.pw1, self.dw, self.bn, self.pw2):
            layer.build(shape)
        super().build(shape)

    def call(self, x, training=False):
        a, b = ops.split(self.pw1(self.ln(x)), 2, axis=-1)
        h = self.bn(self.dw(a * ops.sigmoid(b)), training=training)
        return self.dr(self.pw2(ops.silu(h)), training=training) + x

    def get_config(self):
        return {**super().get_config(), **self.cfg}


@register
class ConformerBlock(layers.Layer):
    def __init__(self, d, h=4, k=3, dr=0.1, **kw):
        super().__init__(**kw)
        self.cfg = dict(d=d, h=h, k=k, dr=dr)
        self.ff1 = FeedForwardModule(d, dr=dr)
        self.ln_sa = layers.LayerNormalization()
        self.mhsa = layers.MultiHeadAttention(num_heads=h, key_dim=d // h, dropout=dr)
        self.dr_sa = layers.Dropout(dr)
        self.conv = ConvolutionModule(d, k, dr)
        self.ff2 = FeedForwardModule(d, dr=dr)
        self.ln = layers.LayerNormalization()

    def build(self, shape):
        for layer in (self.ff1, self.ln_sa, self.conv, self.ff2, self.ln):
            layer.build(shape)
        self.mhsa.build(shape, shape)
        super().build(shape)

    def call(self, x, training=False):
        x = self.ff1(x, training=training)
        h = self.ln_sa(x)
        x = x + self.dr_sa(self.mhsa(h, h, training=training), training=training)
        return self.ln(self.ff2(self.conv(x, training=training), training=training))

    def get_config(self):
        return {**super().get_config(), **self.cfg}


@register
class AddPosition(layers.Layer):
    """Learned embedding per position (electrode or time step)."""

    def build(self, shape):
        self.pos = self.add_weight(shape=(shape[-2], shape[-1]), initializer="random_normal", name="pos")
        super().build(shape)

    def call(self, x):
        return x + self.pos


def electrode_adjacency():
    """Derivations are neighbours if they share an electrode; symmetric normalization."""
    ends = [set(c.split("-")) for c in CHANNELS]
    A = np.array([[float(bool(a & b)) for b in ends] for a in ends])     # includes self loops
    d = A.sum(axis=1)
    return A / np.sqrt(np.outer(d, d))


@register
class GraphConv(layers.Layer):
    """x' = (A_electrodes + A_learned) x W over the 18 derivations. Input (..., 18, features)."""

    def __init__(self, units, **kw):
        super().__init__(**kw)
        self.units = units

    def build(self, shape):
        self.A = ops.convert_to_tensor(electrode_adjacency(), dtype="float32")
        self.extra = self.add_weight(shape=(len(CHANNELS), len(CHANNELS)), initializer="zeros", name="extra")
        self.w = self.add_weight(shape=(shape[-1], self.units), initializer="glorot_uniform", name="w")
        self.own = self.add_weight(shape=(shape[-1], self.units), initializer="glorot_uniform", name="own")
        self.b = self.add_weight(shape=(self.units,), initializer="zeros", name="b")
        super().build(shape)

    def call(self, x):
        A = ops.cast(self.A, x.dtype) + self.extra
        return ops.matmul(ops.matmul(A, x), self.w) + ops.matmul(x, self.own) + self.b

    def compute_output_shape(self, shape):
        return (*shape[:-1], self.units)

    def get_config(self):
        return {**super().get_config(), "units": self.units}


@register
class SelectiveSSM(layers.Layer):
    """Compact Mamba-style block (Gu and Dao, 2023): causal conv, input-dependent state space, gate.

    Written with a plain loop over a short, fixed number of steps. It follows the published
    equations but is not the optimized official kernel.
    """

    def __init__(self, d, state=8, expand=2, k=3, dr=0.1, **kw):
        super().__init__(**kw)
        self.cfg = dict(d=d, state=state, expand=expand, k=k, dr=dr)
        self.inner = d * expand
        self.ln = layers.LayerNormalization()
        self.inp = layers.Dense(2 * self.inner)
        self.conv = layers.Conv1D(self.inner, k, padding="causal", groups=1)
        self.to_b = layers.Dense(state, use_bias=False)
        self.to_c = layers.Dense(state, use_bias=False)
        self.to_dt = layers.Dense(self.inner, bias_initializer=keras.initializers.Constant(-2.0))
        self.out = layers.Dense(d)
        self.dr = layers.Dropout(dr)

    def build(self, shape):
        inner = (*shape[:-1], self.inner)
        self.ln.build(shape)
        self.inp.build(shape)
        for layer in (self.conv, self.to_b, self.to_c, self.to_dt, self.out):
            layer.build(inner)
        n = self.cfg["state"]
        self.log_a = self.add_weight(
            shape=(self.inner, n), name="log_a",
            initializer=lambda s, dtype=None: ops.log(
                ops.tile(ops.arange(1, n + 1, dtype="float32")[None], (s[0], 1))))
        self.skip = self.add_weight(shape=(self.inner,), initializer="ones", name="skip")
        self.steps = shape[1]
        super().build(shape)

    def call(self, x, training=False):
        u, gate = ops.split(self.inp(self.ln(x)), 2, axis=-1)
        u = ops.silu(self.conv(u))
        B, C, dt = self.to_b(u), self.to_c(u), ops.softplus(self.to_dt(u))
        A = -ops.exp(self.log_a)
        h = ops.zeros_like(u[:, 0, :, None] * A)
        ys = []
        for t in range(self.steps):
            d = dt[:, t, :, None]
            h = ops.exp(d * A) * h + d * B[:, t, None, :] * u[:, t, :, None]
            ys.append(ops.sum(h * C[:, t, None, :], axis=-1))
        y = ops.stack(ys, axis=1) + self.skip * u
        return x + self.dr(self.out(y * ops.silu(gate)), training=training)

    def get_config(self):
        return {**super().get_config(), **self.cfg}
