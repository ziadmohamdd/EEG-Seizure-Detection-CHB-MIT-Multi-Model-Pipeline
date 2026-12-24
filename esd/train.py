"""Train and evaluate models over folds and seeds. Finished runs are skipped.

    python -m esd.train --data features/ --models all --split patient --folds 5 --seeds 0,1,2 --out runs/v2
    python -m esd.train --data dataset_A.csv --models original --split random --scaling legacy --out runs/old_scaling
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from . import metrics as M
from .data import Scaler, load, make_splits, sequence_index
from .models import MODELS, resolve

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def sample_epoch(y, idx, neg_ratio, rng):
    """All seizure windows plus neg_ratio times as many background windows, redrawn every epoch."""
    pos, neg = idx[y[idx] == 1], idx[y[idx] == 0]
    if neg_ratio:
        neg = rng.choice(neg, min(len(neg), int(neg_ratio * len(pos))), replace=False)
    return rng.permutation(np.concatenate([pos, neg]))


def make_batches(X, y, idx, seq, batch, seed=0, neg_ratio=0, train=False):
    import keras

    class Batches(keras.utils.PyDataset):
        def __init__(self):
            super().__init__()
            self.rng = np.random.default_rng(seed)
            self.order = sample_epoch(y, idx, neg_ratio, self.rng) if train else idx
            n, n1 = len(self.order), int(y[self.order].sum())
            self.weight = np.array([n / (2 * (n - n1)), n / (2 * n1)], np.float32) if train else None
            self.log_odds = float(np.log(n1 / (n - n1))) if train else 0.0

        def __len__(self):
            return int(np.ceil(len(self.order) / batch))

        def __getitem__(self, i):
            j = self.order[i * batch:(i + 1) * batch]
            x = X[j] if seq is None else X[seq[j]]
            return (x, y[j].astype(np.float32)[:, None], self.weight[y[j]]) if train else (x,)

        def on_epoch_end(self):
            if train:
                self.order = sample_epoch(y, idx, neg_ratio, self.rng)

    return Batches()


def make_optimizer(name, lr):
    import keras
    if name == "adamw":
        return keras.optimizers.AdamW(lr, weight_decay=1e-4, clipnorm=1.0)
    return {"adam": keras.optimizers.Adam, "nadam": keras.optimizers.Nadam}[name](lr, clipnorm=1.0)


def fit_keras(name, X, y, tr, va, te, seq, a, seed, ckpt):
    import keras

    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    spec = MODELS[name]
    train = make_batches(X, y, tr, seq, a.batch, seed, a.neg_ratio, train=True)
    predict = lambda idx: model.predict(make_batches(X, y, idx, seq, 2048), verbose=0).ravel()
    shape = X.shape[1:] if seq is None else (seq.shape[1], *X.shape[1:])
    model = spec.build(shape, bias=float(np.clip(train.log_odds, -3.0, 0.0)))
    model.compile(make_optimizer(a.optimizer, a.lr or spec.lr), "binary_crossentropy")

    class ExactValidation(keras.callbacks.Callback):
        """Rank-based validation scores. Keras' own AUC uses 200 fixed bins and can read 0.5."""
        def on_epoch_end(self, epoch, logs=None):
            m = M.window_metrics(y[va], predict(va))
            logs["val_roc"], logs["val_ap"] = m["auc"], m["auprc"]

    hist = model.fit(train, epochs=a.epochs, verbose=a.verbose, callbacks=[
        ExactValidation(),                                      # must run before the others
        keras.callbacks.EarlyStopping("val_roc", mode="max", patience=a.patience, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau("val_roc", mode="max", factor=0.5, patience=4, min_lr=1e-6),
        keras.callbacks.TerminateOnNaN(),
    ]).history
    if ckpt:
        model.save(ckpt)
    return predict(va), predict(te), dict(
        params=model.count_params(), epochs=len(hist["loss"]), best_epoch=int(np.argmax(hist["val_roc"])) + 1,
        history={k: [round(float(v), 5) for v in hist[k]] for k in ("loss", "val_roc", "val_ap")})


def fit_classical(name, X, y, tr, va, te, a, seed):
    idx = sample_epoch(y, tr, a.neg_ratio, np.random.default_rng(seed))
    flat = lambda i: X[i].reshape(len(i), -1)
    clf = MODELS[name].build(seed).fit(flat(idx), y[idx])
    prob = lambda i: np.concatenate(
        [clf.predict_proba(flat(i[j:j + 100_000]))[:, 1] for j in range(0, len(i), 100_000)])
    return prob(va), prob(te), {}


def score(w, va, te, p_va, p_te, split, a):
    out = dict(val=M.window_metrics(w.y[va], p_va), test=M.window_metrics(w.y[te], p_te))
    thr = M.choose_window_threshold(w.y[va], p_va)
    out["window_point"] = M.operating_point(w.y[te], p_te, thr)
    if split != "random":            # events need whole, unseen recordings
        s_va = M.smooth(p_va, M.split_runs(w.record[va], w.start[va]), a.smooth)
        s_te = M.smooth(p_te, M.split_runs(w.record[te], w.start[te]), a.smooth)
        thr = M.choose_event_threshold(s_va, w.record[va], w.start[va], w.intervals, a.max_fa)
        out["events"] = dict(threshold=thr, **M.event_metrics(s_te, w.record[te], w.start[te], w.intervals, thr))
    return out


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="feature folder from esd.preprocess, or dataset_A.csv / dataset_B.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="all", help="all, original, classical, window, sequence, or names")
    ap.add_argument("--split", choices=["patient", "record", "random"], default="patient")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--split-seed", type=int, default=42)
    ap.add_argument("--scaling", choices=["log", "raw", "legacy"], default="log",
                    help="log: log power, z-scored. raw: raw power, z-scored. legacy: the old bug (std + 1e-8)")
    ap.add_argument("--features", choices=["all", "bands"], default="all")
    ap.add_argument("--seq-len", type=int, default=16, help="past windows per sequence (16 = 34 s)")
    ap.add_argument("--neg-ratio", type=float, default=20, help="background per seizure window per epoch, 0 = all")
    ap.add_argument("--train-max-ptp", type=float, default=0, help="drop training windows above this uV, 0 = keep")
    ap.add_argument("--optimizer", choices=["adam", "nadam", "adamw"], default="adam")
    ap.add_argument("--lr", type=float, default=0, help="0 = the model's own default")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--smooth", type=int, default=3, help="windows in the causal moving average")
    ap.add_argument("--max-fa", type=float, default=1.0, help="false alarms per hour allowed on validation")
    ap.add_argument("--save-models", action="store_true")
    ap.add_argument("--verbose", type=int, default=0)
    return ap


RUN_KEYS = ("data", "split", "folds", "split_seed", "scaling", "features", "seq_len", "neg_ratio", "train_max_ptp",
            "optimizer", "lr", "batch", "epochs", "patience", "smooth", "max_fa")


def main(argv=None):
    a = parser().parse_args(argv)
    names, seeds = resolve(a.models), [int(s) for s in a.seeds.split(",")]
    is_csv = a.data.lower().endswith(".csv")
    if a.scaling != "log" and not is_csv:
        raise SystemExit("--scaling raw/legacy only applies to the old CSV files")
    if a.split == "random":
        dropped = [n for n in names if MODELS[n].family == "sequence"]
        names = [n for n in names if n not in dropped]
        if dropped:
            print("Skipping sequence models: with a random window split their input would contain test windows.")
    if not names:
        raise SystemExit("No models left to run")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    config = {k: getattr(a, k) for k in RUN_KEYS}
    cfg_file = out / "config.json"
    if cfg_file.exists() and json.loads(cfg_file.read_text()) != config:
        raise SystemExit(f"{out} holds runs with other settings. Use a new --out folder.")
    cfg_file.write_text(json.dumps(config, indent=1))

    # The random split keeps the empty windows, so its test set matches the original benchmark.
    w = load(a.data, "log" if a.scaling == "log" else "raw", drop_empty=a.split != "random")
    if a.features == "bands":
        w.X, w.feature_names = w.X[:, :, :5], w.feature_names[:5]
    print(f"{len(w):,} windows, {int(w.y.sum()):,} seizure, {len(np.unique(w.subject))} subjects, "
          f"{sum(map(len, w.intervals.values()))} seizures, features {w.feature_names}")
    seq = None
    if any(MODELS[n].family == "sequence" for n in names):
        seq = sequence_index(w.record, w.start, a.seq_len)

    for fold, (tr, va, te) in enumerate(make_splits(w, a.split, a.folds, a.split_seed)):
        todo = [(n, s) for n in names for s in seeds if not (out / f"{n}_f{fold}_s{s}.json").exists()]
        if not todo:
            continue
        if a.train_max_ptp:
            tr = tr[w.ptp[tr] <= a.train_max_ptp]
        X = Scaler(legacy_eps=a.scaling == "legacy").fit(w.X, tr).transform(w.X)
        for name, seed in todo:
            run = f"{name}_f{fold}_s{seed}"
            t0 = time.time()
            if MODELS[name].family == "classical":
                p_va, p_te, info = fit_classical(name, X, w.y, tr, va, te, a, seed)
            else:
                s = seq if MODELS[name].family == "sequence" else None
                p_va, p_te, info = fit_keras(name, X, w.y, tr, va, te, s, a, seed,
                                             out / f"{run}.keras" if a.save_models else None)
            row = dict(model=name, fold=fold, seed=seed, minutes=round((time.time() - t0) / 60, 2),
                       test_subjects=sorted(set(map(str, w.subject[te]))) if a.split == "patient" else None,
                       **score(w, va, te, p_va, p_te, a.split, a), **info)
            np.savez_compressed(out / f"{run}.npz", va=va, te=te, p_va=p_va.astype(np.float32),
                                p_te=p_te.astype(np.float32))
            (out / f"{run}.json").write_text(json.dumps(row, indent=1))     # last, so it marks the run finished
            ev = row.get("events", {})
            print(f"{run}: test AUC {row['test']['auc']:.3f}, AUPRC {row['test']['auprc']:.3f}" + (
                f", {ev['detected']}/{ev['seizures']} seizures, {ev['false_alarms_per_hour']:.2f} FA/h" if ev else "")
                + f", {row['minutes']} min", flush=True)


if __name__ == "__main__":
    main()
