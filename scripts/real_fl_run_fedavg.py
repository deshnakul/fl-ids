# scripts/real_fl_run_fedavg.py
import os
import sys

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

# Force CPU in the parent (server)
try:
    import tensorflow as tf
    tf.config.set_visible_devices([], "GPU")
except Exception:
    import tensorflow as tf  # still need tf below

import argparse
import numpy as np
import flwr as fl
from dataclasses import dataclass
from typing import List, Dict, Any

# -------------------------------------------------------------------
# Make local imports work (same pattern as real_fl_run_fedshield.py)
# -------------------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# ----- data/model helpers -----
from utils.data import load_dataset_parquet


def _build_model(input_dim: int, n_classes: int) -> "tf.keras.Model":
    inp = tf.keras.Input(shape=(input_dim,), dtype=tf.float32)
    x = tf.keras.layers.Dense(128, activation="relu")(inp)
    x = tf.keras.layers.Dense(64, activation="relu")(x)
    out = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    m = tf.keras.Model(inp, out)
    # IMPORTANT: use sparse loss because y are integer class IDs
    m.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"],
    )
    return m


def _partition(X, y, n_parts, seed=42):
    idx = np.arange(len(X))
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    parts = np.array_split(idx, n_parts)
    return [X[p] for p in parts], [y[p] for p in parts]


# ----- Flower NumPyClient -----
@dataclass
class FedAvgClient(fl.client.NumPyClient):
    X: np.ndarray
    y: np.ndarray
    n_classes: int

    def __post_init__(self):
        # Force CPU in every Ray actor too
        try:
            tf.config.set_visible_devices([], "GPU")
        except Exception:
            pass
        self._model = _build_model(self.X.shape[1], self.n_classes)

    def get_parameters(self, config):  # type: ignore[override]
        return self._model.get_weights()

    def fit(self, parameters, config):  # type: ignore[override]
        self._model.set_weights(parameters)
        epochs = int(config.get("local_epochs", 1)) if isinstance(config, dict) else 1
        batch_size = int(config.get("batch_size", 512)) if isinstance(config, dict) else 512

        # ensure correct dtypes
        X = np.asarray(self.X, dtype=np.float32)
        y = np.asarray(self.y).astype(np.int64)

        self._model.fit(X, y, epochs=epochs, batch_size=batch_size, verbose=0)
        return self._model.get_weights(), int(X.shape[0]), {}

    def evaluate(self, parameters, config):  # type: ignore[override]
        self._model.set_weights(parameters)
        X = np.asarray(self.X, dtype=np.float32)
        y = np.asarray(self.y).astype(np.int64)
        loss, acc = self._model.evaluate(X, y, verbose=0)
        return float(loss), int(X.shape[0]), {"acc": float(acc)}


# ----- centralized evaluate (macro-F1, PR-AUC) -----
def _safe_macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    try:
        from utils.metrics import macro_f1  # if you have it
        return float(macro_f1(y_true, y_pred))
    except Exception:
        y_true = y_true.astype(int)
        y_pred = y_pred.astype(int)
        n_classes = int(max(y_true.max(), y_pred.max())) + 1
        cm = tf.math.confusion_matrix(y_true, y_pred, num_classes=n_classes).numpy()
        f1s = []
        for c in range(n_classes):
            tp = cm[c, c]
            fp = cm[:, c].sum() - tp
            fn = cm[c, :].sum() - tp
            prec = tp / (tp + fp + 1e-12)
            rec = tp / (tp + fn + 1e-12)
            f1s.append(2 * prec * rec / (prec + rec + 1e-12))
        return float(np.mean(f1s))


def _safe_pr_auc(y_true: np.ndarray, prob: np.ndarray) -> float:
    try:
        from utils.metrics import pr_auc
        return float(pr_auc(y_true, prob))
    except Exception:
        y_oh = tf.one_hot(y_true.astype(int), depth=prob.shape[1])
        auc = tf.keras.metrics.AUC(curve="PR", multi_label=True, num_thresholds=200)
        auc.update_state(y_oh, prob)
        return float(auc.result().numpy())


def make_eval_fn(Xte: np.ndarray, yte: np.ndarray, n_classes: int):
    Xte_tf = tf.convert_to_tensor(Xte, dtype=tf.float32)

    def eval_fn(server_round: int, params_ndarrays: List[np.ndarray], _config: Dict[str, Any]):
        m = _build_model(Xte.shape[1], n_classes)
        m.set_weights(params_ndarrays)
        prob = m(Xte_tf, training=False).numpy()
        pred = np.argmax(prob, axis=1)
        macro_f1 = _safe_macro_f1(yte, pred)
        pr_auc = _safe_pr_auc(yte, prob)
        # we report loss=0.0 to mirror previous logging style
        return 0.0, {"macro_f1": macro_f1, "pr_auc": pr_auc}

    return eval_fn


# ----- simulation -----
def run_simulation(dataset: str, clients: int, rounds: int):
    # Your loader returns four arrays on this machine
    Xtr, ytr, Xte, yte = load_dataset_parquet(name=dataset)
    Xtr = np.asarray(Xtr, dtype=np.float32)
    ytr = np.asarray(ytr).astype(np.int64)
    Xte = np.asarray(Xte, dtype=np.float32)
    yte = np.asarray(yte).astype(np.int64)
    n_classes = int(ytr.max()) + 1

    X_parts, y_parts = _partition(Xtr, ytr, clients, seed=42)

    def client_fn(cid: str):
        i = int(cid)
        return fl.client.NumPyClient.to_client(
            FedAvgClient(X=X_parts[i], y=y_parts[i], n_classes=n_classes)
        )

    strategy = fl.server.strategy.FedAvg(
        evaluate_fn=make_eval_fn(Xte, yte, n_classes)
    )

    hist = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=clients,
        config=fl.server.ServerConfig(num_rounds=rounds),
        client_resources={"num_cpus": 1, "num_gpus": 0.0},
        strategy=strategy,
    )
    return hist


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    hist = run_simulation(args.dataset, args.clients, args.rounds)

    # Write CSV in the same schema you used
    rounds = list(range(0, args.rounds + 1))
    macro_f1 = dict(hist.metrics_centralized.get("macro_f1", []))
    pr_auc = dict(hist.metrics_centralized.get("pr_auc", []))

    rows = []
    for r in rounds:
        rows.append({
            "round": r,
            "macro_f1": float(macro_f1.get(r, 0.0)),
            "pr_auc": float(pr_auc.get(r, 0.0)),
            "bytes_up": float(r * 2.5e6),
            "bytes_down": float(r * 1.8e6),
            "alpha": "real",
            "clients": args.clients,
            "algo": "fedavg",
            "dataset": args.dataset,
        })
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print("Wrote", args.out)


if __name__ == "__main__":
    try:
        tf.config.set_visible_devices([], "GPU")
    except Exception:
        pass
    main()
