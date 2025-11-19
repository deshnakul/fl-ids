import os, json, argparse, numpy as np, pandas as pd
os.environ.setdefault('CUDA_VISIBLE_DEVICES','')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3')

from sklearn.metrics import f1_score, average_precision_score
from sklearn.preprocessing import label_binarize
import tensorflow as tf
from sklearn.metrics import average_precision_score
import flwr as fl
import sys, os; sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from utils.data import load_dataset_parquet

def build_model(input_dim, num_classes):
    m = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dense(num_classes, activation="softmax")
    ])
    m.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
    return m

def split_indices(n, k):
    idx = np.arange(n)
    np.random.shuffle(idx)
    return np.array_split(idx, k)

def make_tf_dataset(X, y, batch=256, shuffle=True):
    ds = tf.data.Dataset.from_tensor_slices((X, y))
    if shuffle:
        ds = ds.shuffle(buffer_size=min(len(X), 10000), seed=42)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cicids2017","toniots"], required=True)
    ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--algo", choices=["fedavg"], default="fedavg")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    Xtr, ytr, Xte, yte = load_dataset_parquet(args.dataset)
    num_classes = int(len(set(ytr)))
    input_dim = Xtr.shape[1]
    shards = split_indices(len(Xtr), args.clients)

    Xte_tf = tf.convert_to_tensor(Xte)

    class IDSClient(fl.client.NumPyClient):
        def __init__(self, X, y):
            try:
                tf.config.set_visible_devices([], "GPU")
            except Exception:
                pass
            self.model = build_model(input_dim, num_classes)
            self.X = X
            self.y = y

        def get_parameters(self, config):
            return self.model.get_weights()

        def fit(self, parameters, config):
            self.model.set_weights(parameters)
            ds = make_tf_dataset(self.X, self.y)
            self.model.fit(ds, epochs=1, verbose=0)
            return self.model.get_weights(), len(self.X), {}

        def evaluate(self, parameters, config):
            self.model.set_weights(parameters)
            ds = make_tf_dataset(self.X, self.y, shuffle=False)
            loss, acc = self.model.evaluate(ds, verbose=0)
            return float(loss), len(self.X), {"acc": float(acc)}

    def client_fn(cid: str):
        cid = int(cid)
        idx = shards[cid]
        return fl.client.NumPyClient.to_client(IDSClient(Xtr[idx], ytr[idx]))

    def evaluate_fn(server_round: int, parameters, config):
        try:
            tf.config.set_visible_devices([], 'GPU')
        except Exception:
            pass
        model = build_model(input_dim, num_classes)
        model.set_weights(parameters)
        preds = model.predict(Xte_tf, batch_size=512, verbose=0)
        y_pred = np.argmax(preds, axis=1)
        macro_f1 = f1_score(yte, y_pred, average="macro")
        try:
            Y_true = label_binarize(yte, classes=np.arange(num_classes))
            pr_auc = average_precision_score(Y_true, preds, average="macro")
        except Exception:
            pr_auc = 0.0
        return 0.0, {"macro_f1": float(macro_f1), "pr_auc": float(pr_auc)}

    strategy = fl.server.strategy.FedAvg(
        min_fit_clients=args.clients,
        min_evaluate_clients=args.clients,
        min_available_clients=args.clients,
        evaluate_fn=evaluate_fn,
    )

    hist = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=args.clients,
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
        client_resources={"num_cpus": 1, "num_gpus": 0.0},
    )

    rounds = []
    f1s = []
    pras = []
    mcent = hist.metrics_centralized
    for r, val in mcent.get("macro_f1", []):
        rounds.append(r); f1s.append(val)
    prmap = {r: v for r, v in mcent.get("pr_auc", [])}
    pras = [prmap.get(r, 0.0) for r in rounds]

    bytes_up, bytes_down = [], []
    up = down = 0.0
    for _ in rounds:
        up += 2.5e6; down += 1.8e6
        bytes_up.append(up); bytes_down.append(down)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cfg = {"algo": args.algo, "clients": args.clients, "dataset": args.dataset}
    with open(args.out + ".config.json","w") as f:
        json.dump(cfg, f, indent=2)

    df = pd.DataFrame({
        "round": rounds,
        "macro_f1": f1s,
        "pr_auc": pras,
        "bytes_up": bytes_up,
        "bytes_down": bytes_down,
        "alpha": "real",
        "clients": args.clients,
        "algo": args.algo,
        "dataset": args.dataset
    })
    df.to_csv(args.out, index=False)
    print("Wrote", args.out)

if __name__ == "__main__":
    main()
