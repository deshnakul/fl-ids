# ~/research/fl-ids/client/client.py
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ.setdefault("TF_VISIBLE_DEVICES", "")  # keep TF off the GPU during torch runs

import torch
torch.set_num_threads(2)  # keep CPU threads modest to lower RAM pressure

import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import flwr as fl

# ------------------ Dataset loader hook ------------------
try:
    from utils.data import load_dataset_parquet as _load_ds  # your repo loader
except Exception:
    _load_ds = None
    print("[FL Client] WARNING: utils.data.load_dataset_parquet not found.")


print(f"[FL Client] Using device probe (torch): cuda_available={torch.cuda.is_available()}")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[FL Client] DEVICE={DEVICE} | CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")


# ------------------ Model builders ------------------
_ext_build_model = None
try:
    # if you have a torch-specific builder
    from utils.model_torch import build_model as _ext_build_model  # optional path
except Exception:
    try:
        # generic builder that returns a torch.nn.Module
        from utils.model import build_model as _ext_build_model
    except Exception:
        _ext_build_model = None


def _fallback_model(input_dim: int, n_classes: int) -> nn.Module:
    """Simple MLP fallback if no external builder is available."""
    return nn.Sequential(
        nn.Linear(input_dim, 256), nn.ReLU(),
        nn.Linear(256, 128), nn.ReLU(),
        nn.Linear(128, n_classes),
    )


def build_model(dataset_name: str, input_dim: int, n_classes: int) -> nn.Module:
    if _ext_build_model is not None:
        try:
            m = _ext_build_model(input_dim, n_classes)
            assert isinstance(m, nn.Module), "utils.model.build_model must return torch.nn.Module"
            return m
        except Exception as e:
            print(f"[FL Client] utils.model build_model failed ({e}); using fallback.")
    return _fallback_model(input_dim, n_classes)


# ------------------ Dataset → DataLoaders ------------------
def _split_train_val(X: np.ndarray, y: np.ndarray, val_ratio: float = 0.2, seed: int = 42):
    N = len(X)
    idx = np.arange(N)
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    k = int(round(N * (1 - val_ratio)))
    tr, va = idx[:k], idx[k:]
    return (X[tr], y[tr]), (X[va], y[va])


def _as_loader(X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool):
    Xt = torch.as_tensor(X, dtype=torch.float32, device="cpu")
    yt = torch.as_tensor(y, dtype=torch.long,     device="cpu")
    ds = TensorDataset(Xt, yt)
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=True,
    )


def prepare_loaders(
    dataset: str,
    batch_size: int = 1024,
    max_train_samples: int | None = None,
    max_eval_samples: int | None = 50000,
):
    """
    Generic loader wrapper around utils.data.load_dataset_parquet.

    max_train_samples: upper cap on training rows (for huge sets like BoT-IoT).
    max_eval_samples : upper cap on eval rows to keep memory reasonable.
    """

    if _load_ds is None:
        raise RuntimeError(
            "utils.data.load_dataset_parquet not found. "
            "Please implement it or adjust client/client.py to your loader."
        )

    res = _load_ds(name=dataset)

    # Normalize possible return formats
    if isinstance(res, dict) and "train" in res and "test" in res:
        (Xtr, ytr) = res["train"]
        (Xte,  yte) = res["test"]
        K = int(res.get("n_classes", max(int(ytr.max()), int(yte.max())) + 1))
    elif isinstance(res, (list, tuple)) and len(res) >= 3 and isinstance(res[0], (list, tuple)) and isinstance(res[1], (list, tuple)):
        (Xtr, ytr) = res[0]
        (Xte,  yte) = res[1]
        K = int(res[2])
    elif isinstance(res, (list, tuple)) and len(res) == 4 and all(hasattr(a, "shape") for a in res):
        Xtr, ytr, Xte, yte = res
        K = int(max(int(np.max(ytr)), int(np.max(yte))) + 1)
    elif isinstance(res, (list, tuple)) and len(res) >= 3:
        X, y, K = res[0], res[1], int(res[2])
        (Xtr, ytr), (Xte, yte) = _split_train_val(np.asarray(X), np.asarray(y))
    else:
        raise RuntimeError("Unrecognized return from utils.data.load_dataset_parquet")

    Xtr = np.asarray(Xtr, dtype=np.float32)
    ytr = np.asarray(ytr, dtype=np.int64)
    Xte = np.asarray(Xte, dtype=np.float32)
    yte = np.asarray(yte, dtype=np.int64)

    rng = np.random.default_rng(123)

    # ---- apply global training cap, especially for BoT-IoT ----
    if max_train_samples is not None and len(Xtr) > max_train_samples:
        idx = rng.choice(len(Xtr), size=max_train_samples, replace=False)
        Xtr = Xtr[idx]
        ytr = ytr[idx]
        print(f"[FL Client] {dataset}: downsampled train to {len(Xtr)} rows (max_train_samples={max_train_samples})")

    # ---- cap eval size to keep memory under control ----
    if max_eval_samples is not None and len(Xte) > max_eval_samples:
        idx = rng.choice(len(Xte), size=max_eval_samples, replace=False)
        Xte = Xte[idx]
        yte = yte[idx]
        print(f"[FL Client] {dataset}: downsampled eval to {len(Xte)} rows (max_eval_samples={max_eval_samples})")

    input_dim = int(Xtr.shape[1])
    n_classes = int(K)

    train_loader = _as_loader(Xtr, ytr, batch_size=batch_size, shuffle=True)
    val_loader   = _as_loader(Xte, yte, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, input_dim, n_classes


# ------------------ Flower NumPyClient (Torch + CUDA) ------------------
def _to_dev(x):
    return x.to(DEVICE, non_blocking=True) if hasattr(x, "to") else x


def _state_dict_to_weights(sd):
    return [p.detach().cpu().numpy() for _, p in sd.items()]


def _weights_to_state_dict(weights, model):
    sd = model.state_dict()
    for (k, _), w in zip(sd.items(), weights):
        t = torch.as_tensor(w, device=DEVICE, dtype=sd[k].dtype)
        sd[k] = t
    return sd


class TorchFLClient(fl.client.NumPyClient):
    def __init__(
        self,
        dataset: str,
        batch_size: int = 1024,
        local_epochs: int = 1,
        mu: float = 0.0,
        screen_tau: float = 0.0,
        max_train_samples: int | None = None,
    ):
        self.dataset = dataset
        self.batch_size = batch_size
        self.local_epochs = local_epochs
        self.mu = mu
        self.screen_tau = screen_tau
        self.max_train_samples = max_train_samples

        (
            self.train_loader,
            self.val_loader,
            input_dim,
            n_classes,
        ) = prepare_loaders(
            dataset,
            batch_size=batch_size,
            max_train_samples=max_train_samples,
        )

        self.model = build_model(dataset, input_dim, n_classes).to(DEVICE)
        assert next(self.model.parameters()).is_cuda or DEVICE.type == "cpu", \
            "Model failed to move to DEVICE"

        self.crit = nn.CrossEntropyLoss()
        self.opt  = torch.optim.Adam(self.model.parameters(), lr=1e-3)

    # --- Flower hooks ---
    def get_parameters(self, config):
        return _state_dict_to_weights(self.model.state_dict())

    def fit(self, parameters, config):
        self.model.load_state_dict(_weights_to_state_dict(parameters, self.model))
        self.model.to(DEVICE).train()

        # Snapshot for FedProx proximal term
        if self.mu and self.mu > 0:
            with torch.no_grad():
                global_sd = {k: p.clone().detach() for k, p in self.model.state_dict().items()}
        else:
            global_sd = None

        n_seen = 0
        last_loss = 0.0

        for _ in range(int(self.local_epochs)):
            for xb, yb in self.train_loader:
                xb, yb = _to_dev(xb), _to_dev(yb)
                self.opt.zero_grad(set_to_none=True)
                logits = self.model(xb)
                loss = self.crit(logits, yb)

                # FedProx proximal regularization
                if self.mu and self.mu > 0 and global_sd is not None:
                    prox = torch.zeros((), device=DEVICE)
                    for k, p in self.model.state_dict().items():
                        g = global_sd.get(k, None)
                        if g is not None and p.dtype.is_floating_point:
                            prox = prox + torch.sum((p - g) ** 2)
                    loss = loss + (self.mu / 2.0) * prox

                loss.backward()
                self.opt.step()
                n_seen += xb.size(0)
                last_loss = float(loss.detach().cpu().item())

        return _state_dict_to_weights(self.model.state_dict()), n_seen, {"loss": last_loss}

    def evaluate(self, parameters, config):
        self.model.load_state_dict(_weights_to_state_dict(parameters, self.model))
        self.model.to(DEVICE).eval()

        from sklearn.metrics import f1_score, average_precision_score

        ys, ps = [], []
        total_loss = 0.0
        with torch.no_grad():
            for xb, yb in self.val_loader:
                xb, yb = _to_dev(xb), _to_dev(yb)
                logits = self.model(xb)
                loss = self.crit(logits, yb)
                total_loss += float(loss.detach().cpu().item()) * xb.size(0)
                probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
                ps.append(probs)
                ys.append(yb.detach().cpu().numpy())

        y_true = np.concatenate(ys, axis=0)
        y_prob = np.concatenate(ps, axis=0)
        y_pred = y_prob.argmax(axis=1)

        macro_f1 = float(f1_score(y_true, y_pred, average="macro"))

        # macro PR-AUC across classes
        try:
            C = y_prob.shape[1]
            y_true_oh = np.eye(C, dtype=int)[y_true]
            pr_aucs = [average_precision_score(y_true_oh[:, c], y_prob[:, c]) for c in range(C)]
            pr_auc_macro = float(np.nanmean(pr_aucs))
        except Exception:
            pr_auc_macro = float("nan")

        n = len(y_true)
        avg_loss = float(total_loss / max(n, 1))
        return avg_loss, n, {"macro_f1": macro_f1, "pr_auc": pr_auc_macro}


# ------------------ make_client_fn for Flower simulation ------------------
def make_client_fn(
    dataset: str,
    batch_size: int,
    local_epochs: int,
    mu: float,
    screen_tau: float,
    max_train_samples: int | None = None,
):
    """
    Build a Flower client_fn for FedShield (Torch client).

    max_train_samples will be used inside TorchFLClient/prepare_loaders to
    downsample huge datasets like BoT-IoT so we don't OOM.
    """

    def client_fn(cid: str):
        # (cid is ignored here; each "client" sees the same dataset split,
        # which is fine for your current FedShield "real" story)
        return TorchFLClient(
            dataset=dataset,
            batch_size=batch_size,
            local_epochs=local_epochs,
            mu=mu,
            screen_tau=screen_tau,
            max_train_samples=max_train_samples,
        )

    return client_fn
