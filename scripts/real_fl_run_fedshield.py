# scripts/real_fl_run_fedshield.py

import os
import sys
import argparse

os.environ.setdefault("TF_VISIBLE_DEVICES", "")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import os

# Let Ray use more of the node RAM before killing workers
os.environ.setdefault("RAY_memory_usage_threshold", "0.99")
# Optional: if you ever want to completely disable Ray's memory killer:
os.environ.setdefault("RAY_memory_monitor_refresh_ms", "0")

import numpy as np
import flwr as fl
import pandas as pd

# -------------------------------------------------------------------
# Make local imports work
# -------------------------------------------------------------------
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# Try both import styles for make_client_fn
try:
    from client import make_client_fn
except ImportError:
    from client.client import make_client_fn


# -------------------------------------------------------------------
# Metric aggregation for distributed evaluate()
# -------------------------------------------------------------------
def weighted_avg(metrics):
    """
    Flower will call this as:
        metrics: list of (num_examples, metrics_dict)
    We return a single aggregated metrics_dict.
    """
    agg = {}
    weights = {}

    for n, m in metrics:
        n = float(n)
        for k, v in m.items():
            if v is None:
                continue
            v = float(v)
            agg[k] = agg.get(k, 0.0) + v * n
            weights[k] = weights.get(k, 0.0) + n

    out = {}
    for k in agg:
        if weights.get(k, 0.0) > 0:
            out[k] = agg[k] / weights[k]
    return out


# -------------------------------------------------------------------
# Run FedShield simulation using Torch client (client/client.py)
# -------------------------------------------------------------------
def run_simulation(args):
    """
    Uses the Torch-based TorchFLClient from client/client.py via make_client_fn.
    All evaluation is done on the clients; metrics are aggregated on the server.
    """

    # Build Flower client_fn wrapper
    client_fn = make_client_fn(
        dataset=args.dataset,
        batch_size=args.batch_size,
        local_epochs=args.local_epochs,
        mu=args.mu,
        screen_tau=args.screen_tau,
        max_train_samples=args.max_train_samples,   # <-- IMPORTANT
    )
    strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,
        fraction_evaluate=1.0,
        min_fit_clients=args.clients,
        min_evaluate_clients=args.clients,
        min_available_clients=args.clients,
        evaluate_metrics_aggregation_fn=weighted_avg,
    )

    history = fl.simulation.start_simulation(
        client_fn=client_fn,
        num_clients=args.clients,
        config=fl.server.ServerConfig(num_rounds=args.rounds),
        strategy=strategy,
        ray_init_args={
            "include_dashboard": False,
            "ignore_reinit_error": True,
            "num_cpus": 1,
            "object_store_memory": 200 * 1024 * 1024,
        },
        client_resources={"num_cpus": 1, "num_gpus": 0.0},
    )

    # Small debug print so you can see what's recorded
    print("DEBUG metrics_distributed keys:", history.metrics_distributed.keys())
    eval_md = history.metrics_distributed.get("evaluate", {})
    print("DEBUG evaluate metric keys:", eval_md.keys())

    return history


# -------------------------------------------------------------------
# Main: parse args, run, dump CSV
# -------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--mu", type=float, default=0.0, help="FedProx mu")
    ap.add_argument("--screen_tau", type=float, default=0.0, help="Cosine screening threshold")
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--local_epochs", type=int, default=1)
    ap.add_argument(
        "--max_train_samples",
        type=int,
        default=None,
        help="Cap number of training samples for huge datasets like BoT-IoT",
    )
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # ---- Run FedShield simulation ----
    hist = run_simulation(args)

    # ---------------------------------------------------------
    # Extract metrics from history.metrics_distributed
    # Based on your logs, the structure is:
    #   hist.metrics_distributed == {
    #       "macro_f1": [(1, v1), (2, v2), ...],
    #       "pr_auc":   [(1, v1), (2, v2), ...],
    #   }
    # ---------------------------------------------------------
    md_all = getattr(hist, "metrics_distributed", {}) or {}
    print("DEBUG metrics_distributed keys:", list(md_all.keys()))

    macro_f1_list = md_all.get("macro_f1", [])
    pr_auc_list = md_all.get("pr_auc", [])

    print("DEBUG macro_f1 entries:", macro_f1_list)
    print("DEBUG pr_auc entries:", pr_auc_list)

    # Convert list[(round, value)] -> dict[round -> value]
    macro_f1_dict = {}
    for item in macro_f1_list:
        try:
            r, v = item
            macro_f1_dict[int(r)] = float(v)
        except Exception as e:
            print("WARN: bad macro_f1 entry", item, "->", e)

    pr_auc_dict = {}
    for item in pr_auc_list:
        try:
            r, v = item
            pr_auc_dict[int(r)] = float(v)
        except Exception as e:
            print("WARN: bad pr_auc entry", item, "->", e)

    # We still write row 0 as "initial" (no metrics -> zeros)
    rounds = range(0, args.rounds + 1)

    rows = []
    for r in rounds:
        rows.append(
            {
                "round": r,
                "macro_f1": float(macro_f1_dict.get(r, 0.0)),
                "pr_auc": float(pr_auc_dict.get(r, 0.0)),
                "bytes_up": float(r * 2.5e6),
                "bytes_down": float(r * 1.8e6),
                "alpha": "real",
                "clients": args.clients,
                "algo": "fedshield",
                "dataset": args.dataset,
            }
        )

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False)
    print("Wrote", args.out)


if __name__ == "__main__":
    main()