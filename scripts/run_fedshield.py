#!/usr/bin/env python3
import argparse
import subprocess
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"

def run_one(dataset, clients, rounds, mu, screen_tau, repeat, max_train_samples):
    out = RUNS / f"{dataset}_fedshield_real_c{clients}_r{repeat}_mu{mu}_tau{screen_tau}.csv"
    cmd = [
        "python",
        "scripts/real_fl_run_fedshield.py",
        "--dataset", dataset,
        "--clients", str(clients),
        "--rounds", str(rounds),
        "--mu", str(mu),
        "--screen_tau", str(screen_tau),
        "--batch_size", "512",
        "--local_epochs", "1",
        "--max_train_samples", str(max_train_samples),
        "--out", str(out),
    ]

    print("\n=== Running FedShield experiment ===")
    print(f" Dataset : {dataset}")
    print(f" Clients : {clients}")
    print(f" Rounds  : {rounds}")
    print(f" Repeat  : {repeat}")
    print(f" mu      : {mu}")
    print(f" tau     : {screen_tau}")
    print(f" max_ts  : {max_train_samples}")
    print(f" Output  : {out}")
    print(" Command :", " ".join(cmd))
    print("====================================\n")

    subprocess.run(cmd, check=True)
    print(f"Wrote {out}, done.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", required=True,
                    help="One or more dataset keys from configs/dataset_paths.json")
    ap.add_argument("--clients", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--mu", type=float, default=0.0005)
    ap.add_argument("--screen_tau", type=float, default=0.2)
    ap.add_argument("--max_train_samples", type=int, default=100000,
                    help="Max training samples per client (for big datasets like BoT-IoT)")
    args = ap.parse_args()

    os.makedirs(RUNS, exist_ok=True)

    for d in args.datasets:
        for r in range(1, args.repeats + 1):
            run_one(
                dataset=d,
                clients=args.clients,
                rounds=args.rounds,
                mu=args.mu,
                screen_tau=args.screen_tau,
                repeat=r,
                max_train_samples=args.max_train_samples,
            )


if __name__ == "__main__":
    main()
