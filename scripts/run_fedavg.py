#!/usr/bin/env python3
"""
High-level experiment launcher for FedAvg.

This script:
  - Sweeps over datasets / client counts / repeats
  - Calls scripts/real_fl_run_fedavg.py for each config
  - Writes per-run CSVs into ./runs/

Usage example (from fl-ids project root):

  (tf-gpu) $ cd ~/research/fl-ids
  (tf-gpu) $ python scripts/run_fedavg.py \
      --datasets cicids2017 toniots \
      --clients 5 10 \
      --rounds 10 \
      --repeats 3 \
      --outdir runs

"""

import argparse
import os
import subprocess
from pathlib import Path
from typing import List


def run_one(
    dataset: str,
    clients: int,
    rounds: int,
    repeat: int,
    outdir: Path,
) -> None:
    """
    Run a single FedAvg simulation by delegating to real_fl_run_fedavg.py.
    """
    outdir.mkdir(parents=True, exist_ok=True)

    # Example filename: cicids2017_fedavg_real_c5_r1.csv
    out_csv = outdir / f"{dataset}_fedavg_real_c{clients}_r{repeat}.csv"

    cmd: List[str] = [
        "python",
        "scripts/real_fl_run_fedavg.py",
        "--dataset",
        dataset,
        "--clients",
        str(clients),
        "--rounds",
        str(rounds),
        "--out",
        str(out_csv),
    ]

    print("\n=== Running FedAvg experiment ===")
    print(" Dataset :", dataset)
    print(" Clients :", clients)
    print(" Rounds  :", rounds)
    print(" Repeat  :", repeat)
    print(" Output  :", out_csv)
    print(" Command :", " ".join(cmd))
    print("==================================\n")

    subprocess.run(cmd, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="FedAvg experiment launcher")
    ap.add_argument(
        "--datasets",
        nargs="+",
        default=["cicids2017"],
        help="Datasets to run (must match load_dataset_parquet names)",
    )
    ap.add_argument(
        "--clients",
        nargs="+",
        type=int,
        default=[5],
        help="List of client counts to sweep over, e.g. --clients 5 10",
    )
    ap.add_argument(
        "--rounds",
        type=int,
        default=10,
        help="Number of FL rounds per experiment",
    )
    ap.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="How many times to repeat each (dataset, clients) combo",
    )
    ap.add_argument(
        "--outdir",
        type=str,
        default="runs",
        help="Base output directory for CSV files (relative to project root)",
    )

    args = ap.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    os.chdir(project_root)  # ensure we run from fl-ids root
    outdir = project_root / args.outdir

    print(f"Project root: {project_root}")
    print(f"Output dir  : {outdir}")

    for dataset in args.datasets:
        for c in args.clients:
            for r in range(1, args.repeats + 1):
                run_one(
                    dataset=dataset,
                    clients=c,
                    rounds=args.rounds,
                    repeat=r,
                    outdir=outdir,
                )

    print("\nAll FedAvg experiments completed.")


if __name__ == "__main__":
    main()
