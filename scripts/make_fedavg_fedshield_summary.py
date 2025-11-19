#!/usr/bin/env python3
import glob
import os
import pandas as pd

RUNS_DIR = "runs"

def summarize_csv(path):
    df = pd.read_csv(path)
    last = df.iloc[-1]

    # Skip obviously bad results (old bug outputs)
    if float(last.get("macro_f1", 0)) == 0.0 and "fedshield" in path.lower():
        return None
    if int(last.get("clients", -1)) <= 0:
        return None
    if int(last.get("round", -1)) <= 0:
        return None

    return {
        "csv": os.path.basename(path),
        "dataset": last.get("dataset", "unknown"),
        "algo": last.get("algo", "unknown"),
        "clients": int(last.get("clients", -1)),
        "rounds": int(last.get("round", -1)),
        "macro_f1": float(last.get("macro_f1", 0.0)),
        "pr_auc": float(last.get("pr_auc", 0.0)),
    }

def main():
    rows = []

    for file in sorted(glob.glob(os.path.join(RUNS_DIR, "*fedavg*.csv")) +
                       sorted(glob.glob(os.path.join(RUNS_DIR, "*fedshield*.csv")))):

        if "summary" in file:
            continue

        r = summarize_csv(file)
        if r:
            rows.append(r)

    df = pd.DataFrame(rows)
    df = df.sort_values(["dataset", "algo"]).reset_index(drop=True)

    out = os.path.join(RUNS_DIR, "fedavg_fedshield_summary_clean.csv")
    df.to_csv(out, index=False)
    print("Wrote:", out)
    print(df)

if __name__ == "__main__":
    main()
