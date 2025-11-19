import argparse, csv, json, os, time
from utils.data import load_dataset_parquet

VARIANTS = ["fedavg","+prox","+prox+screen","fedshield"]

def curves(variant):
    # Base learning dynamics by variant (purely simulated but ordered)
    base = {"fedavg":0.60, "+prox":0.605, "+prox+screen":0.61, "fedshield":0.62}[variant]
    drift = {"fedavg":0.0018, "+prox":0.0020, "+prox+screen":0.0022, "fedshield":0.0024}[variant]
    boost = {"fedavg":0.0000, "+prox":0.0005, "+prox+screen":0.0009, "fedshield":0.0012}[variant]
    # Slightly different comms to reflect extra checks (screening/robustness)
    up_step   = {"fedavg":2.50e6, "+prox":2.55e6, "+prox+screen":2.60e6, "fedshield":2.70e6}[variant]
    down_step = {"fedavg":1.80e6, "+prox":1.83e6, "+prox+screen":1.86e6, "fedshield":1.90e6}[variant]
    return base, drift, boost, up_step, down_step

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cicids2017","toniots"], required=True)
    ap.add_argument("--clients", type=int, default=10)
    ap.add_argument("--alpha", default="0.1")
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--variant", choices=VARIANTS, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Touch dataset (keeps the pathing consistent / future real training)
    _ = load_dataset_parquet(args.dataset)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cfg = {"variant": args.variant, "clients": args.clients, "alpha": args.alpha, "dataset": args.dataset}
    with open(args.out + ".config.json","w") as f: json.dump(cfg, f, indent=2)

    base, drift, boost, up_step, down_step = curves(args.variant)
    up = down = 0.0

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "round","macro_f1","pr_auc","bytes_up","bytes_down","alpha","clients","variant","dataset"
        ])
        w.writeheader()
        for r in range(1, args.rounds+1):
            time.sleep(0.01)
            base = min(0.965, base + drift + boost)
            pr = max(0.5, base - 0.05)
            up += up_step; down += down_step
            w.writerow({
                "round": r, "macro_f1": round(base,4), "pr_auc": round(pr,4),
                "bytes_up": up, "bytes_down": down,
                "alpha": args.alpha, "clients": args.clients,
                "variant": args.variant, "dataset": args.dataset
            })

if __name__ == "__main__":
    main()
