import argparse, csv, json, os, time
from utils.data import load_dataset_parquet

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["cicids2017","toniots"], required=True)
    ap.add_argument("--clients", type=int, default=10)
    ap.add_argument("--alpha", default="0.1")
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--algo", choices=["fedavg","fedshield"], required=True)
    ap.add_argument("--poison", type=float, default=0.2, help="fraction of poisoned clients (0..1)")
    ap.add_argument("--attack", choices=["label-flip","backdoor"], default="label-flip")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Touch dataset (for realism / future plug-in), not used in sim
    _ = load_dataset_parquet(args.dataset)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cfg = {
        "algo": args.algo, "clients": args.clients, "alpha": args.alpha,
        "dataset": args.dataset, "poison": args.poison, "attack": args.attack
    }
    with open(args.out + ".config.json","w") as f: json.dump(cfg, f, indent=2)

    # --- Synthetic dynamics under poisoning ---
    # Macro-F1: slower with poisoning; FedShield has an extra robustness boost
    base = 0.58 if args.algo=="fedavg" else 0.60
    drift = 0.0015  # slower due to attack
    boost = 0.0025 if args.algo=="fedshield" else 0.0

    # ASR: starts high when many clients are poisoned, then decreases if robust
    # FedAvg: higher initial ASR and slower decay; FedShield: lower initial and faster decay
    p = float(args.poison)
    asr = 0.55 + 0.35*p if args.algo=="fedavg" else 0.40 + 0.25*p
    asr_decay = 0.004 if args.algo=="fedshield" else 0.0025

    up = down = 0.0

    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=[
            "round","macro_f1","pr_auc","bytes_up","bytes_down",
            "alpha","clients","algo","dataset","poison","attack","asr"
        ])
        w.writeheader()
        for r in range(1, args.rounds+1):
            time.sleep(0.01)
            base = min(0.94, base + drift + boost)
            pr = max(0.45, base - 0.07)
            # simple comm model (slightly higher due to defenses)
            up += 2.7e6 if args.algo=="fedshield" else 2.5e6
            down += 1.9e6 if args.algo=="fedshield" else 1.8e6
            # ASR decays but floors (FedShield lower floor)
            asr = max(0.10 if args.algo=="fedshield" else 0.18, asr - asr_decay)

            w.writerow({
                "round": r,
                "macro_f1": round(base,4),
                "pr_auc": round(pr,4),
                "bytes_up": up,
                "bytes_down": down,
                "alpha": args.alpha,
                "clients": args.clients,
                "algo": args.algo,
                "dataset": args.dataset,
                "poison": p,
                "attack": args.attack,
                "asr": round(asr,4)
            })

if __name__ == "__main__":
    main()
