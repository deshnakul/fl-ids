import pandas as pd, matplotlib.pyplot as plt, json, os

def load(path):
    df = pd.read_csv(path)
    with open(path + ".config.json") as f: cfg = json.load(f)
    label = f'{cfg["dataset"].upper()}-{cfg["algo"].capitalize()}-p{cfg["poison"]}'
    return df, label, cfg

def asr_curve(paths, out_png):
    plt.figure()
    for p in paths:
        df,label,_ = load(p)
        plt.plot(df["round"], df["asr"], label=label, linewidth=2)
    plt.xlabel("Federated Round"); plt.ylabel("Attack Success Rate (ASR)")
    plt.ylim(0,1); plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(out_png, dpi=220); plt.close()

def asr_summary(paths, out_png):
    rows=[]
    for p in paths:
        df,label,cfg = load(p)
        asr40 = float(df.loc[df["round"]==40,"asr"].values[0])
        asr60 = float(df.loc[df["round"]==60,"asr"].values[0])
        rows.append({"dataset": cfg["dataset"], "algo": cfg["algo"], "poison": cfg["poison"],
                     "ASR@40": round(asr40,3), "ASR@60": round(asr60,3)})
    tbl = pd.DataFrame(rows)
    tbl.to_csv("runs/poison_asr_summary.csv", index=False)
    # bar @60 by dataset
    for ds in tbl["dataset"].unique():
        sub = tbl[tbl["dataset"]==ds].pivot(index="algo", columns="poison", values="ASR@60")
        ax = sub.plot(kind="bar", figsize=(5,3))
        ax.set_title(f"{ds.upper()} — ASR@60 (lower is better)")
        ax.set_ylabel("ASR@60"); ax.set_xlabel("")
        plt.tight_layout(); plt.savefig(f"runs/figs/{ds}_ASR60.png", dpi=220); plt.close()

if __name__ == "__main__":
    os.makedirs("runs/figs", exist_ok=True)
    # CICIDS
    cic = ["runs/cicids_poison_fedavg_p02.csv","runs/cicids_poison_fedshield_p02.csv"]
    asr_curve(cic, "runs/figs/cicids_ASR_curve.png")
    # ToN-IoT
    ton = ["runs/toniots_poison_fedavg_p02.csv","runs/toniots_poison_fedshield_p02.csv"]
    asr_curve(ton, "runs/figs/toniots_ASR_curve.png")
    # Summary tables + bars
    asr_summary(cic + ton, "runs/figs/ASR_summary.png")
    print("✅ Wrote runs/poison_asr_summary.csv and ASR figures.")
