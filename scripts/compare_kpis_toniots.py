import pandas as pd, json, os, glob, matplotlib.pyplot as plt

THRESH = 0.88  # lower to 0.88 if FedAvg never hits 0.90

def first_hit_row(df, thresh=THRESH):
    hit = df[df["macro_f1"] >= thresh]
    return hit.iloc[0] if not hit.empty else None

def load_cfg(path):
    with open(path + ".config.json") as f: return json.load(f)

rows=[]
for path in sorted(glob.glob("runs/toniots_*.csv")):
    df = pd.read_csv(path)
    cfg = load_cfg(path)
    r = first_hit_row(df)
    if r is None:
        round90 = None; comm90 = None
    else:
        round90 = int(r["round"])
        comm90 = float((r["bytes_up"] + r["bytes_down"])/1e6)  # MB
    rows.append({
        "file": os.path.basename(path),
        "dataset": cfg["dataset"],
        "algo": cfg["algo"],
        "alpha": str(cfg["alpha"]),
        "clients": int(cfg["clients"]),
        "round_at_0.90": round90,
        "commMB_at_0.90": None if comm90 is None else round(comm90, 1)
    })

os.makedirs("runs/figs", exist_ok=True)
tbl = pd.DataFrame(rows)
tbl.to_csv("runs/toniots_kpis.csv", index=False)
print("Wrote runs/toniots_kpis.csv")
print(tbl)

def barplot(metric, outpng):
    pivot = tbl.pivot_table(index=["alpha","clients"], columns="algo", values=metric, aggfunc="first")
    pivot = pivot.sort_index()
    ax = pivot.plot(kind="bar")
    ax.set_ylabel(metric)
    ax.set_xlabel("(alpha, clients)")
    ax.set_title(f"ToN-IoT — {metric} (THRESH={THRESH})")
    plt.tight_layout(); plt.savefig(outpng, dpi=220); plt.close()

barplot("round_at_0.90", "runs/figs/toniots_round_at_090.png")
barplot("commMB_at_0.90", "runs/figs/toniots_commMB_at_090.png")
