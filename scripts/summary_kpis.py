import pandas as pd, matplotlib.pyplot as plt, os

cic = pd.read_csv("runs/cicids_kpis.csv")
ton = pd.read_csv("runs/toniots_kpis.csv")
cic["dataset"]="CICIDS2017"; ton["dataset"]="ToN-IoT"
df = pd.concat([cic,ton], ignore_index=True)

def plot_metric(metric, outpng):
    # keep only rows that have the metric
    sub = df[["dataset","algo","alpha","clients",metric]].copy()
    # build label like "CICIDS a0.1 K10"
    sub["label"] = sub.apply(lambda r: f'{r["dataset"]} a{r["alpha"]} K{int(r["clients"])}', axis=1)
    pivot = sub.pivot_table(index="label", columns="algo", values=metric, aggfunc="first")
    pivot = pivot.loc[sorted(pivot.index)]
    ax = pivot.plot(kind="bar", figsize=(9,4))
    ax.set_ylabel(metric)
    ax.set_xlabel("")
    ax.set_title(f"Summary — {metric}")
    plt.tight_layout(); plt.savefig(outpng, dpi=220); plt.close()

os.makedirs("runs/figs", exist_ok=True)
plot_metric("round_at_0.90", "runs/figs/summary_round_at_090.png")
plot_metric("commMB_at_0.90", "runs/figs/summary_commMB_at_090.png")
print("Wrote summary charts.")
