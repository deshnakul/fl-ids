import pandas as pd, matplotlib.pyplot as plt, json, os, glob

def last_macro(path):
    df = pd.read_csv(path)
    return float(df["macro_f1"].iloc[-1])

def round_at(df, thresh=0.90):
    hit = df[df["macro_f1"] >= thresh]
    return int(hit.iloc[0]["round"]) if not hit.empty else None

def load_cfg(path):
    with open(path + ".config.json") as f: return json.load(f)

def collect(pattern, out_csv):
    rows=[]
    for p in sorted(glob.glob(pattern)):
        df = pd.read_csv(p)
        cfg = load_cfg(p)
        rows.append({
            "dataset": cfg["dataset"],
            "variant": cfg["variant"],
            "final_macro_f1": round(last_macro(p),4),
            "round_at_0.90": round_at(df, 0.85)
        })
    tbl = pd.DataFrame(rows)
    tbl.to_csv(out_csv, index=False)
    return tbl

def bar_plot(tbl, dataset, metric, outpng):
    sub = tbl[tbl["dataset"]==dataset].copy()
    order = ["fedavg","+prox","+prox+screen","fedshield"]
    sub["variant"] = pd.Categorical(sub["variant"], categories=order, ordered=True)
    sub = sub.sort_values("variant")
    sub[metric] = pd.to_numeric(sub[metric], errors="coerce")
    ax = sub.plot(kind="bar", x="variant", y=metric, legend=False, figsize=(6,3.2))
    ax.set_ylabel(metric); ax.set_xlabel("")
    ax.set_title(f"{dataset.upper()} — {metric}")
    plt.tight_layout(); plt.savefig(outpng, dpi=220); plt.close()

if __name__ == "__main__":
    os.makedirs("runs/figs", exist_ok=True)
    cic = collect("runs/cicids_abla_*.csv", "runs/cicids_ablation_kpis.csv")
    ton = collect("runs/toniots_abla_*.csv", "runs/toniots_ablation_kpis.csv")

    bar_plot(cic, "cicids2017", "final_macro_f1", "runs/figs/cicids_abla_finalF1.png")
    bar_plot(cic, "cicids2017", "round_at_0.90", "runs/figs/cicids_abla_round090.png")

    bar_plot(ton, "toniots", "final_macro_f1", "runs/figs/toniots_abla_finalF1.png")
    bar_plot(ton, "toniots", "round_at_0.90", "runs/figs/toniots_abla_round090.png")

    print("✅ Wrote ablation KPI CSVs and figures.")
