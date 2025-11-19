import pandas as pd, matplotlib.pyplot as plt, json, os

def load(path):
    df = pd.read_csv(path)
    with open(path + ".config.json") as f:
        cfg = json.load(f)
    label = f'{cfg["dataset"].upper()}-{cfg["algo"].capitalize()}'
    return df, label

def plot_metric(paths, metric, ylabel, out_png):
    plt.figure()
    for p in paths:
        df, label = load(p)
        plt.plot(df["round"], df[metric], label=label, linewidth=2)
    plt.xlabel("Federated Round")
    plt.ylabel(ylabel)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=220)
    plt.close()

if __name__ == "__main__":
    os.makedirs("runs/figs", exist_ok=True)

    # --- CICIDS2017 ---
    cicids = [
        "runs/cicids_fedavg_a01_c10.csv",
        "runs/cicids_fedshield_a01_c10.csv"
    ]
    plot_metric(cicids, "macro_f1", "Macro-F1 Score", "runs/figs/cicids_macroF1.png")
    plot_metric(cicids, "bytes_up", "Cumulative Upload Bytes", "runs/figs/cicids_upload.png")

    # --- ToN-IoT ---
    toniot = [
        "runs/toniots_fedavg_a01_c10.csv",
        "runs/toniots_fedshield_a01_c10.csv"
    ]
    plot_metric(toniot, "macro_f1", "Macro-F1 Score", "runs/figs/toniots_macroF1.png")
    plot_metric(toniot, "bytes_up", "Cumulative Upload Bytes", "runs/figs/toniots_upload.png")

    print("✅  Saved plots in runs/figs/")
