import numpy as np
import pandas as pd
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # backend bez GUI – zapis do plików
import matplotlib.pyplot as plt

# --- KONFIG (taki sam jak w skrypcie budującym dataset) ---

DEDUP_TAIL = 1000

DATASET_CONFIG = {
    "BTCUSDT1m": {
        "data_dir": Path("data/proccessed/BTCUSDT1m"),
        "fit_results_dir": Path("data/proccessed/BTCUSDT1m/fit_results"),
        "fit_files": {
            "ADX": "ADX_pop320_iters3_modematch.json",
            "ChaikinOsc": "ChaikinOsc_pop128_iters3_modematch.json",
            "KeltnerChannel": "KeltnerChannel_pop192_iters3_modematch.json",
            "MACD": "MACD_pop288_iters3_modematch.json",
            "StochOsc": "StochOsc_pop256_iters3_modematch.json",
        },
        "output_parquet": "model_dataset_1m_all_indicators.parquet",
        "sample_head_csv": "model_dataset_1m_head_sample.csv",
        "sample_tail_csv": "model_dataset_1m_tail_sample.csv",
        "sample_n": 1000,
    },
}

def load_base_dataframe(cfg):
    csv_path = cfg["data_dir"] / "optimal_actions_cleaned.csv"
    df = pd.read_csv(csv_path)
    ohlcv_np = df.to_numpy()[:, 1:6].astype(np.float64)
    return df, ohlcv_np


# --- RYSOWANIE WYKRESÓW ---

def plot_feature_head_tail(dataset_key: str = "BTCUSDT1m", n: int | None = None) -> None:
    """
    Rysuje wykresy pierwszych n i ostatnich n wartości dla każdej cechy
    i zapisuje je do katalogu data/proccessed/<interval>/feature_plots
    (dla BTCUSDT1m: C:\\Cloud\\...\\data\\proccessed\\BTCUSDT1m\\feature_plots).

    Nazwy plików = nazwy feature'ów (z rozszerzeniem .png).
    """
    cfg = DATASET_CONFIG[dataset_key]
    data_dir = cfg["data_dir"]

    # surowe dane – tylko po to, żeby znać kolumny bazowe (OHLCV, Action, Weight, itp.)
    base_df, _ = load_base_dataframe(cfg)
    base_cols = set(base_df.columns)

    # wczytujemy małe sample, żeby nie ładować całego 17 GB datasetu
    head_path = data_dir / cfg["sample_head_csv"]
    tail_path = data_dir / cfg["sample_tail_csv"]

    head_df = pd.read_csv(head_path)
    tail_df = pd.read_csv(tail_path)

    # domyślne n: ile tylko mamy w sample'ach (ale to samo dla head i tail)
    if n is None:
        n = min(len(head_df), len(tail_df))
    else:
        n = min(n, len(head_df), len(tail_df))

    head_df = head_df.iloc[:n]
    tail_df = tail_df.iloc[-n:]

    # kolumny feature'ów = wszystkie kolumny datasetu poza bazowymi
    feature_cols = [c for c in head_df.columns if c not in base_cols]

    # katalog na wykresy
    plot_dir = data_dir / "feature_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    print(f"Tworzę wykresy dla {len(feature_cols)} feature'ów, n={n}...")
    for i, col in enumerate(feature_cols, start=1):
        head_vals = head_df[col].to_numpy(dtype=np.float32, copy=False)
        tail_vals = tail_df[col].to_numpy(dtype=np.float32, copy=False)

        fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=False)

        # pierwsze n wartości
        axes[0].plot(np.arange(len(head_vals)), head_vals)
        axes[0].set_title(f"{col} – first {len(head_vals)} rows")
        axes[0].grid(True, alpha=0.3)

        # ostatnie n wartości
        axes[1].plot(np.arange(len(tail_vals)), tail_vals)
        axes[1].set_title(f"{col} – last {len(tail_vals)} rows")
        axes[1].grid(True, alpha=0.3)

        fig.tight_layout()

        out_path = plot_dir / f"{col}.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)

        if i % 50 == 0 or i == len(feature_cols):
            print(f"[{i}/{len(feature_cols)}] zapisano: {out_path}")

    print(f"Gotowe. Pliki znajdziesz w: {plot_dir.resolve()}")


# Jeśli chcesz odpalić jako skrypt:
if __name__ == "__main__":
    plot_feature_head_tail("BTCUSDT1m", n=1000)
