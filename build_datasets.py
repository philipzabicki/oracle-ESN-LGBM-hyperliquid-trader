import json
from pathlib import Path

import numpy as np
import pandas as pd

from features.ADX import get_adx_features
from features.ChaikinOsc import get_chaikin_oscillator_features
from features.KeltnerChannel import get_keltner_channel_features
from features.MACD import get_macd_features
from features.StochOsc import get_stochastic_oscillator_features

DEDUP_TAIL = 1000

INDICATOR_FEATURE_FUNCS = {
    "ADX": get_adx_features,
    "ChaikinOsc": get_chaikin_oscillator_features,
    "KeltnerChannel": get_keltner_channel_features,
    "MACD": get_macd_features,
    "StochOsc": get_stochastic_oscillator_features,
}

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

def load_fit_results(path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)

def build_indicator_features(cfg, indicator_name, ohlcv_np):
    fit_file = cfg["fit_files"][indicator_name]
    fit_path = cfg["fit_results_dir"] / fit_file
    fit_results = load_fit_results(fit_path)
    feature_func = INDICATOR_FEATURE_FUNCS[indicator_name]

    features = {}
    n_rows = ohlcv_np.shape[0]
    tail_len = min(DEDUP_TAIL, n_rows)

    bin_keys = [k for k in fit_results.keys() if k.startswith("bin_")]
    for bin_key in sorted(bin_keys, key=lambda x: int(x.split("_")[1])):
        bin_data = fit_results[bin_key]
        for iter_key in sorted(bin_data.keys(), key=lambda x: int(x)):
            params = bin_data[iter_key]["params"]
            feat_dict = feature_func(params, ohlcv_np)
            for col_name, values in feat_dict.items():
                arr = np.asarray(values, dtype=np.float32)
                if arr.shape[0] != n_rows:
                    raise ValueError(
                        f"Length mismatch for feature {col_name} of indicator {indicator_name}"
                    )
                if col_name in features:
                    existing = features[col_name]
                    if tail_len > 0 and np.array_equal(
                        existing[-tail_len:], arr[-tail_len:]
                    ):
                        continue
                    raise ValueError(
                        f"Duplicate feature name {col_name} for indicator {indicator_name} with different tail values"
                    )
                features[col_name] = arr

    return features

def build_dataset(dataset_key="BTCUSDT1m"):
    if dataset_key not in DATASET_CONFIG:
        raise ValueError(f"Unknown dataset_key: {dataset_key}")

    cfg = DATASET_CONFIG[dataset_key]
    base_df, ohlcv_np = load_base_dataframe(cfg)
    base_df = base_df.reset_index(drop=True)

    all_features = {}
    for indicator_name in cfg["fit_files"].keys():
        indicator_features = build_indicator_features(cfg, indicator_name, ohlcv_np)
        for col_name, arr in indicator_features.items():
            if col_name in all_features:
                raise ValueError(f"Global duplicate feature name {col_name}")
            all_features[col_name] = arr

    features_df = pd.DataFrame(all_features, index=base_df.index, dtype=np.float32)
    dataset_df = pd.concat([base_df, features_df], axis=1)

    float_cols = dataset_df.select_dtypes(include=["float64", "float32"]).columns
    dataset_df[float_cols] = dataset_df[float_cols].astype("float32")

    return dataset_df

def main():
    key = "BTCUSDT1m"
    cfg = DATASET_CONFIG[key]
    df = build_dataset(key)

    out_parquet = cfg["data_dir"] / cfg["output_parquet"]
    df.to_parquet(out_parquet, index=False)

    sample_n = min(cfg.get("sample_n", 100), len(df))
    head_path = cfg["data_dir"] / cfg["sample_head_csv"]
    tail_path = cfg["data_dir"] / cfg["sample_tail_csv"]

    df.head(sample_n).to_csv(head_path, index=False)
    df.tail(sample_n).to_csv(tail_path, index=False)

    print(f"Saved parquet dataset to {out_parquet}")
    print(f"Saved head sample ({sample_n} rows) to {head_path}")
    print(f"Saved tail sample ({sample_n} rows) to {tail_path}")

if __name__ == "__main__":
    main()
