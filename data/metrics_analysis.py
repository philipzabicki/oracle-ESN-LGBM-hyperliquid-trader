from pathlib import Path
import pandas as pd

# katalog z logami
LOG_DIR = Path(r"C:\Cloud\filips19mail\github\oracle-ESN-LGBM-hyperliquid-trader\data")      # <- zmień na swoją

# wszystkie pliki fitting_metrics_logXXXX.csv
files = sorted(LOG_DIR.glob("fitting_metrics_log*.csv"))

# wczytanie do jednego df
df = pd.concat(
    (
        pd.read_csv(
            f,
            header=None,
            names=["match_target", "match_nonzero", "rev_dist"],
            skip_blank_lines=True,
        )
        for f in files
    ),
    ignore_index=True,
)

print(df.shape)
print(df.head())
print(df.describe())          # zakresy, średnie, percentyle
print(df.corr())              # korelacje między wskaźnikami
df.to_csv('fitting_metrics_logs.csv', index=False)  # zapis do jednego pliku CSV