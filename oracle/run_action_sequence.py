import pandas as pd
from numpy import inf

from pathlib import Path
import sys

# dodaj root repo do sys.path, bo skrypt leży w podkatalogu "oracle"
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from envs.signal_exec import SignalExecuteSpotEnv


# --- [3] konfiguracja ---
CSV_PATH = r"C:\Cloud\filips19mail\github\oracle-ESN-LGBM-hyperliquid-trader\data\proccessed\BTCUSDT1d\optimal_actions_cleaned.csv"

ENV_KWARGS = {
    "max_steps": 0,
    "init_balance": 1_000.0,
    "no_action_finish": inf,
    "fee": 0.0006,
    "coin_step": 0.01,
    "verbose": True,
    "visualize": False,
    "render_range": 80,
    "report_to_file": False,
}

def main():
    # [4] czytelne wczytanie: parsujemy daty i NIE robimy podwójnego set_index
    df = pd.read_csv(CSV_PATH, parse_dates=["Opened"])
    print(df.describe())

    # sygnały do env
    action_seq = df["action"].astype(int).tolist()

    # OHLCV bez kolumny action
    ohlcv = df.drop(columns=["action"]).sort_values("Opened").reset_index(drop=True)

    # okno czasowe (tu całe, ale zostawiamy semantykę)
    start_time = ohlcv["Opened"].min()
    end_time   = ohlcv["Opened"].max()
    ohlcv_part = ohlcv[(ohlcv["Opened"] >= start_time) & (ohlcv["Opened"] <= end_time)].reset_index(drop=True)

    print(f"Dane OHLCV załadowane: {ohlcv_part.shape[0]} wierszy ({start_time} → {end_time})")

    env = SignalExecuteSpotEnv(df=ohlcv_part, **ENV_KWARGS)
    env.reset()
    env.signals = action_seq
    env()  # uruchomienie pętli/wykresu wg implementacji env

if __name__ == "__main__":
    main()
