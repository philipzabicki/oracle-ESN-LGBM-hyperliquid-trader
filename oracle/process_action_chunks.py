#!/usr/bin/env python
# -*- coding: utf-8 -*-

from pathlib import Path
import re
import numpy as np
import pandas as pd

# ============== CONFIG – USTAW SWOJE ŚCIEŻKI ==============
CHUNKS_DIR   = Path(r"C:\Cloud\filips19mail\github\oracle-ESN-LGBM-hyperliquid-trader\data\proccessed\BTCUSDT30m\chunks")
CLEANED_DIR  = Path(r"C:\Cloud\filips19mail\github\oracle-ESN-LGBM-hyperliquid-trader\data\proccessed\BTCUSDT30m\cleaned_chunks")
OUT_MERGED   = Path(r"C:\Cloud\filips19mail\github\oracle-ESN-LGBM-hyperliquid-trader\data\proccessed\BTCUSDT30m\optimal_actions_cleaned.csv")

# Wymóg: każdy chunk ma mieć domknięte pozycje; brak przenoszenia stanu.
CARRY_STATE = False
# ==========================================================

def numeric_key(p: Path) -> int:
    m = re.search(r"chunk_(\d+)\.csv$", p.name, flags=re.IGNORECASE)
    return int(m.group(1)) if m else -1

def clean_actions_chunk(actions: pd.Series) -> tuple[np.ndarray, dict]:
    """
    Czyści sekwencję akcji do par 1 -> -1 w obrębie JEDNEGO chunku.
    Jeśli jest niezamknięta '1' na końcu, to WYMAZUJEMY WSZYSTKO od tej '1' do końca chunku (włącznie).
    Zwraca: cleaned(np.int8), stats(dict)
    """
    arr = pd.to_numeric(actions, errors="coerce").fillna(0).astype(np.int8).to_numpy()
    out = np.zeros_like(arr, dtype=np.int8)

    orig_buys  = int((arr == 1).sum())
    orig_sells = int((arr == -1).sum())
    clean_buys = clean_sells = 0

    in_pos = False
    last_open_idx = -1

    for i, v in enumerate(arr):
        if not in_pos:
            if v == 1:
                in_pos = True
                last_open_idx = i
                out[i] = 1
                clean_buys += 1
            # inne wartości -> 0
        else:
            if v == -1:
                out[i] = -1
                in_pos = False
                last_open_idx = -1
                clean_sells += 1
            # w pozycji i brak -1 -> 0

    # Jeśli chunk kończy się niezamkniętą '1' -> zerujemy WSZYSTKO od tej '1' do końca
    if in_pos and last_open_idx >= 0:
        out[last_open_idx:] = 0
        clean_buys -= 1  # cofamy policzone otwarcie

    # sanity: ostatnia akcja ≠ 0 nie może być 1
    nz = np.flatnonzero(out)
    if nz.size and out[nz[-1]] == 1:
        out[nz[-1]:] = 0
        clean_buys -= 1

    stats = dict(
        orig_buys=orig_buys,
        orig_sells=orig_sells,
        clean_buys=clean_buys,
        clean_sells=clean_sells,
    )
    return out, stats

def compute_trade_weights(close_s: pd.Series, actions: pd.Series) -> np.ndarray:
    """
    Dla wyczyszczonej sekwencji akcji (tylko pary 1 -> -1 w obrębie chunku)
    wylicza wektor Weight:
      - domyślnie 1.0 (brak transakcji),
      - dla odcinka [idx_buy .. idx_sell] wpisuje: Close_sell / Close_buy
    """
    prices = pd.to_numeric(close_s, errors="coerce").to_numpy(dtype=float)
    acts   = pd.to_numeric(actions, errors="coerce").fillna(0).astype(np.int8).to_numpy()

    n = len(acts)
    weights = np.ones(n, dtype=np.float32)  # neutralny zwrot poza trade'ami

    in_pos = False
    open_idx = None
    open_price = None

    for i, a in enumerate(acts):
        if not in_pos:
            if a == 1:
                in_pos = True
                open_idx = i
                open_price = prices[i]
        else:
            if a == -1:
                close_price = prices[i]
                if open_price is not None and open_price != 0 and not np.isnan(open_price) and not np.isnan(close_price):
                    w = float(close_price) / float(open_price)
                else:
                    # fallback: neutral, jeśli brakuje ceny
                    w = 1.0
                # wpisujemy ten sam Weight na cały trade
                weights[open_idx:i+1] = w
                in_pos = False
                open_idx = None
                open_price = None
            # a == 0 -> nadal trwająca pozycja w środku trade'u

    return weights

def main():
    if not CHUNKS_DIR.exists():
        raise FileNotFoundError(f"Brak katalogu z chunkami: {CHUNKS_DIR}")

    chunks = sorted(CHUNKS_DIR.glob("chunk_*.csv"), key=numeric_key)
    if not chunks:
        raise FileNotFoundError(f"Brak plików chunk_*.csv w {CHUNKS_DIR}")

    CLEANED_DIR.mkdir(parents=True, exist_ok=True)
    if OUT_MERGED.exists():
        OUT_MERGED.unlink()

    totals = dict(orig_buys=0, orig_sells=0, clean_buys=0, clean_sells=0)
    total_rows = 0

    # PASS 1: czyść i zapisuj cleaned_chunks
    for fp in chunks:
        df = pd.read_csv(fp, low_memory=False)
        
        if "action" in df.columns:
            df.rename(columns={"action": "Action"}, inplace=True)

        chunk_id = fp.stem  # np. "chunk_00017"

        cleaned, stats = clean_actions_chunk(df["Action"])
        for k in totals:
            totals[k] += stats[k]

        df["Action"] = cleaned.astype(np.int8)

        # NOWOŚĆ: liczymy Weight na podstawie wyczyszczonych akcji
        df["Weight"] = compute_trade_weights(df["Close"], df["Action"])

        out_chunk = CLEANED_DIR / f"{chunk_id}.csv"
        df.to_csv(out_chunk, index=False)
        total_rows += len(df)

    # PASS 2: merge cleaned_chunks -> OUT_MERGED
    cleaned_chunks = sorted(CLEANED_DIR.glob("chunk_*.csv"), key=numeric_key)
    first = True
    for fp in cleaned_chunks:
        df = pd.read_csv(fp, low_memory=False)
        df.to_csv(OUT_MERGED, mode="a", index=False, header=first)
        first = False

    # krótki log
    print("== SUMMARY ==")
    print(f"Rows total:            {total_rows:,}")
    print(f"Original  buys/sells:  {totals['orig_buys']:,} / {totals['orig_sells']:,}")
    print(f"Cleaned   buys/sells:  {totals['clean_buys']:,} / {totals['clean_sells']:,}")
    if totals['clean_buys'] != totals['clean_sells']:
        print("WARN: Po czyszczeniu liczba 1 != liczbie -1 (sprawdź dane).")
    print(f"Cleaned chunks dir:    {CLEANED_DIR}")
    print(f"Merged CSV:            {OUT_MERGED}")

if __name__ == "__main__":
    main()
