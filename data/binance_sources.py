# src/oracle_esn_lgbm_trader/data/binance_sources.py
from datetime import date
from io import BytesIO
from os import path, listdir, makedirs
from time import time
from zipfile import ZipFile, BadZipFile
import tempfile

import pandas as pd
import requests
from binance_data import DataClient
from dateutil.relativedelta import relativedelta

from pathlib import Path
from os import path

# binance_sources.py → .../src/oracle_esn_lgbm_trader/data/binance_sources.py
# repo root to 3 katalogi wyżej od 'data' (data → package → src → ROOT)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
# DATA_DIR jako string z końcowym separatorem, żeby działały Twoje konkatenacje "DATA_DIR + '...'"
DATA_DIR = str(PROJECT_ROOT / "data") + path.sep

print(f"[paths] PROJECT_ROOT={PROJECT_ROOT}")
print(f"[paths] DATA_DIR={DATA_DIR}")

LAST_DATA_POINT_DELAY = 86_400  # 1 day in seconds
ITV_ALIASES = {"1m": "1T", "3m": "3T", "5m": "5T", "15m": "15T", "30m": "30T"}


def _fix_and_fill_df(df, itv):
    df.drop_duplicates(inplace=True)
    drop_values = ["Opened", "Open", "High", "Low", "Close", "Volume"]
    df = df[~df.isin(drop_values).any(axis=1)]
    freq = itv if "m" not in itv else ITV_ALIASES[itv]
    fixed_dates_df = pd.DataFrame(
        pd.date_range(start=df.iloc[0, 0], end=df.iloc[-1, 0], freq=freq),
        columns=["Opened"],
    )
    df["Opened"] = pd.to_datetime(df["Opened"], format="%Y-%m-%d %H:%M:%S")
    if len(fixed_dates_df) > len(df):
        df = fixed_dates_df.merge(df, on="Opened", how="left")
        df.ffill(inplace=True)
    df.iloc[:, -1] = df.iloc[:, -1].replace(0.0, 0.00000001)
    return df


def _tmp_subdir(base_name: str) -> str:
    """
    Wydzielony katalog tymczasowy na rozpakowane ZIPy:
      %TEMP%/binance_vision_tmp/<base_name>/
    """
    root = path.join(tempfile.gettempdir(), "binance_vision_tmp", base_name)
    makedirs(root, exist_ok=True)
    return root


def _download_and_unzip(url, output_path):
    # rozpakowujemy do wskazanego katalogu (tu: TMP)
    try:
        response = requests.get(url)
        makedirs(output_path, exist_ok=True)
        with ZipFile(BytesIO(response.content)) as zip_file:
            zip_file.extractall(output_path)
        return True
    except BadZipFile:
        return False


def _read_partial_df(_path):
    file_path = path.join(_path, listdir(_path)[0])
    df_temp = pd.read_csv(file_path, sep=",", usecols=[0, 1, 2, 3, 4, 5])
    df_temp.columns = ["Opened", "Open", "High", "Low", "Close", "Volume"]
    try:
        df_temp["Opened"] = pd.to_datetime(df_temp["Opened"], unit="ms")
    except pd.errors.OutOfBoundsDatetime:
        print("Error: Timestamp conversion resulted in out-of-bounds datetime.")
        df_temp["Opened"] = pd.to_datetime(df_temp["Opened"], unit="us", errors="coerce")
        if df_temp["Opened"].isna().any():
            raise ValueError("Some timestamps could not be converted and are set to NaT.")
    return df_temp


def _collect_to_date(
    url, output_folder, start_date=date(year=2017, month=1, day=1), delta_itv="months"
):
    """
    UWAGA: nie używa już output_folder na dysku projektu do rozpakowań.
    Bazuje na TMP: %TEMP%/binance_vision_tmp/<basename(output_folder)>/...
    """
    # katalog tymczasowy, unikalny dla danego 'output_folder'
    tmp_root = _tmp_subdir(path.basename(output_folder))

    if delta_itv == "months":
        delta = relativedelta(months=1)
        end_date = date.today() - delta
        print(f"Collecting monthly from {start_date} to {end_date}")
    elif delta_itv == "days":
        delta = relativedelta(days=1)
        end_date = date.today() - delta
        print(f"Collecting daily from {start_date} to {end_date}")
    else:
        raise ValueError("arg delta_itv should be one of 'months' or 'days'")

    data_frames = []
    while start_date <= end_date:
        if delta_itv == "months":
            _url = url + f"{str(end_date)[:-3]}.zip"
            output_path = path.join(tmp_root, "monthly", f"{str(end_date)[:-3]}")
        elif delta_itv == "days":
            _url = url + f"{end_date}.zip"
            output_path = path.join(tmp_root, "daily", f"{end_date}")

        if path.exists(output_path) and listdir(output_path) and listdir(output_path)[0].endswith(".csv"):
            data_frames.append(_read_partial_df(output_path))
        else:
            print(f"downloading... {_url}")
            if _download_and_unzip(_url, output_path):
                data_frames.append(_read_partial_df(output_path))
            else:
                print(f'"File is not a zip file" - {end_date} datapoint does not exist at BinanceVision')
        end_date -= delta

    data_frames.reverse()
    return data_frames


def by_BinanceVision(
    ticker="BTCBUSD",
    interval="1m",
    market_type="um",
    data_type="klines",
    start_date="",
    end_date="2030-01-01 00:00:00",
    split=False,
    delay=LAST_DATA_POINT_DELAY,
):
    if end_date == "":
        end_date = date.today()

    # Budujemy finalny katalog na CSV w PROJEKCIE (nie na rozpakowania!)
    base_dir = str(DATA_DIR)  # DATA_DIR może być Path — rzutujemy
    if market_type == "um" or market_type == "cm":
        url = f"https://data.binance.vision/data/futures/{market_type}/monthly/{data_type}/{ticker}/{interval}/{ticker}-{interval}-"
        output_folder = path.join(base_dir, "binance_vision", f"futures_{market_type}", data_type, f"{ticker}{interval}")
    elif market_type == "spot":
        url = f"https://data.binance.vision/data/{market_type}/monthly/{data_type}/{ticker}/{interval}/{ticker}-{interval}-"
        output_folder = path.join(base_dir, "binance_vision", market_type, data_type, f"{ticker}{interval}")
    else:
        raise ValueError("type argument must be one of { um, cm, spot }")

    print(f"Base url: {url}")
    print(f"Output folder (final CSV): {output_folder}.csv")

    # FINALNY PLIK CSV (w projekcie)
    final_csv = output_folder + ".csv"
    makedirs(path.dirname(final_csv), exist_ok=True)

    # Inkrementalna aktualizacja na podstawie finalnego CSV
    if path.isfile(final_csv):
        df = pd.read_csv(final_csv)
        df["Opened"] = pd.to_datetime(df["Opened"])
        last_timestamp = (df.iloc[-1]["Opened"]).value // 10**9
        print(f"time() - last_timestamp {time() - last_timestamp}")
        if (time() - last_timestamp) <= delay:
            # świeże — filtr zakresu i zwróć
            if start_date != "":
                df = df.loc[(df["Opened"] >= start_date) & (df["Opened"] <= end_date)]
            return (df.iloc[:, 0], df.iloc[:, 1:]) if split else df
        else:
            # dociągniemy resztę i potem nadpiszemy final_csv
            _start_date = pd.to_datetime(last_timestamp, unit="s").date()
            _end_date = date.today()
            data_frames = [df]
    else:
        # Pierwsze pobranie: miesięczne + dzienne (rozpakowania tylko do TMP)
        data_frames = _collect_to_date(url, output_folder, delta_itv="months")
        _end_date = date.today()
        _start_date = date(_end_date.year, _end_date.month, 1)

    # dzienne na końcówkę
    url_daily = url.replace("monthly", "daily")
    data_frames += _collect_to_date(url_daily, output_folder, start_date=_start_date, delta_itv="days")

    # scalanie + naprawa i zapis TYLKO finalnego CSV do projektu
    df = pd.concat(data_frames, ignore_index=True)
    fixed_df = _fix_and_fill_df(df, interval)
    fixed_df.to_csv(final_csv, index=False)

    if start_date != "":
        fixed_df = fixed_df.loc[(fixed_df["Opened"] >= start_date) & (fixed_df["Opened"] <= end_date)]

    return (fixed_df.iloc[:, 0], fixed_df.iloc[:, 1:]) if split else fixed_df


def by_DataClient(
    ticker="BTCUSDT",
    interval="1m",
    futures=True,
    statements=True,
    split=False,
    delay=LAST_DATA_POINT_DELAY,
):
    """
    DataClient zapisuje CSV do TMP, a my po wczytaniu tworzymy finalny CSV w katalogu projektu.
    """
    # finalny plik CSV w repo (zachowuję Twoją konwencję ścieżek)
    base_dir = str(DATA_DIR)
    directory = "binance_data_futures" if futures else "binance_data_spot"
    final_dir = path.join(base_dir, directory, f"{interval}_data", ticker)
    final_csv = path.join(final_dir, f"{ticker}.csv")
    makedirs(final_dir, exist_ok=True)

    # Jeśli finalny CSV jest świeży → zwróć
    if path.isfile(final_csv):
        df = pd.read_csv(final_csv, header=0)
        df["Opened"] = pd.to_datetime(df["Opened"])
        last_timestamp = (df.iloc[-1]["Opened"]).value // 10**9
        if time() - last_timestamp <= delay:
            return (df.iloc[:, 1], df.iloc[:, 1:]) if split else df

    # TMP storage dla DataClient
    tmp_root = path.join(tempfile.gettempdir(), "binance_dataclient_tmp")
    storage_root = path.join(tmp_root, directory)
    makedirs(storage_root, exist_ok=True)
    print(f"\n downloading/updating via DataClient... (futures={futures} {ticker} {interval})")
    DataClient(futures=futures).kline_data(
        [ticker.upper()],
        interval,
        storage=["csv", storage_root],  # <— zapis TYLKO do TMP
        progress_statements=statements,
    )

    # CSV wygenerowany przez DataClient w TMP
    tmp_csv = path.join(storage_root, f"{interval}_data", ticker, f"{ticker}.csv")
    if not path.isfile(tmp_csv):
        raise FileNotFoundError(f"DataClient CSV not found in TMP: {tmp_csv}")

    df = pd.read_csv(tmp_csv, header=0)
    df["Opened"] = pd.to_datetime(df["Opened"])
    fixed_df = _fix_and_fill_df(df, interval)

    # Zapis finalnego CSV do naszego katalogu projektu
    fixed_df.to_csv(final_csv, index=False)

    return (fixed_df.iloc[:, 1], fixed_df.iloc[:, 1:]) if split else fixed_df
