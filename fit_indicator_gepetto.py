"""
Unified GA Feature‑Fit runner (no argparse, IDE‑friendly)
=========================================================
Eliminates redundancję między ADX / Chaikin / Keltner / MACD / Stoch
korzystając z rejestru speców.

Jak używać w IDE:
1) Ustaw CONFIG poniżej (SPEC, POP_SIZE, itp.) lub wywołaj `run_spec(...)` z
   własnymi parametrami z konsoli interaktywnej.
2) Uruchom moduł/plik – brak argparse, żadnych flag CLI.

Wymagane moduły wskaźników (Twoja nowa struktura plików):
  ADX.py              -> ADXFitting, adx_initializer, custom_ADX
  ChaikinOsc.py       -> ChaikinOscillatorFitting, adl_initializer, custom_ChaikinOscillator_cached
  KeltnerChannel.py   -> KeltnerChannelFitting, keltner_channel_initializer, custom_keltner_channel_signal_cached
  MACD.py             -> MACDFitting, ohlcv_initializer, custom_MACD_cached
  StochOsc.py         -> StochasticOscillatorFitting, ohlcv_initializer, custom_StochasticOscillator_cached
oraz wspólne: ta_tools.extract_segments_indices + funkcje sygnałowe MACD/Stoch/ADX

Zakładam nadal common.{save_checkpoint, load_checkpoint, build_bin_df, _equal_freq_assignments}
+ definitions.REPORT_DIR + kolumny w CSV: [Open,High,Low,Close,Volume,(opcjonalnie VWAP), Action, Weight].
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, Any, Tuple, Optional
from multiprocessing import Pool

import numpy as np
import pandas as pd

from pymoo.core.mixed import (
    MixedVariableGA,
    MixedVariableMating,
    MixedVariableSampling,
    MixedVariableDuplicateElimination,
)
from pymoo.core.problem import StarmapParallelization
from pymoo.core.variable import Real, Integer
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PolynomialMutation as PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.optimize import minimize
from pymoo.termination.default import DefaultMultiObjectiveTermination

# === projektowe ===
from common import save_checkpoint, load_checkpoint, build_bin_df, _equal_freq_assignments
from definitions import REPORT_DIR
from ta_tools import (
    extract_segments_indices,
    # ADX
    ADX_trend_signal,
    ADX_DIs_cross_above_threshold,
    ADX_DIs_approaching_cross_above_threshold,
    # MACD
    MACD_lines_cross_with_zero,
    MACD_lines_cross,
    MACD_lines_approaching_cross_with_zero,
    MACD_lines_approaching_cross,
    MACD_signal_line_zero_cross,
    MACD_line_zero_cross,
    MACD_histogram_reversal,
    # STOCH
    k_int_cross,
    k_ext_cross,
    d_int_cross,
    d_ext_cross,
    k_cross_int_os_ext_ob,
    k_cross_ext_os_int_ob,
    d_cross_int_os_ext_ob,
    d_cross_ext_os_int_ob,
    kd_cross,
    kd_cross_inside,
    kd_cross_outside,
)

# === Twoje nowe moduły wskaźników ===
from ADX import ADXFitting, adx_initializer, custom_ADX
from ChaikinOsc import (
    ChaikinOscillatorFitting,
    adl_initializer,
    custom_ChaikinOscillator_cached,
)
from KeltnerChannel import (
    KeltnerChannelFitting,
    keltner_channel_initializer,
    custom_keltner_channel_signal_cached,
)
from MACD import (
    MACDFitting,
    ohlcv_initializer as macd_ohlcv_initializer,
    custom_MACD_cached,
)
from StochOsc import (
    StochasticOscillatorFitting,
    ohlcv_initializer as stoch_ohlcv_initializer,
    custom_StochasticOscillator_cached,
)


# ===================== Spec i GA setup =====================
@dataclass
class StrategySpec:
    name: str
    problem_cls: Any
    actions_file_default: str
    arrays_builder: Callable[[pd.DataFrame], Dict[str, np.ndarray]]
    pool_initializer: Callable[..., None]
    pool_init_args: Callable[[Dict[str, np.ndarray]], Tuple]
    signals_builder: Callable[[Dict[str, Any], Dict[str, np.ndarray]], np.ndarray]
    result_prefix: Optional[str] = None


TERMINATION = DefaultMultiObjectiveTermination(
    xtol=0.00005,
    ftol=0.00001,
    period=7,
    n_max_gen=100,
    n_max_evals=1_000_000,
)

MATING = MixedVariableMating(
    mutation={
        Real: PM(eta=7),
        Integer: PM(eta=7, vtype=float, repair=RoundingRepair()),
    },
    crossover={
        Real: SBX(eta=3),
        Integer: SBX(eta=3, vtype=float, repair=RoundingRepair()),
    },
    eliminate_duplicates=MixedVariableDuplicateElimination(),
)

ALGORITHM_CLS = MixedVariableGA
SEARCH_MODE = "mix"


# ===================== Builders per‑indicator =====================
# Uwaga: używamy kolumn po nazwach, nie po pozycjach.

def _adx_arrays(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    ohlcv = df[["Open", "High", "Low", "Close", "Volume"]].to_numpy().astype(float)
    return {"ohlcv": ohlcv}


def _adx_pool_args(arr: Dict[str, np.ndarray]) -> Tuple:
    return (arr["ohlcv"],)


def _adx_signals(p: Dict[str, Any], arr: Dict[str, np.ndarray]) -> np.ndarray:
    adx, plus_DI, minus_DI = custom_ADX(
        arr["ohlcv"],
        atr_period=p["atr_period"],
        posDM_period=p["posDM_period"],
        negDM_period=p["negDM_period"],
        adx_period=p["adx_period"],
        ma_type_atr=p["ma_type_atr"],
        ma_type_posDM=p["ma_type_posDM"],
        ma_type_negDM=p["ma_type_negDM"],
        ma_type_adx=p["ma_type_adx"],
    )
    mapping = {
        "ADX_trend_signal": ADX_trend_signal,
        "ADX_DIs_cross_above_threshold": ADX_DIs_cross_above_threshold,
        "ADX_DIs_approaching_cross_above_threshold": ADX_DIs_approaching_cross_above_threshold,
    }
    sigs = mapping[p["signal_type"]](adx, plus_DI, minus_DI, p["adx_threshold"])
    return np.asarray(sigs, dtype=np.int8)


ADX_SPEC = StrategySpec(
    name="adx",
    problem_cls=ADXFitting,
    actions_file_default="final_combined_actions.csv",
    arrays_builder=_adx_arrays,
    pool_initializer=adx_initializer,
    pool_init_args=_adx_pool_args,
    signals_builder=_adx_signals,
    result_prefix="adx",
)


def _chaikin_arrays(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    ohlcv = df[["Open", "High", "Low", "Close", "Volume"]].to_numpy().astype(float)
    return {"ohlcv": ohlcv}


def _chaikin_pool_args(arr: Dict[str, np.ndarray]) -> Tuple:
    return (arr["ohlcv"],)


def _chaikin_signals(p: Dict[str, Any], arr: Dict[str, np.ndarray]) -> np.ndarray:
    ch = custom_ChaikinOscillator_cached(
        fast_ma_type=p["fast_ma_type"],
        fast_period=p["fast_period"],
        slow_ma_type=p["slow_ma_type"],
        slow_period=p["slow_period"],
    )
    # sygnał jest czysto deterministyczny funkcją adl‑MA; funkcja helpera zwraca już −1/0/1
    from ta_tools import ChaikinOscillator_signal  # lokalny import by uniknąć cykli
    sigs = ChaikinOscillator_signal(ch)
    return np.asarray(sigs, dtype=np.int8)


CHAIKIN_SPEC = StrategySpec(
    name="chaikin",
    problem_cls=ChaikinOscillatorFitting,
    actions_file_default="final_combined_actions.csv",
    arrays_builder=_chaikin_arrays,
    pool_initializer=adl_initializer,
    pool_init_args=_chaikin_pool_args,
    signals_builder=_chaikin_signals,
    result_prefix="chaikin_osc",
)


def _keltner_arrays(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    # wymagany VWAP w CSV
    ohlcvvwap = df[["Open", "High", "Low", "Close", "Volume", "VWAP"]].to_numpy().astype(float)
    return {"ohlcvvwap": ohlcvvwap}


def _keltner_pool_args(arr: Dict[str, np.ndarray]) -> Tuple:
    return (arr["ohlcvvwap"],)


def _keltner_signals(p: Dict[str, Any], arr: Dict[str, np.ndarray]) -> np.ndarray:
    raw = custom_keltner_channel_signal_cached(
        ohlcv=arr["ohlcvvwap"],
        ma_type=p["ma_type"],
        ma_period=p["ma_period"],
        atr_ma_type=p["atr_ma_type"],
        atr_period=p["atr_period"],
        atr_multi=p["atr_multi"],
        source=p["source"],
    )
    sigs = np.where(raw >= 1, 1, np.where(raw <= -1, -1, 0)).astype(np.int8)
    return sigs


KELTNER_SPEC = StrategySpec(
    name="keltner",
    problem_cls=KeltnerChannelFitting,
    actions_file_default="final_combined_actions_vwap.csv",
    arrays_builder=_keltner_arrays,
    pool_initializer=keltner_channel_initializer,
    pool_init_args=_keltner_pool_args,
    signals_builder=_keltner_signals,
    result_prefix="keltner_channel",
)


def _macd_arrays(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    ohlcvvwap = df[["Open", "High", "Low", "Close", "Volume", "VWAP"]].to_numpy().astype(float)
    return {"ohlcvvwap": ohlcvvwap}


def _macd_pool_args(arr: Dict[str, np.ndarray]) -> Tuple:
    return (arr["ohlcvvwap"],)


def _macd_signals(p: Dict[str, Any], arr: Dict[str, np.ndarray]) -> np.ndarray:
    macd, macd_sig = custom_MACDFast_cached()
    # fallback gdy ktoś odpali bez wcześniejszego zainicjalizowania – inicjalizujemy i liczymy
    if macd is None:
        macd_ohlcv_initializer(arr["ohlcvvwap"])  # zasil cache OHLCV_BYTES
        macd, macd_sig = custom_MACD_cached(
            fast_source=p["fast_source"],
            slow_source=p["slow_source"],
            fast_ma_type=p["fast_ma_type"],
            fast_period=p["fast_period"],
            slow_ma_type=p["slow_ma_type"],
            slow_period=p["slow_period"],
            signal_ma_type=p["signal_ma_type"],
            signal_period=p["signal_period"],
        )
    mapping = {
        "lines_cross_with_zero": MACD_lines_cross_with_zero,
        "lines_cross": MACD_lines_cross,
        "lines_approaching_cross_with_zero": MACD_lines_approaching_cross_with_zero,
        "lines_approaching_cross": MACD_lines_approaching_cross,
        "signal_line_zero_cross": MACD_signal_line_zero_cross,
        "MACD_line_zero_cross": MACD_line_zero_cross,
        "histogram_reversal": MACD_histogram_reversal,
    }
    sigs = mapping[p["signal_type"]](macd, macd_sig)
    return np.asarray(sigs, dtype=np.int8)


# Prosty cache na wypadek wielokrotnych wywołań w tej samej iteracji (opcjonalne)
_macd_last: Dict[str, np.ndarray] = {"macd": None, "sig": None}

def custom_MACDFast_cached():
    return _macd_last.get("macd"), _macd_last.get("sig")


def _macd_store(macd: np.ndarray, sig: np.ndarray):
    _macd_last["macd"], _macd_last["sig"] = macd, sig


def _macd_signals_with_store(p: Dict[str, Any], arr: Dict[str, np.ndarray]) -> np.ndarray:
    macd, macd_sig = custom_MACD_cached(
        fast_source=p["fast_source"],
        slow_source=p["slow_source"],
        fast_ma_type=p["fast_ma_type"],
        fast_period=p["fast_period"],
        slow_ma_type=p["slow_ma_type"],
        slow_period=p["slow_period"],
        signal_ma_type=p["signal_ma_type"],
        signal_period=p["signal_period"],
    )
    _macd_store(macd, macd_sig)
    mapping = {
        "lines_cross_with_zero": MACD_lines_cross_with_zero,
        "lines_cross": MACD_lines_cross,
        "lines_approaching_cross_with_zero": MACD_lines_approaching_cross_with_zero,
        "lines_approaching_cross": MACD_lines_approaching_cross,
        "signal_line_zero_cross": MACD_signal_line_zero_cross,
        "MACD_line_zero_cross": MACD_line_zero_cross,
        "histogram_reversal": MACD_histogram_reversal,
    }
    sigs = mapping[p["signal_type"]](macd, macd_sig)
    return np.asarray(sigs, dtype=np.int8)


MACD_SPEC = StrategySpec(
    name="macd",
    problem_cls=MACDFitting,
    actions_file_default="final_combined_actions_vwap.csv",
    arrays_builder=_macd_arrays,
    pool_initializer=macd_ohlcv_initializer,
    pool_init_args=_macd_pool_args,
    signals_builder=_macd_signals_with_store,
    result_prefix="macd",
)


def _stoch_arrays(df: pd.DataFrame) -> Dict[str, np.ndarray]:
    ohlcv = df[["Open", "High", "Low", "Close", "Volume"]].to_numpy().astype(float)
    return {"ohlcv": ohlcv}


def _stoch_pool_args(arr: Dict[str, np.ndarray]) -> Tuple:
    return (arr["ohlcv"],)


def _stoch_signals(p: Dict[str, Any], arr: Dict[str, np.ndarray]) -> np.ndarray:
    slowK, slowD = custom_StochasticOscillator_cached(
        fastK_period=p["fastK_period"],
        slowK_period=p["slowK_period"],
        slowD_period=p["slowD_period"],
        slowK_ma_type=p["slowK_ma_type"],
        slowD_ma_type=p["slowD_ma_type"],
    )
    mapping = {
        "k_int_cross": k_int_cross,
        "k_ext_cross": k_ext_cross,
        "d_int_cross": d_int_cross,
        "d_ext_cross": d_ext_cross,
        "k_cross_int_os_ext_ob": k_cross_int_os_ext_ob,
        "k_cross_ext_os_int_ob": k_cross_ext_os_int_ob,
        "d_cross_int_os_ext_ob": d_cross_int_os_ext_ob,
        "d_cross_ext_os_int_ob": d_cross_ext_os_int_ob,
        "kd_cross": kd_cross,
        "kd_cross_inside": kd_cross_inside,
        "kd_cross_outside": kd_cross_outside,
    }
    sigs = mapping[p["signal_type"]](
        k_line=slowK,
        d_line=slowD,
        oversold_threshold=p["oversold_threshold"],
        overbought_threshold=p["overbought_threshold"],
    )
    return np.asarray(sigs, dtype=np.int8)


STOCH_SPEC = StrategySpec(
    name="stoch",
    problem_cls=StochasticOscillatorFitting,
    actions_file_default="final_combined_actions.csv",
    arrays_builder=_stoch_arrays,
    pool_initializer=stoch_ohlcv_initializer,
    pool_init_args=_stoch_pool_args,
    signals_builder=_stoch_signals,
    result_prefix="stoch_osc",
)


STRATEGIES: Dict[str, StrategySpec] = {s.name: s for s in (ADX_SPEC, CHAIKIN_SPEC, KELTNER_SPEC, MACD_SPEC, STOCH_SPEC)}


# ===================== Silnik =====================

def run_part(
    spec: StrategySpec,
    df_bin: pd.DataFrame,
    arrays: Dict[str, np.ndarray],
    half_idx: int,
    cpus: int,
    pop_size: int,
    max_iterations: int,
    results_dir: str,
    search_mode: str = SEARCH_MODE,
    extend_budget_on_miss: bool = True,
) -> None:
    os.makedirs(results_dir, exist_ok=True)

    ckpt_file = os.path.join(
        results_dir,
        f"{spec.result_prefix or spec.name}_checkpoint_pop{pop_size}_iters{max_iterations}_{search_mode}_h{half_idx}.pkl",
    )
    out_file = os.path.join(
        results_dir,
        f"{spec.result_prefix or spec.name}_pop{pop_size}_iters{max_iterations}_mode{search_mode}_h{half_idx}.csv",
    )

    checkpoint = load_checkpoint(ckpt_file)
    if checkpoint:
        iteration = checkpoint["iteration"]
        unmatched_segments = checkpoint["unmatched_segments"]
        all_results = checkpoint["all_results"]
        print(f"[h{half_idx}] resume iter={iteration} segments_left={len(unmatched_segments)}")
    else:
        iteration = 0
        unmatched_segments = extract_segments_indices(df_bin["Action"].values)
        all_results = []
        print(f"[h{half_idx}] start segments={len(unmatched_segments)}")

    if unmatched_segments.shape[0] == 0:
        print(f"[h{half_idx}] no actionable segments – skip")
        return

    with Pool(cpus, initializer=spec.pool_initializer, initargs=spec.pool_init_args(arrays)) as pool:
        runner = StarmapParallelization(pool.starmap)

        while unmatched_segments.shape[0]:
            print(f"[h{half_idx}] iter {iteration} | segments left: {len(unmatched_segments)}")

            problem = spec.problem_cls(
                df=df_bin,
                target_segments=unmatched_segments,
                mode=search_mode,
                elementwise_runner=runner,
            )

            algorithm = MixedVariableGA(
                pop_size=pop_size,
                sampling=MixedVariableSampling(),
                mating=MATING,
                eliminate_duplicates=MixedVariableDuplicateElimination(),
            )

            res = minimize(
                problem,
                algorithm,
                save_history=False,
                termination=TERMINATION,
                verbose=True,
            )

            best_params = res.X
            print(f"[h{half_idx}] best params: {best_params}")

            # generujemy sygnały i wykreślamy dopasowane segmenty
            signals = spec.signals_builder(best_params, arrays)
            gen_segments = extract_segments_indices(signals)
            gen_set = {tuple(seg) for seg in gen_segments}

            matched = sum(1 for seg in unmatched_segments if tuple(seg) in gen_set)
            if matched:
                unmatched_segments = np.asarray([seg for seg in unmatched_segments if tuple(seg) not in gen_set])
                all_results.append({"iteration": iteration, "params": best_params, "matched": matched})
                print(f"[h{half_idx}] matched={matched}")
            else:
                print(f"[h{half_idx}] no match")
                if extend_budget_on_miss:
                    max_iterations += 1
                    print(f"[h{half_idx}] extend budget -> max_iters={max_iterations}")

            save_checkpoint(ckpt_file, iteration + 1, unmatched_segments, all_results)
            iteration += 1
            if iteration >= max_iterations:
                print(f"[h{half_idx}] reached max_iterations={max_iterations}")
                break

    pd.DataFrame(all_results).to_csv(out_file, index=False)
    if os.path.exists(ckpt_file):
        os.remove(ckpt_file)
    print(f"[h{half_idx}] finished -> {out_file}")


# ===================== IDE‑friendly API =====================
CONFIG = {
    "SPEC": "adx",                     # adx | chaikin | keltner | macd | stoch
    "SPLITS": 3,                        # 0 = cały df (bez binów)
    "CPUS": 16,
    "POP_SIZE": 8192,
    "MAX_ITERS": 10,
    "RESULTS_SUBDIR": "feature_fits_quick",
    "SEARCH_MODE": SEARCH_MODE,         # 'match' | 'mix' | 'distance'
    "EXTEND_ON_MISS": True,             # czy zwiększać budżet iteracji przy 0 matchach
    "ACTIONS_OVERRIDE": None,           # nazwa pliku CSV w REPORT_DIR/optimal_actions lub None
}


def run_spec(
    spec_name: str,
    *,
    splits: int = CONFIG["SPLITS"],
    cpus: int = CONFIG["CPUS"],
    pop_size: int = CONFIG["POP_SIZE"],
    max_iters: int = CONFIG["MAX_ITERS"],
    results_subdir: str = CONFIG["RESULTS_SUBDIR"],
    search_mode: str = CONFIG["SEARCH_MODE"],
    extend_on_miss: bool = CONFIG["EXTEND_ON_MISS"],
    actions_filename: Optional[str] = CONFIG["ACTIONS_OVERRIDE"],
) -> None:
    spec = STRATEGIES[spec_name]

    results_dir = os.path.join(REPORT_DIR, results_subdir)
    actions_dir = os.path.join(REPORT_DIR, "optimal_actions")
    actions_file = actions_filename or spec.actions_file_default
    actions_path = os.path.join(actions_dir, actions_file)

    print(f"CPUs used: {cpus}")
    print(f"Using actions CSV: {actions_path}")

    df = pd.read_csv('C:\Cloud\filips19mail\github\oracle-ESN-LGBM-hyperliquid-trader\data\proccessed\BTCUSDT1m\optimal_actions_cleaned.csv')
    print(f"All segments {int((df['Action'] != 0).sum()) // 2}")

    arrays = spec.arrays_builder(df)

    if splits == 0:
        print("splits=0 -> full df")
        run_part(
            spec=spec,
            df_bin=df.copy(),
            arrays=arrays,
            half_idx=0,
            cpus=cpus,
            pop_size=pop_size,
            max_iterations=max_iters,
            results_dir=results_dir,
            search_mode=search_mode,
            extend_budget_on_miss=extend_on_miss,
        )
        return

    assignments = _equal_freq_assignments(df["Weight"], splits)
    sizes = [int((assignments == i).sum()) for i in range(splits)]
    n_inactive = int((assignments == -1).sum())
    print(f"Created {splits} bins. Sizes: {sizes} | inactive (Weight==0): {n_inactive}")

    for b_idx in range(splits):
        df_b = build_bin_df(df, b_idx, assignments)
        buys = int((df_b["Action"] == 1).sum())
        sells = int((df_b["Action"] == -1).sum())
        w = df_b.loc[df_b["Weight"] != 1.0, "Weight"]
        print(f"=== Bin {b_idx} – buys: {buys} sells: {sells}")
        print(f"=== Weight mean: {w.mean()} max: {w.max()} min: {w.min()} ===")

        run_part(
            spec=spec,
            df_bin=df_b,
            arrays=arrays,  # cache z pełnego df, jak w oryginałach
            half_idx=b_idx,
            cpus=cpus,
            pop_size=pop_size,
            max_iterations=max_iters,
            results_dir=results_dir,
            search_mode=search_mode,
            extend_budget_on_miss=extend_on_miss,
        )


def run(config: Dict[str, Any] = CONFIG) -> None:
    return run_spec(
        config["SPEC"],
        splits=config["SPLITS"],
        cpus=config["CPUS"],
        pop_size=config["POP_SIZE"],
        max_iters=config["MAX_ITERS"],
        results_subdir=config["RESULTS_SUBDIR"],
        search_mode=config["SEARCH_MODE"],
        extend_on_miss=config["EXTEND_ON_MISS"],
        actions_filename=config["ACTIONS_OVERRIDE"],
    )


if __name__ == "__main__":
    t0 = time.time()
    run(CONFIG)
    t1 = time.time()
    print(f"Total execution time: {t1 - t0:.2f} seconds")
