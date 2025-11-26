import os
import gc
import pickle
import time
import json
from numba import jit
from pathlib import Path
# import numpy as np
from multiprocessing import Pool
# from multiprocessing.pool import ThreadPool

import numpy as np
import pandas as pd
# from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.core.mixed import MixedVariableGA
# import matplotlib.pyplot as plt
from pymoo.core.mixed import (
    MixedVariableMating,
    MixedVariableSampling,
    MixedVariableDuplicateElimination,
)
from pymoo.core.problem import StarmapParallelization
from pymoo.core.variable import Real, Integer, Choice, Binary
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.crossover.ux import UX
from pymoo.operators.mutation.pm import PolynomialMutation as PM
from pymoo.operators.mutation.bitflip import BFM
from pymoo.operators.mutation.rm import ChoiceRandomMutation
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.optimize import minimize
from pymoo.termination.default import DefaultSingleObjectiveTermination

from features.ADX import ADXFitting, adx_initializer, get_adx_signals
from features.ChaikinOsc import ChaikinOscillatorFitting, adl_initializer, get_chaikin_oscillator_signals
from features.KeltnerChannel import KeltnerChannelFitting, keltner_channel_initializer, get_keltner_channel_signals
from features.MACD import MACDFitting, macd_initializer, get_macd_signals
from features.StochOsc import StochasticOscillatorFitting, stochastic_oscillator_initializer, get_stochastic_oscillator_signals

def df_size_mib(df):
    bytes_used = df.memory_usage(index=True, deep=True).sum()
    return bytes_used / 1024**2


def to_serializable_params(params):
    clean = {}
    for k, v in params.items():
        if isinstance(v, np.integer):
            clean[k] = int(v)
        elif isinstance(v, np.floating):
            clean[k] = float(v)
        else:
            clean[k] = v
    return clean


def save_checkpoint(file_fullpath, iteration, unmatched_segments, all_results):
    checkpoint = {
        "iteration": iteration,
        "unmatched_segments": unmatched_segments,
        "all_results": all_results,
    }
    with open(file_fullpath, "wb") as f:
        pickle.dump(checkpoint, f)


def load_checkpoint(file_fullpath):
    if os.path.exists(file_fullpath):
        with open(file_fullpath, "rb") as f:
            return pickle.load(f)
    else:
        return None
    

@jit(nopython=True, nogil=True, cache=True)
def extract_segments_indices(signal):
    n = signal.shape[0]
    segments_out = np.empty((n // 2, 2), dtype=np.int64)
    seg_count = 0
    i = 0
    while i < n:
        if signal[i] == 1:
            start = i
            i += 1
            while i < n and signal[i] != -1:
                i += 1
            if i < n:  # Found -1
                segments_out[seg_count, 0] = start
                segments_out[seg_count, 1] = i
                seg_count += 1
        else:
            i += 1
    return segments_out[:seg_count]


def _equal_freq_assignments(weight_s, n_splits):
    weights = weight_s.to_numpy()
    active = weights != 1.0
    n_active = int(active.sum())

    ranks = weight_s[active].rank(method="average").to_numpy()
    # print(f'ranks {ranks}')
    bins_active = np.floor(ranks * n_splits / n_active).astype(int)
    # print(f'bins_active {bins_active}')
    bins_active = np.clip(bins_active, 0, n_splits - 1)
    # print(f'bins_active {bins_active}')

    assignments = np.full(len(weight_s), -1, dtype=int)
    # print(f'assignments {assignments}')
    assignments[active] = bins_active
    # print(f'assignments {assignments}')
    return assignments


def build_bin_df(df, bin_idx, assignments):
    hdf = df.copy()
    mask = (assignments == bin_idx)
    hdf.loc[~mask, "Action"] = 0
    hdf.loc[~mask, "Weight"] = 1.0
    return hdf


def run_bin_opt(actions_np, weights_np, bin_idx, ohlcv_np, max_iterations, pop_size, ind_name, backup_path):
    backup_path = Path(backup_path)
    filename = f"{ind_name}_pop{pop_size}_iters{max_iterations}_mode{SEARCH_MODE}_bin{bin_idx}"
    checkpoint_file = backup_path / (filename + ".pkl")

    checkpoint = load_checkpoint(checkpoint_file)
    if checkpoint is not None:
        iteration = int(checkpoint.get("iteration", 0))
        unmatched_segments = checkpoint.get("unmatched_segments", np.empty((0, 2), dtype=np.int64))
        all_results = checkpoint.get("all_results", {})

        # 👇 NOWE: jeśli ten checkpoint już "wyczerpał" liczbę iteracji
        # albo nie ma segmentów do dopasowania, to NIE odpalamy GA jeszcze raz
        if iteration >= max_iterations or unmatched_segments.shape[0] == 0:
            print(
                f"[Indicator {ind_name} bin {bin_idx}] checkpoint complete – "
                f"iterations={iteration}, remaining_segments={len(unmatched_segments)}. Skipping GA."
            )
            return all_results

        print(
            f"[Indicator {ind_name} bin {bin_idx}] Resuming at iter {iteration} "
            f"with {len(unmatched_segments)} segments left"
        )
    else:
        iteration = 0
        unmatched_segments = extract_segments_indices(actions_np)
        all_results = {}
        print(
            f"[Indicator {ind_name} bin {bin_idx}] Starting – "
            f"initial segments: {len(unmatched_segments)}"
        )

        if unmatched_segments.shape[0] == 0:
            print(f"[Indicator {ind_name} bin {bin_idx}] No actionable segments – skip.")
            return {}

    # inicjalizacja globala + workerów
    INITIALIZER_MAP[ind_name](ohlcv_np, actions_np, weights_np)

    with Pool(
        CPU_CORES_COUNT,
        initializer=INITIALIZER_MAP[ind_name],
        initargs=(ohlcv_np, actions_np, weights_np),
    ) as pool:
        runner = StarmapParallelization(pool.starmap)

        while unmatched_segments.shape[0]:
            # 👇 dodatkowy bezpiecznik na wypadek dziwnego checkpointu
            if iteration >= max_iterations:
                print(
                    f"[Indicator {ind_name} bin {bin_idx}] reached "
                    f"{max_iterations} iterations (guard at loop start)."
                )
                break

            print(f"[Indicator {ind_name} bin {bin_idx}] iter {iteration}, segments: {len(unmatched_segments)}")
        
            problem = PROBLEM_MAP[ind_name](
                target_segments=unmatched_segments,
                mode=SEARCH_MODE,
                elementwise_runner=runner,
            )
            algorithm = ALGORITHM(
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

            print(f'Best parameters found: {res.X}')

            signals = PARAMS_TO_SIG_MAP[ind_name](res.X, ohlcv_np)
            gen_segments = extract_segments_indices(signals)
            gen_segments_set = {tuple(seg) for seg in gen_segments}
            matched = sum(1 for seg in unmatched_segments if tuple(seg) in gen_segments_set)

            if matched:
                unmatched_segments = np.array(
                    [seg for seg in unmatched_segments if tuple(seg) not in gen_segments_set]
                )
                all_results[iteration] = {
                    "params": to_serializable_params(res.X),
                    "matched": int(matched),
                }
                print(f"[Indicator {ind_name} bin {bin_idx}] matched: {matched}")
            else:
                print(f"WARNING! [Indicator {ind_name} bin {bin_idx}] no match!")

            # zapisujemy ile ITERACJI JUŻ ZROBILIŚMY (następny numer)
            save_checkpoint(checkpoint_file, iteration + 1, unmatched_segments, all_results)
            iteration += 1
            gc.collect()

    print(f"[Indicator {ind_name} bin {bin_idx}] finished – total iters: {iteration}")
    # checkpoint zostaje na dysku
    return all_results


PROBLEM_MAP = {'ADX': ADXFitting,
               'ChaikinOsc': ChaikinOscillatorFitting,
               'KeltnerChannel': KeltnerChannelFitting,
               'MACD': MACDFitting,
               'StochOsc': StochasticOscillatorFitting
               }
INITIALIZER_MAP = {'ADX': adx_initializer,
                   'ChaikinOsc': adl_initializer,
                   'KeltnerChannel': keltner_channel_initializer,
                   'MACD': macd_initializer,
                   'StochOsc': stochastic_oscillator_initializer
                   }
PARAMS_TO_SIG_MAP = {'ADX': get_adx_signals,
                     'ChaikinOsc': get_chaikin_oscillator_signals,
                     'KeltnerChannel': get_keltner_channel_signals,
                     'MACD': get_macd_signals,
                     'StochOsc': get_stochastic_oscillator_signals
                     }

CONFIG_FILE = "configs/fit_indicators_config.json"

CPU_CORES_COUNT = 16
SEARCH_MODE = 'mix'
print(f"CPUs used: {CPU_CORES_COUNT}")

ALGORITHM = MixedVariableGA
TERMINATION = DefaultSingleObjectiveTermination(
    # tolerancje – agresywniejsze niż domyślne, ale nie ekstremalne
    xtol=1e-5,    # ruch w przestrzeni X
    cvtol=1e-8,   # i tak nie masz ograniczeń, więc to raczej no-op
    ftol=1e-4,    # stop jeśli F praktycznie nie poprawia się
    period=10,    # okno „robust termination” – ~10 generacji

    # globalne limity – „większa populacja, mniej generacji”
    n_max_gen=30
)
MATING = MixedVariableMating(
    crossover={
        # Binary – na wszelki wypadek, nawet jeśli teraz nie używasz
        Binary: UX(),
        # Real – Twój SBX z eta=3
        Real: SBX(eta=3),
        # Integer – SBX z zaokrąglaniem
        Integer: SBX(eta=3, vtype=float, repair=RoundingRepair()),
        # Choice – to, co ma domyślna implementacja
        Choice: UX(),
    },
    mutation={
        Binary: BFM(),
        # Real – Twój PM z eta=7
        Real: PM(eta=7),
        # Integer – PM z zaokrąglaniem
        Integer: PM(eta=7, vtype=float, repair=RoundingRepair()),
        # Choice – tak jak w źródłach pymoo: ChoiceRandomMutation
        Choice: ChoiceRandomMutation(),
    },
    eliminate_duplicates=MixedVariableDuplicateElimination(),
)


def main():
    CONFIG_PATH = Path(CONFIG_FILE)
    with CONFIG_PATH.open('r', encoding='utf-8') as f:
        cfg = json.load(f)

    for pair, pair_cfg in cfg["pairs"].items():
        intervals_cfg = pair_cfg["intervals"]

        for interval, interval_cfg in intervals_cfg.items():
            indicators_cfg = interval_cfg["indicators"]
            # Używamy Path zamiast gołego stringa
            data_path = Path(interval_cfg["data_path"])

            # Nowe katalogi na backupy i wyniki
            backup_dir = data_path / "indicator_backup"
            results_dir = data_path / "fit_results"
            backup_dir.mkdir(parents=True, exist_ok=True)
            results_dir.mkdir(parents=True, exist_ok=True)
            df = pd.read_csv(os.path.join(data_path, "optimal_actions_cleaned.csv"))
            print(f"DataFrame {pair} | {interval} size ~{df_size_mib(df):.2f} MiB")

            ohlcv_np = df.to_numpy()[:, 1:6].astype(np.float64)
            print(f"ohlcv_np: {ohlcv_np.nbytes / 1024**2:.2f} MiB")
            actions_base = df["Action"].to_numpy()
            weights_base = df["Weight"].to_numpy()
            

            for ind_name, ind_params in indicators_cfg.items():
                print(f"{pair} | {interval} | {ind_name} | {ind_params}")
                n_splits = ind_params['n_splits']
                assignments = _equal_freq_assignments(df["Weight"], n_splits)
                print('assignments:', np.unique(assignments, return_counts=True))

                sizes = [int((assignments == i).sum()) for i in range(n_splits)]
                n_inactive = int((assignments == -1).sum())
                print(f"Created {n_splits} bins. Sizes (active only): {sizes} | inactive: {n_inactive}")

                output_file = results_dir / f"{ind_name}_pop{ind_params['pop_size']}_iters{ind_params['iterations']}_mode{SEARCH_MODE}.json"

                existing_results = {}
                done_bins = set()

                if os.path.exists(output_file):
                    with open(output_file, "r", encoding="utf-8") as f:
                        existing_results = json.load(f)

                    done_bins = {
                        int(k.split("_")[1])
                        for k in existing_results.keys()
                        if k.startswith("bin_")
                    }

                    # jeśli mamy komplet binów -> nic więcej nie liczymy dla tego indykatora
                    if done_bins == set(range(n_splits)):
                        print(
                            f"[Indicator {ind_name}] all {n_splits} bins already done "
                            f"for POP={ind_params['pop_size']}, iters={ind_params['iterations']}, mode={SEARCH_MODE}. Skipping."
                        )
                        continue
                    else:
                        print(
                            f"[Indicator {ind_name}] existing results in {output_file}, "
                            f"bins done: {sorted(done_bins)} – will compute only missing bins."
                        )

                # startujemy z tym co już mamy (albo z pustym słownikiem)
                bin_results = dict(existing_results)
                # ========================================================================

                for b_idx in range(n_splits):
                    # jeśli bin już jest w JSON-ie -> nie liczymy go drugi raz
                    if b_idx in done_bins:
                        print(f"[Indicator {ind_name}] bin {b_idx} already present in JSON – skipping.")
                        continue

                    bin_mask = (assignments == b_idx)

                    actions_b = actions_base.copy()
                    weights_b = weights_base.copy()

                    inactive_mask = ~bin_mask
                    actions_b[inactive_mask] = 0
                    weights_b[inactive_mask] = 1.0

                    buys = int((actions_b == 1).sum())
                    sells = int((actions_b == -1).sum())
                    print(f"\n=== Bin {b_idx} – buys: {buys} sells: {sells} ===")

                    w_active = weights_b[weights_b != 1.0]
                    if w_active.size > 0:
                        print(f"=== Weight mean: {w_active.mean()} max: {w_active.max()} min: {w_active.min()} ===")
                    else:
                        print("=== No active weights in this bin ===")

                    bin_res = run_bin_opt(
                        actions_np=actions_b,
                        weights_np=weights_b,
                        bin_idx=b_idx,
                        ohlcv_np=ohlcv_np,
                        max_iterations=ind_params["iterations"],
                        pop_size=ind_params["pop_size"],
                        ind_name=ind_name,
                        backup_path=backup_dir,
                    )

                    if bin_res:
                        bin_results[f"bin_{b_idx}"] = bin_res

                if bin_results:
                    with open(output_file, "w", encoding="utf-8") as f:
                        json.dump(bin_results, f, indent=2)
                    print(f"[Indicator {ind_name}] all bins saved to {output_file}")


if __name__ == "__main__":
    start_time = time.time()
    main()
    print(f"Total execution time: {time.time() - start_time:.2f} seconds")
