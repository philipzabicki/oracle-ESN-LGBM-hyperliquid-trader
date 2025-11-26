import os
import sys
import time
from datetime import datetime as dt
from multiprocessing import Pool
from functools import partial
import numpy as np
import pandas as pd
import torch
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.core.problem import Problem
from pymoo.operators.crossover.ux import UniformCrossover
from pymoo.operators.mutation.pm import PolynomialMutation
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.optimize import minimize
from time import perf_counter
import shutil


# ===================== CONFIG =====================
TEST_WORKERS = False
MERGE_CHUNKS = False
DATASET_CSV   = r'C:\Cloud\filips19mail\github\oracle-ESN-LGBM-hyperliquid-trader\data\raw\BTCUSDT30m.csv'
OUTPUT_DIR    = r'C:\Cloud\filips19mail\github\oracle-ESN-LGBM-hyperliquid-trader\data\proccessed\BTCUSDT30m'
CHUNKS_SUBDIR = "chunks"

CHUNK_SIZE   = 256 # 1 chromosome length
POP_SIZE     = 3072     # populacja GA
N_GEN        = 100           # liczba generacji
INIT_BALANCE = 10_000.0
FEE          = 0.0006 # USDT Maker / Taker 0.0200%/0.0500% + slippage buffer ~0.0100% = 0.0600%

LOG_EVERY_GEN = 25
N_WORKERS = 16


# ===================== UTILS =====================
def pick_workers(tasks,
                 chunks_dir,
                 candidates=(1,2,4,6,8,10,12),
                 sample_per_worker=2,
                 min_chunks=4,
                 max_chunks=48):
    best_w, best_rate = None, -1.0
    for w in candidates:
        bench_dir = os.path.join(chunks_dir, "_bench")
        os.makedirs(bench_dir, exist_ok=True)
        k = min(max(min_chunks, sample_per_worker * w), max_chunks, len(tasks))
        # build samples 
        samp = []
        for i in range(k):
            cid, close_chunk, chunk_df, _ = tasks[i]
            samp.append((i, close_chunk, chunk_df, bench_dir))
        # clean bench_dir before run
        for f in os.listdir(bench_dir):
            fp = os.path.join(bench_dir, f)
            try: os.remove(fp)
            except: pass
        t0 = perf_counter()
        with Pool(processes=w, maxtasksperchild=16) as pool:
            for _ in pool.imap_unordered(optimize_one_chunk, samp):
                pass
        dt = max(perf_counter() - t0, 1e-9)
        rate = k / dt
        print(f"[{now()}] TUNER workers={w} -> {rate:.3f} chunks/s (k={k})", flush=True)
        # clean bench_dir
        try: shutil.rmtree(bench_dir)
        except: pass
        if rate > best_rate:
            best_rate, best_w = rate, w
    print(f"[{now()}] TUNER picked N_WORKERS={best_w} ({best_rate:.3f} chunks/s)")
    return best_w



def now() -> str:
    return dt.now().strftime("%H:%M:%S")

def human_secs(secs: float) -> str:
    m, s = divmod(int(secs), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def vram_info() -> tuple[float, float, float]:
    """Zwraca (used_GB, free_GB, total_GB) albo zera bez CUDA."""
    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        total_gb = total / (1024**3)
        free_gb  = free  / (1024**3)
        used_gb  = total_gb - free_gb
        return used_gb, free_gb, total_gb
    return 0.0, 0.0, 0.0


# ===================== BACKTEST =====================
@torch.no_grad()
def batch_backtest_signals(
    close_tensor: torch.Tensor,
    signals_tensor: torch.Tensor,
    init_balance: float,
    fee: float,
) -> torch.Tensor:
    device = close_tensor.device
    dtype  = close_tensor.dtype

    pop, T = signals_tensor.shape
    cash        = torch.full((pop,), init_balance, device=device, dtype=dtype)
    in_position = torch.zeros((pop,), dtype=torch.bool, device=device)
    entry_px    = torch.empty((pop,), device=device, dtype=dtype)

    use_amp = (device.type == "cuda")
    with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
        for t in range(T):
            s_t = signals_tensor[:, t]
            px  = close_tensor[t]
            # OPEN
            open_mask = (~in_position) & (s_t > 0)
            if open_mask.any():
                entry_px[open_mask] = px
                in_position[open_mask] = True
            # CLOSE
            close_mask = in_position & (s_t < 0)
            if close_mask.any():
                r = px / entry_px[close_mask] # r = px_close / px_open
                growth = r - fee * (1.0 + r) # futures fee: cash *= r - fee * (1 + r)
                cash[close_mask] *= growth
                in_position[close_mask] = False
    return cash - init_balance


class TorchSignalsProblem(Problem):
    def __init__(self, close_chunk: np.ndarray, init_balance=INIT_BALANCE, fee=FEE):
        self.device = 'cuda'
        self.close_t = torch.as_tensor(close_chunk, dtype=torch.float32, device=self.device)
        self.init_balance = init_balance
        self.fee = fee
        T = close_chunk.shape[0]
        super().__init__(
            n_var=T,
            n_obj=1,
            n_constr=0,
            xl=-1,
            xu=1,
            vtype=int,
            elementwise_evaluation=False,
        )
    def _evaluate(self, X, out, *args, **kwargs):
        sig = torch.as_tensor(X, dtype=torch.int8, device=self.device)
        rewards = batch_backtest_signals(self.close_t, sig, self.init_balance, self.fee)
        out["F"] = (-rewards).detach().cpu().numpy()


def ga_callback(chunk_id: int, t0: float, alg) -> bool:
    if alg.n_gen % LOG_EVERY_GEN != 0:
        return False
    F = alg.pop.get("F")
    F = np.squeeze(F, axis=1) if F.ndim == 2 else F
    # used, free, _ = vram_info()
    print(
        f"[{now()}] [chunk {chunk_id:05d}] gen={alg.n_gen:03d} "
        f"best_reward={-F.min():.4f} mean={-F.mean():.4f} median={-np.median(F):.4f} "
        f"| elapsed={human_secs(time.time() - t0)}",
        # f" | VRAM used={used:.2f}GB free={free:.2f}GB",
        flush=True
    )
    return False

def optimize_one_chunk(args):
    (chunk_id, close_chunk, chunk_df, out_dir) = args

    torch.set_num_threads(1)
    if torch.cuda.is_available():
        torch.cuda.set_device(0)

    actions_path = os.path.join(out_dir, f"chunk_{chunk_id:05d}.csv")
    if os.path.exists(actions_path):
        print(f"[{now()}] [SKIP] chunk {chunk_id:05d} istnieje -> {actions_path}", flush=True)
        return chunk_id, None, None

    T = close_chunk.shape[0]
    print(f"[{now()}] [START] chunk {chunk_id:05d} | T={T} | pop={POP_SIZE} | n_gen={N_GEN}", flush=True)
    t0 = time.time()

    problem = TorchSignalsProblem(close_chunk)
    algorithm = GA(
        pop_size=POP_SIZE,
        sampling=IntegerRandomSampling(),
        crossover=UniformCrossover(repair=RoundingRepair()),
        mutation=PolynomialMutation(eta=1, repair=RoundingRepair()),
        eliminate_duplicates=False,
    )

    cb = partial(ga_callback, chunk_id, t0)
    res = minimize(
        problem,
        algorithm,
        termination=("n_gen", N_GEN),
        save_history=False,
        verbose=False,
        callback=cb
    )

    best_reward  = float(-res.F[0])

    # === SAVE CHUNK ===
    chunk_df["Action"] = pd.Series(res.X, dtype="int8")
    chunk_df.to_csv(actions_path, index=False)

    dt_sec = time.time() - t0
    print(
        f"[{now()}] [OK] chunk {chunk_id:05d} zapisany -> {actions_path} "
        f"(best_reward={best_reward:.4f}, time={human_secs(dt_sec)})",
        flush=True
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return chunk_id, best_reward


try:
    batch_backtest_signals = torch.compile(
        batch_backtest_signals, mode="reduce-overhead", dynamic=True
    )
except Exception:
    pass


def main():
    assert torch.cuda.is_available()

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    CHUNKS_DIR = os.path.join(OUTPUT_DIR, CHUNKS_SUBDIR)
    os.makedirs(CHUNKS_DIR, exist_ok=True)

    df = pd.read_csv(DATASET_CSV)
    close_full = df["Close"].to_numpy(dtype=np.float32)
    T_all = close_full.shape[0]
    n_chunks = (T_all + CHUNK_SIZE - 1) // CHUNK_SIZE

    # Baner
    used, free, total = vram_info()
    print("="*92)
    print(f"[{now()}] START GA")
    print(f"  DATASET: {DATASET_CSV}")
    print(f"  ROWS:    {T_all:,}")
    print(f"  CHUNK:   {CHUNK_SIZE}")
    print(f"  CHUNKS:  {n_chunks}")
    print(f"  GA:      pop_size={POP_SIZE} n_gen={N_GEN}")
    if total > 0:
        print(f"  GPU:     VRAM used={used:.2f} GB | free={free:.2f} GB | total={total:.2f} GB")
    print(f"  OUTPUT:  {OUTPUT_DIR}")
    print(f"  CHUNKS:  {CHUNKS_DIR}")
    global N_WORKERS
    print(f"  WORKERS: {N_WORKERS}")
    print("="*92, flush=True)

    # Zadania dla workerów — przekazujemy:
    #  - wycinek 'Close' dla optymalizacji
    #  - wycinek pełnego DF do zapisu (oryginalne kolumny)
    tasks = []
    chunk_id = 0
    for start in range(0, T_all, CHUNK_SIZE):
        end = min(start + CHUNK_SIZE, T_all)
        close_chunk = close_full[start:end]
        # w main(), przy budowaniu tasks:
        chunk_df = df.iloc[start:end].reset_index(drop=True)
        tasks.append((chunk_id, close_chunk, chunk_df, CHUNKS_DIR))
        chunk_id += 1

    if TEST_WORKERS:
        N_WORKERS = pick_workers(tasks,
                     CHUNKS_DIR,
                     candidates=(1,2,4,6,8,10,12,14,16,18,20),
                     sample_per_worker=2,   # np. 2×w
                     min_chunks=4,
                     max_chunks=80)
        print(f"[{now()}] Tuner set N_WORKERS={N_WORKERS}", flush=True)

    t_all0 = time.time()
    with Pool(processes=N_WORKERS) as pool:
        for i, _ in enumerate(pool.imap_unordered(optimize_one_chunk, tasks), 1):
            done_ratio = i / n_chunks
            print(
                f"[{now()}] [PROGRESS] chunks {i}/{n_chunks} "
                f"({done_ratio:6.2%}) | elapsed={human_secs(time.time()-t_all0)}",
                flush=True
            )

    if MERGE_CHUNKS:
        merged_list = []
        for cid in range(n_chunks):
            p = os.path.join(CHUNKS_DIR, f"chunk_{cid:05d}.csv")
            if not os.path.exists(p):
                print(f"[{now()}] [MISS] brak chunku {cid:05d} -> {p}", flush=True)
                continue
            part = pd.read_csv(p)
            merged_list.append(part)

        if not merged_list:
            print(f"[{now()}] [WARN] Brak chunków do scalenia.", flush=True)
        else:
            final_df = pd.concat(merged_list, axis=0, ignore_index=True)

            # sanity: kolumna action jako int (int8 dla oszczędności)
            if "Action" not in final_df.columns:
                print(f"[ERR] Brak kolumny 'action' w scalonych chunkach.", flush=True)
                sys.exit(2)
            final_df["Action"] = final_df["Action"].astype("int8")

            # sanity: długość jak wejście
            if len(final_df) != len(df):
                print(f"[WARN] Długość finalna ({len(final_df)}) ≠ źródłowa ({len(df)}).", flush=True)

            merged_path = os.path.join(OUTPUT_DIR, "dataset_with_actions.csv")
            final_df.to_csv(merged_path, index=False)
            print(f"[{now()}] [MERGE] zapisano finalny DF -> {merged_path}", flush=True)

    print(f"[{now()}] DONE | total_time={human_secs(time.time()-t_all0)}", flush=True)


if __name__ == "__main__":
    main()
