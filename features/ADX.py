from numpy import count_nonzero, roll, where, divide, maximum, clip, zeros_like, array, frombuffer
from scipy.spatial import distance
from talib import TRANGE
from functools import lru_cache
from pymoo.core.variable import Real, Integer, Choice
from pymoo.core.problem import ElementwiseProblem

from .ta_tools import MA_FUNCS, extract_segments_indices, get_1d_ma, ADX_trend_signal, ADX_DIs_cross_above_threshold, ADX_DIs_approaching_cross_above_threshold

# import os
# def log_mix_metrics(m1, m2, m3):
#     with open(f"data\\fitting_metrics_log{os.getpid()}.csv", "ab", buffering=0) as f:
#         f.write(f"{m1},{m2},{m3}\n".encode("ascii"))
        
TRANGE_BYTES = None
TRANGE_SHAPE = None
UP_MOVE_BYTES = None
UP_MOVE_SHAPE = None
DOWN_MOVE_BYTES = None
DOWN_MOVE_SHAPE = None
ACTIONS = None
WEIGHTS = None
W_MATCH_TARGET  = 0.01674751834746737073658605509366
W_MATCH_NONZERO = 0.27964061404796799547858561735869
W_REV_DIST      = 0.70361186760456463378482832754765

class ADXFitting(ElementwiseProblem):
    def __init__(self, target_segments, min_match_factor=0.01, mode='match', *args, **kwargs):
        if target_segments is None:
            raise ValueError("ADXFitting: target_segments cannot be None")

        self.mode = mode
        self.target_segments = target_segments
        self.target_segments_count = self.target_segments.shape[0]
        self.min_match_factor = min_match_factor

        no_vol_ma_options = [k for k in MA_FUNCS.keys() if "VWMA" not in k]
        adx_variables = {
            "signal_type": Choice(
                options=[
                    "ADX_trend_signal",
                    "ADX_DIs_cross_above_threshold",
                    "ADX_DIs_approaching_cross_above_threshold"
                ]
            ),
            "atr_period": Integer(bounds=(2, 2000)),
            "posDM_period": Integer(bounds=(2, 2000)),
            "negDM_period": Integer(bounds=(2, 2000)),
            "adx_period": Integer(bounds=(2, 2000)),
            "ma_type_atr": Choice(options=no_vol_ma_options),
            "ma_type_posDM": Choice(options=no_vol_ma_options),
            "ma_type_negDM": Choice(options=no_vol_ma_options),
            "ma_type_adx": Choice(options=no_vol_ma_options),
            "adx_threshold": Real(bounds=(0, 100))
        }
        self.signal_func_mapping = {
            "ADX_trend_signal": ADX_trend_signal,
            "ADX_DIs_cross_above_threshold": ADX_DIs_cross_above_threshold,
            "ADX_DIs_approaching_cross_above_threshold": ADX_DIs_approaching_cross_above_threshold,
        }
        super().__init__(*args, vars=adx_variables, n_obj=1, **kwargs)

    def _evaluate(self, X, out, *args, **kwargs):
        global ACTIONS, WEIGHTS
        # print(f'X {X}')
        adx, plus_DI, minus_DI = custom_adx(
            None,
            atr_period=X["atr_period"],
            posDM_period=X["posDM_period"],
            negDM_period=X["negDM_period"],
            adx_period=X["adx_period"],
            ma_type_atr=X["ma_type_atr"],
            ma_type_posDM=X["ma_type_posDM"],
            ma_type_negDM=X["ma_type_negDM"],
            ma_type_adx=X["ma_type_adx"],
        )
        try:
            # Use mapping to select the function based on signals_source
            func = self.signal_func_mapping[X["signal_type"]]
        except KeyError:
            raise ValueError("Unknown signals source, available {ADX_trend_signal, ADX_DIs_cross_above_threshold"
                             "ADX_DIs_approaching_cross_above_threshold}")

        signals = array(func(adx, plus_DI, minus_DI, X["adx_threshold"]))
        if self.mode in ['match', 'mix']:
            extracted_signals = extract_segments_indices(signals)
            extracted_signals_set = {tuple(seg) for seg in extracted_signals}
            match_count = sum(
                1 for seg in self.target_segments if tuple(seg) in extracted_signals_set
            )
            nonzero_signals = count_nonzero(signals)
            threshold = self.min_match_factor * self.target_segments_count

            if match_count < threshold:
                missing_ratio = (threshold - match_count) / threshold
                penalty = missing_ratio * self.target_segments_count
                out["F"] = penalty
            else:
                match_ratio_target = match_count / self.target_segments_count
                match_ratio_nonzero = match_count / (nonzero_signals + 1e-8)
                if self.mode == 'mix':
                    rev_dist = 1 / distance.euclidean(ACTIONS, signals, w=WEIGHTS)
                    # log_mix_metrics(match_ratio_target, match_ratio_nonzero, rev_dist)
                    score = (
                        W_MATCH_TARGET  * match_ratio_target +
                        W_MATCH_NONZERO * match_ratio_nonzero +
                        W_REV_DIST      * rev_dist
                    )
                    out["F"] = -score
                else:
                    out["F"] = -(match_ratio_target + match_ratio_nonzero)
        elif self.mode == 'distance':
            out["F"] = distance.euclidean(ACTIONS, signals, w=WEIGHTS)


def get_adx_signals(params, ohlcv_np):
    adx, plus_DI, minus_DI = custom_adx(
                ohlcv_np,
                atr_period=params["atr_period"],
                posDM_period=params["posDM_period"],
                negDM_period=params["negDM_period"],
                adx_period=params["adx_period"],
                ma_type_atr=params["ma_type_atr"],
                ma_type_posDM=params["ma_type_posDM"],
                ma_type_negDM=params["ma_type_negDM"],
                ma_type_adx=params["ma_type_adx"],
            )
    signal_func_mapping = {
        "ADX_trend_signal": ADX_trend_signal,
        "ADX_DIs_cross_above_threshold": ADX_DIs_cross_above_threshold,
        "ADX_DIs_approaching_cross_above_threshold": ADX_DIs_approaching_cross_above_threshold,
    }
    return array(signal_func_mapping[params["signal_type"]](adx, plus_DI, minus_DI, params["adx_threshold"]))


@lru_cache(maxsize=32)
def custom_atr_cache(atr_ma_type: int, atr_period: int):
    global TRANGE_BYTES, TRANGE_SHAPE
    if TRANGE_BYTES is None or TRANGE_SHAPE is None:
        raise ValueError("Global True Range data not initialized!")
    true_range = frombuffer(TRANGE_BYTES).reshape(TRANGE_SHAPE)
    return get_1d_ma(true_range, atr_ma_type, atr_period)


@lru_cache(maxsize=32)
def custom_pos_dm_cache(ma_type_posDM: int, posDM_period: int):
    global UP_MOVE_BYTES, UP_MOVE_SHAPE
    if UP_MOVE_BYTES is None or UP_MOVE_SHAPE is None:
        raise ValueError("Global +DM data not initialized!")
    up_move = frombuffer(UP_MOVE_BYTES).reshape(UP_MOVE_SHAPE)
    return get_1d_ma(up_move, ma_type_posDM, posDM_period)


@lru_cache(maxsize=32)
def custom_neg_dm_cache(ma_type_negDM: int, negDM_period: int):
    global DOWN_MOVE_BYTES, DOWN_MOVE_SHAPE
    if DOWN_MOVE_BYTES is None or DOWN_MOVE_SHAPE is None:
        raise ValueError("Global -DM data not initialized!")
    down_move = frombuffer(DOWN_MOVE_BYTES).reshape(DOWN_MOVE_SHAPE)
    return get_1d_ma(down_move, ma_type_negDM, negDM_period)


def adx_initializer(ohlcv, actions, weights):
    global TRANGE_BYTES, TRANGE_SHAPE
    global UP_MOVE_BYTES, UP_MOVE_SHAPE
    global DOWN_MOVE_BYTES, DOWN_MOVE_SHAPE
    global ACTIONS, WEIGHTS

    ACTIONS, WEIGHTS = actions, weights
    # Precompute the byte representation and shape of the constant array.
    true_range = TRANGE(*ohlcv[:, 1:4].T)
    TRANGE_BYTES = true_range.tobytes()
    TRANGE_SHAPE = true_range.shape

    prev_high = roll(ohlcv[:, 1], 1)
    prev_high[0] = ohlcv[0, 1]
    prev_low = roll(ohlcv[:, 2], 1)
    prev_low[0] = ohlcv[0, 2]

    high_diff = ohlcv[:, 1] - prev_high
    low_diff = prev_low - ohlcv[:, 2]
    up_move = where((high_diff > low_diff) & (high_diff > 0), high_diff, 0.0)
    down_move = where((low_diff > high_diff) & (low_diff > 0), low_diff, 0.0)

    UP_MOVE_BYTES = up_move.tobytes()
    UP_MOVE_SHAPE = up_move.shape
    DOWN_MOVE_BYTES = down_move.tobytes()
    DOWN_MOVE_SHAPE = down_move.shape


def custom_adx(ohlcv,
               atr_period,
               posDM_period,
               negDM_period,
               adx_period,
               ma_type_atr,
               ma_type_posDM,
               ma_type_negDM,
               ma_type_adx):
    if ohlcv is None:
        global TRANGE_BYTES, TRANGE_SHAPE
        global UP_MOVE_BYTES, UP_MOVE_SHAPE
        global DOWN_MOVE_BYTES, DOWN_MOVE_SHAPE
        if (TRANGE_BYTES is None or TRANGE_SHAPE is None or
            UP_MOVE_BYTES is None or UP_MOVE_SHAPE is None or
            DOWN_MOVE_BYTES is None or DOWN_MOVE_SHAPE is None):
            raise ValueError(
                "custom_adx: ohlcv=None i niezainicjalizowane globale. "
                "Upewnij się, że adx_initializer został wywołany w workerze."
            )
        TR_smooth     = custom_atr_cache(ma_type_atr, atr_period)
        pos_DM_smooth = custom_pos_dm_cache(ma_type_posDM, posDM_period)
        neg_DM_smooth = custom_neg_dm_cache(ma_type_negDM, negDM_period)

    else:
        true_range = TRANGE(*ohlcv[:, 1:4].T)
        TR_smooth = get_1d_ma(true_range, ma_type_atr, atr_period)

        prev_high = roll(ohlcv[:, 1], 1)
        prev_high[0] = ohlcv[0, 1]
        prev_low = roll(ohlcv[:, 2], 1)
        prev_low[0] = ohlcv[0, 2]

        high_diff = ohlcv[:, 1] - prev_high
        low_diff = prev_low - ohlcv[:, 2]

        up_move = where((high_diff > low_diff) & (high_diff > 0.0), high_diff, 0.0)
        down_move = where((low_diff > high_diff) & (low_diff > 0.0), low_diff, 0.0)

        pos_DM_smooth = get_1d_ma(up_move,  ma_type_posDM, posDM_period)
        neg_DM_smooth = get_1d_ma(down_move, ma_type_negDM, negDM_period)

    # Ensure non-negative DM and safe denominators
    pos_DM_smooth = maximum(pos_DM_smooth, 0.0)
    neg_DM_smooth = maximum(neg_DM_smooth, 0.0)
    tiny = 1e-12  # safer than float64 eps for price scales

    # plus/minus DI as percents in a numerically safe way
    plus = divide(pos_DM_smooth, TR_smooth, out=zeros_like(TR_smooth), where=abs(TR_smooth) > tiny)
    minus = divide(neg_DM_smooth, TR_smooth, out=zeros_like(TR_smooth), where=abs(TR_smooth) > tiny)
    plus_DI = 100.0 * plus
    minus_DI = 100.0 * minus

    # Robust DX in [0, 1], then scale by 100
    denom = abs(plus_DI) + abs(minus_DI)
    DX = divide(abs(plus_DI - minus_DI), denom, out=zeros_like(denom), where=denom > tiny)
    DX = clip(DX, 0.0, 1.0)
    DX_raw = 100.0 * DX

    return get_1d_ma(DX_raw, ma_type_adx, adx_period), plus_DI, minus_DI