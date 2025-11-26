from numpy import array, count_nonzero, frombuffer
from scipy.spatial import distance
from functools import lru_cache
from pymoo.core.variable import Integer, Choice
from pymoo.core.problem import ElementwiseProblem

from .ta_tools import MA_FUNCS, extract_segments_indices, get_ma_from_source, get_1d_ma, MACD_lines_cross_with_zero, MACD_lines_cross, MACD_lines_approaching_cross_with_zero, MACD_lines_approaching_cross, MACD_signal_line_zero_cross, MACD_line_zero_cross, MACD_histogram_reversal
# import os
# def log_mix_metrics(m1, m2, m3):
#     with open(f"data\\fitting_metrics_log{os.getpid()}.csv", "ab", buffering=0) as f:
#         f.write(f"{m1},{m2},{m3}\n".encode("ascii"))

OHLCV_BYTES = None
OHLCV_SHAPE = None
ACTIONS = None
WEIGHTS = None
W_MATCH_TARGET  = 0.01674751834746737073658605509366
W_MATCH_NONZERO = 0.27964061404796799547858561735869
W_REV_DIST      = 0.70361186760456463378482832754765


class MACDFitting(ElementwiseProblem):
    def __init__(self, target_segments, min_match_factor=0.01, mode='match', *args, **kwargs):
        if target_segments is None:
            raise ValueError("ChaikinOscillatorFitting: target_segments cannot be None")

        self.mode = mode
        self.target_segments = target_segments
        self.target_segments_count = self.target_segments.shape[0]
        self.min_match_factor = min_match_factor

        self.signal_func_mapping = {
            "lines_cross_with_zero": MACD_lines_cross_with_zero,
            "lines_cross": MACD_lines_cross,
            "lines_approaching_cross_with_zero": MACD_lines_approaching_cross_with_zero,
            "lines_approaching_cross": MACD_lines_approaching_cross,
            "signal_line_zero_cross": MACD_signal_line_zero_cross,
            "MACD_line_zero_cross": MACD_line_zero_cross,
            "histogram_reversal": MACD_histogram_reversal,
        }
        all_ma_options = list(MA_FUNCS.keys())
        no_vol_ma_options = [k for k in MA_FUNCS.keys() if "VWMA" not in k]
        macd_variables = {
            "signal_type": Choice(
                options=[
                    "lines_cross_with_zero",
                    "lines_cross",
                    "lines_approaching_cross_with_zero",
                    "lines_approaching_cross",
                    "signal_line_zero_cross",
                    "MACD_line_zero_cross",
                    "histogram_reversal",
                ]
            ),
            "fast_source": Choice(
                options=[
                    "open",
                    "high",
                    "low",
                    "close",
                    "hl2",
                    "hlc3",
                    "ohlc4",
                    "hlcc4",
                    # "vwap"
                ]
            ),
            "slow_source": Choice(
                options=[
                    "open",
                    "high",
                    "low",
                    "close",
                    "hl2",
                    "hlc3",
                    "ohlc4",
                    "hlcc4",
                    # "vwap"
                ]
            ),
            "fast_period": Integer(bounds=(2, 1000)),
            "slow_period": Integer(bounds=(2, 2000)),
            "signal_period": Integer(bounds=(2, 2000)),
            "fast_ma_type": Choice(options=all_ma_options),
            "slow_ma_type": Choice(options=all_ma_options),
            "signal_ma_type": Choice(options=no_vol_ma_options)
        }
        super().__init__(*args, vars=macd_variables, n_obj=1, **kwargs)

    def _evaluate(self, X, out, *args, **kwargs):
        global ACTIONS, WEIGHTS
        macd, macd_signal = custom_macd(
            ohlcv=None,
            fast_source=X["fast_source"],
            slow_source=X["slow_source"],
            fast_ma_type=X["fast_ma_type"],
            fast_period=X["fast_period"],
            slow_ma_type=X["slow_ma_type"],
            slow_period=X["slow_period"],
            signal_ma_type=X["signal_ma_type"],
            signal_period=X["signal_period"],
        )
        try:
            # Use mapping to select the function based on signals_source
            func = self.signal_func_mapping[X["signal_type"]]
        except KeyError:
            raise ValueError(
                "Unknown signals source, available {lines_cross_with_zero, lines_cross, "
                "lines_approaching_cross_with_zero, lines_approaching_cross, "
                "signal_line_zero_cross, MACD_line_zero_cross, histogram_reversal}"
            )

        signals = array(func(macd, macd_signal))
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


def get_macd_signals(params, ohlcv_np):
    macd, macd_signal = custom_macd(
                ohlcv_np,
                fast_source=params["fast_source"],
                slow_source=params["slow_source"],
                fast_ma_type=params["fast_ma_type"],
                fast_period=params["fast_period"],
                slow_ma_type=params["slow_ma_type"],
                slow_period=params["slow_period"],
                signal_ma_type=params["signal_ma_type"],
                signal_period=params["signal_period"],
            )
    signal_func_mapping = {
        "lines_cross_with_zero": MACD_lines_cross_with_zero,
        "lines_cross": MACD_lines_cross,
        "lines_approaching_cross_with_zero": MACD_lines_approaching_cross_with_zero,
        "lines_approaching_cross": MACD_lines_approaching_cross,
        "signal_line_zero_cross": MACD_signal_line_zero_cross,
        "MACD_line_zero_cross": MACD_line_zero_cross,
        "histogram_reversal": MACD_histogram_reversal,
    }
    return array(signal_func_mapping[params["signal_type"]](macd, macd_signal))


def macd_initializer(ohlcv, actions, weights):
    global OHLCV_BYTES, OHLCV_SHAPE
    global ACTIONS, WEIGHTS

    ACTIONS, WEIGHTS = actions, weights
    OHLCV_BYTES = ohlcv.tobytes()
    OHLCV_SHAPE = ohlcv.shape

    
@lru_cache(maxsize=96)
def get_ma_from_source_cache(ma_type: int, ma_period: int, source: str):
    global OHLCV_BYTES, OHLCV_SHAPE
    if OHLCV_BYTES is None or OHLCV_SHAPE is None:
        raise ValueError("Global OHLCV data not initialized!")
    ohlcv_array = frombuffer(OHLCV_BYTES).reshape(OHLCV_SHAPE)
    return get_ma_from_source(ohlcv_array, ma_type, ma_period, source)


def custom_macd(
        ohlcv,
        fast_source,
        slow_source,
        fast_period,
        slow_period,
        signal_period,
        fast_ma_type,
        slow_ma_type,
        signal_ma_type,
):
    if ohlcv is None:
        global OHLCV_BYTES, OHLCV_SHAPE
        if OHLCV_BYTES is None or OHLCV_SHAPE is None:
            raise ValueError(
                "custom_MACD: ohlcv=None i niezainicjalizowane globale. "
                "Upewnij się, że macd_initializer został wywołany w workerze."
            )
        macd = get_ma_from_source_cache(fast_ma_type, fast_period, fast_source) - get_ma_from_source_cache(slow_ma_type, slow_period, slow_source)
        return macd, get_1d_ma(macd, signal_ma_type, signal_period)
    else:
        macd = get_ma_from_source(ohlcv, fast_ma_type, fast_period, fast_source) - get_ma_from_source(ohlcv, slow_ma_type, slow_period, slow_source)
        return macd, get_1d_ma(macd, signal_ma_type, signal_period)
    