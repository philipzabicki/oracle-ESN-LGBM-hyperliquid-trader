from numpy import count_nonzero, array, frombuffer
from scipy.spatial import distance
from talib import AD
from functools import lru_cache
from pymoo.core.variable import Integer, Choice
from pymoo.core.problem import ElementwiseProblem

from .ta_tools import MA_FUNCS, extract_segments_indices, get_1d_ma, ChaikinOscillator_signal

# import os
# def log_mix_metrics(m1, m2, m3):
#     with open(f"data\\fitting_metrics_log{os.getpid()}.csv", "ab", buffering=0) as f:
#         f.write(f"{m1},{m2},{m3}\n".encode("ascii"))

ADL_BYTES = None
ADL_SHAPE = None
ACTIONS = None
WEIGHTS = None
W_MATCH_TARGET  = 0.01674751834746737073658605509366
W_MATCH_NONZERO = 0.27964061404796799547858561735869
W_REV_DIST      = 0.70361186760456463378482832754765

class ChaikinOscillatorFitting(ElementwiseProblem):
    def __init__(self, target_segments, min_match_factor=0.01, mode='match', *args, **kwargs):
        if target_segments is None:
            raise ValueError("ChaikinOscillatorFitting: target_segments cannot be None")

        self.mode = mode
        self.target_segments = target_segments
        self.target_segments_count = self.target_segments.shape[0]
        self.min_match_factor = min_match_factor

        no_vol_ma_options = [k for k in MA_FUNCS.keys() if "VWMA" not in k]
        chaikin_variables = {
            "fast_period": Integer(bounds=(2, 1000)),
            "slow_period": Integer(bounds=(2, 2000)),
            "fast_ma_type": Choice(options=no_vol_ma_options),
            "slow_ma_type": Choice(options=no_vol_ma_options),
        }
        super().__init__(*args, vars=chaikin_variables, n_obj=1, **kwargs)

    def _evaluate(self, X, out, *args, **kwargs):
        global ACTIONS, WEIGHTS
        chaikin_oscillator = custom_chaikin_oscillator(
            ohlcv=None,
            fast_ma_type=X["fast_ma_type"],
            fast_period=X["fast_period"],
            slow_ma_type=X["slow_ma_type"],
            slow_period=X["slow_period"],
        )
        signals = array(ChaikinOscillator_signal(chaikin_oscillator))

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


def get_chaikin_oscillator_signals(params, ohlcv_np):
    chaikin_osc = custom_chaikin_oscillator(
                ohlcv_np,
                fast_ma_type=params["fast_ma_type"],
                fast_period=params["fast_period"],
                slow_ma_type=params["slow_ma_type"],
                slow_period=params["slow_period"],
            )

    return array(ChaikinOscillator_signal(chaikin_osc))


def adl_initializer(ohlcv, actions, weights):
    global ADL_BYTES, ADL_SHAPE
    global ACTIONS, WEIGHTS

    ACTIONS, WEIGHTS = actions, weights
    adl = AD(*ohlcv[:, 1:5].T)
    ADL_BYTES = adl.tobytes()
    ADL_SHAPE = adl.shape


@lru_cache(maxsize=96)
def get_adl_ma_cache(ma_type: int, period: int):
    global ADL_BYTES, ADL_SHAPE
    if ADL_BYTES is None or ADL_SHAPE is None:
        raise ValueError("Global OHLCV data not initialized!")
    adl = frombuffer(ADL_BYTES).reshape(ADL_SHAPE)
    return get_1d_ma(adl, ma_type, period)


def custom_chaikin_oscillator(ohlcv, fast_period, slow_period, fast_ma_type, slow_ma_type):
    if ohlcv is None:
        global ADL_BYTES, ADL_SHAPE
        if ADL_BYTES is None or ADL_SHAPE is None:
            raise ValueError(
                "custom_ChaikinOscillator: ohlcv=None i niezainicjalizowane globale. "
                "Upewnij się, że adl_initializer został wywołany w workerze."
            )
        return get_adl_ma_cache(fast_ma_type, fast_period) - get_adl_ma_cache(slow_ma_type, slow_period)
    else:
        adl = AD(*ohlcv[:, 1:5].T)
        return get_1d_ma(adl, fast_ma_type, fast_period) - get_1d_ma(adl, slow_ma_type, slow_period)

