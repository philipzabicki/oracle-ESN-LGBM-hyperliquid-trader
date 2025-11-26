from numpy import array, count_nonzero, frombuffer
from scipy.spatial import distance
from functools import lru_cache
from talib import STOCHF
from pymoo.core.variable import Integer, Real, Choice
from pymoo.core.problem import ElementwiseProblem

from .ta_tools import MA_FUNCS, extract_segments_indices, get_1d_ma, k_int_cross, k_ext_cross, d_int_cross, d_ext_cross, k_cross_int_os_ext_ob, k_cross_ext_os_int_ob, d_cross_int_os_ext_ob, d_cross_ext_os_int_ob, kd_cross, kd_cross_inside, kd_cross_outside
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

class StochasticOscillatorFitting(ElementwiseProblem):
    def __init__(self, target_segments, min_match_factor=0.01, mode='match', *args, **kwargs):
        if target_segments is None:
            raise ValueError("ADXFitting: target_segments cannot be None")

        self.mode = mode
        self.target_segments = target_segments
        self.target_segments_count = self.target_segments.shape[0]
        self.min_match_factor = min_match_factor

        self.signal_func_mapping = {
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
        no_vol_ma_options = [k for k in MA_FUNCS.keys() if "VWMA" not in k]
        stoch_variables = {
            "signal_type": Choice(
                options=[
                    "k_int_cross",
                    "k_ext_cross",
                    "d_int_cross",
                    "d_ext_cross",
                    "k_cross_int_os_ext_ob",
                    "k_cross_ext_os_int_ob",
                    "d_cross_int_os_ext_ob",
                    "d_cross_ext_os_int_ob",
                    "kd_cross",
                    "kd_cross_inside",
                    "kd_cross_outside",
                ]
            ),
            "fastK_period": Integer(bounds=(2, 1000)),
            "slowK_period": Integer(bounds=(1, 2000)),
            "slowD_period": Integer(bounds=(2, 2000)),
            "slowK_ma_type": Choice(options=no_vol_ma_options),
            "slowD_ma_type": Choice(options=no_vol_ma_options),
            "oversold_threshold": Real(bounds=(0.0, 50.0)),
            "overbought_threshold": Real(bounds=(50.0, 100.0)),
        }
        super().__init__(*args, vars=stoch_variables, n_obj=1, **kwargs)

    def _evaluate(self, X, out, *args, **kwargs):
        global ACTIONS, WEIGHTS
        slowK, slowD = custom_stochastic_oscillator(
            ohlcv=None,
            fastK_period=X["fastK_period"],
            slowK_period=X["slowK_period"],
            slowD_period=X["slowD_period"],
            slowK_ma_type=X["slowK_ma_type"],
            slowD_ma_type=X["slowD_ma_type"],
        )
        signal_type = X["signal_type"]
        if signal_type not in self.signal_func_mapping:
            raise ValueError(
                "Unknown signal type. Available options: "
                + ", ".join(self.signal_func_mapping.keys())
            )
        func = self.signal_func_mapping[signal_type]

        signals = array(
            func(
                k_line=slowK,
                d_line=slowD,
                oversold_threshold=X["oversold_threshold"],
                overbought_threshold=X["overbought_threshold"],
            )
        )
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


def get_stochastic_oscillator_signals(params, ohlcv_np):
    slowK, slowD = custom_stochastic_oscillator(
                ohlcv_np,
                fastK_period=params["fastK_period"],
                slowK_period=params["slowK_period"],
                slowD_period=params["slowD_period"],
                slowK_ma_type=params["slowK_ma_type"],
                slowD_ma_type=params["slowD_ma_type"],
            )
    signal_func_mapping = {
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
    return array(signal_func_mapping[params["signal_type"]](k_line=slowK,
                      d_line=slowD,
                      oversold_threshold=params["oversold_threshold"],
                      overbought_threshold=params["overbought_threshold"]))


def stochastic_oscillator_initializer(ohlcv, actions, weights):
    global OHLCV_BYTES, OHLCV_SHAPE
    global ACTIONS, WEIGHTS
    ACTIONS, WEIGHTS = actions, weights
    OHLCV_BYTES = ohlcv.tobytes()
    OHLCV_SHAPE = ohlcv.shape


@lru_cache(maxsize=96)
def sochf_cache(fastk_period: int):
    global OHLCV_BYTES, OHLCV_SHAPE
    if OHLCV_BYTES is None or OHLCV_SHAPE is None:
        raise ValueError("Global OHLCV data not initialized!")
    ohlcv_array = frombuffer(OHLCV_BYTES).reshape(OHLCV_SHAPE)
    fastK, _ = STOCHF(
        *ohlcv_array[:, 1:4].T,
        fastk_period=fastk_period,
        fastd_period=1,
        fastd_matype=0,
    )
    return fastK


def custom_stochastic_oscillator(ohlcv, fastK_period, slowK_period, slowD_period, slowK_ma_type, slowD_ma_type):
    if ohlcv is None:
        global OHLCV_BYTES, OHLCV_SHAPE
        if (OHLCV_BYTES is None or OHLCV_SHAPE is None):
            raise ValueError(
                "custom_stochastic_oscillator: ohlcv=None i niezainicjalizowane globale. "
                "Upewnij się, że stochastic_oscillator_initializer został wywołany w workerze."
            )
        fastK = sochf_cache(fastK_period)
        slowK = (
            fastK
            if slowK_period == 1
            else get_1d_ma(fastK, slowK_ma_type, slowK_period)
        )
        return slowK, get_1d_ma(slowK, slowD_ma_type, slowD_period)
    else:
        fastK, _ = STOCHF(
            *ohlcv[:, 1:4].T, fastk_period=fastK_period, fastd_period=1, fastd_matype=0
        )
        slowK = (
            fastK
            if slowK_period == 1
            else get_1d_ma(fastK, slowK_ma_type, slowK_period)
        )
        return slowK, get_1d_ma(slowK, slowD_ma_type, slowD_period)