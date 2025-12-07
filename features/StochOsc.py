from numpy import array, count_nonzero, frombuffer, isin, zeros, concatenate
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
        assert isin(signals, (-1, 0, 1)).all(), "Signals array contains values other than -1, 0 or 1"

        extracted_signals = extract_segments_indices(signals)
        extracted_signals_set = {tuple(seg) for seg in extracted_signals}
        match_count = sum(
            1 for seg in self.target_segments if tuple(seg) in extracted_signals_set
        )
        match_ratio_target = match_count / self.target_segments_count # signals to target ratio
        if self.mode == 'match':
            out["F"] = -match_ratio_target
        elif self.mode == 'match-noise':
            found_segments = count_nonzero(signals)
            if found_segments == 0:
                match_ratio_nonzero = 0.0
            else:
                match_ratio_nonzero = match_count / (found_segments/2) # signals to noise ratio
            out["F"] = -(match_ratio_target + match_ratio_nonzero)
        else:
            raise ValueError(f"Unknown mode: {self.mode}")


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


def get_stochastic_oscillator_features(params, ohlcv_np):
    slowK, slowD = custom_stochastic_oscillator(
        ohlcv_np,
        fastK_period=params["fastK_period"],
        slowK_period=params["slowK_period"],
        slowD_period=params["slowD_period"],
        slowK_ma_type=params["slowK_ma_type"],
        slowD_ma_type=params["slowD_ma_type"],
    )
    signal_type = params["signal_type"]
    base_name = (
        f"stoch_fK{params['fastK_period']}_sK{params['slowK_period']}_sD{params['slowD_period']}_"
        f"maK{params['slowK_ma_type']}_maD{params['slowD_ma_type']}"
    )

    os_thr = float(params["oversold_threshold"])
    ob_thr = float(params["overbought_threshold"])

    slowK_minus_os = slowK - os_thr
    slowK_minus_ob = slowK - ob_thr
    slowD_minus_os = slowD - os_thr
    slowD_minus_ob = slowD - ob_thr

    zK_os = zeros(1, dtype=slowK_minus_os.dtype)
    zK_ob = zeros(1, dtype=slowK_minus_ob.dtype)
    zD_os = zeros(1, dtype=slowD_minus_os.dtype)
    zD_ob = zeros(1, dtype=slowD_minus_ob.dtype)

    slowK_minus_os_prev = concatenate([zK_os, slowK_minus_os[:-1]])
    slowK_minus_ob_prev = concatenate([zK_ob, slowK_minus_ob[:-1]])
    slowD_minus_os_prev = concatenate([zD_os, slowD_minus_os[:-1]])
    slowD_minus_ob_prev = concatenate([zD_ob, slowD_minus_ob[:-1]])

    kd_spread = slowK - slowD
    kd_spread_prev = concatenate([zeros(1, dtype=kd_spread.dtype), kd_spread[:-1]])

    features = {}

    if signal_type in (
        "k_int_cross",
        "k_ext_cross",
        "k_cross_int_os_ext_ob",
        "k_cross_ext_os_int_ob",
    ):
        features[f"{base_name}_slowK_minus_os"] = slowK_minus_os
        features[f"{base_name}_slowK_minus_ob"] = slowK_minus_ob
        features[f"{base_name}_slowK_minus_os_prev"] = slowK_minus_os_prev
        features[f"{base_name}_slowK_minus_ob_prev"] = slowK_minus_ob_prev

    elif signal_type in (
        "d_int_cross",
        "d_ext_cross",
        "d_cross_int_os_ext_ob",
        "d_cross_ext_os_int_ob",
    ):
        features[f"{base_name}_slowD_minus_os"] = slowD_minus_os
        features[f"{base_name}_slowD_minus_ob"] = slowD_minus_ob
        features[f"{base_name}_slowD_minus_os_prev"] = slowD_minus_os_prev
        features[f"{base_name}_slowD_minus_ob_prev"] = slowD_minus_ob_prev

    elif signal_type == "kd_cross":
        features[f"{base_name}_kd_spread"] = kd_spread
        features[f"{base_name}_kd_spread_prev"] = kd_spread_prev

    elif signal_type == "kd_cross_inside":
        features[f"{base_name}_kd_spread"] = kd_spread
        features[f"{base_name}_kd_spread_prev"] = kd_spread_prev
        features[f"{base_name}_slowK_minus_os"] = slowK_minus_os
        features[f"{base_name}_slowK_minus_ob"] = slowK_minus_ob
        features[f"{base_name}_slowD_minus_os"] = slowD_minus_os
        features[f"{base_name}_slowD_minus_ob"] = slowD_minus_ob

    elif signal_type == "kd_cross_outside":
        features[f"{base_name}_kd_spread"] = kd_spread
        features[f"{base_name}_kd_spread_prev"] = kd_spread_prev
        features[f"{base_name}_slowK_minus_os"] = slowK_minus_os
        features[f"{base_name}_slowK_minus_ob"] = slowK_minus_ob
        features[f"{base_name}_slowD_minus_os"] = slowD_minus_os
        features[f"{base_name}_slowD_minus_ob"] = slowD_minus_ob

    else:
        raise ValueError(f"Unknown stochastic signal_type: {signal_type}")

    return features


def stochastic_oscillator_initializer(ohlcv):
    global OHLCV_BYTES, OHLCV_SHAPE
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