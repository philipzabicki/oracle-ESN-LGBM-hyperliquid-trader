from numpy import count_nonzero, array, frombuffer, isin, asarray, concatenate, zeros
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
        chaikin_oscillator = custom_chaikin_oscillator(
            ohlcv=None,
            fast_ma_type=X["fast_ma_type"],
            fast_period=X["fast_period"],
            slow_ma_type=X["slow_ma_type"],
            slow_period=X["slow_period"],
        )
        signals = array(ChaikinOscillator_signal(chaikin_oscillator))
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


def get_chaikin_oscillator_signals(params, ohlcv_np):
    chaikin_osc = custom_chaikin_oscillator(
                ohlcv_np,
                fast_ma_type=params["fast_ma_type"],
                fast_period=params["fast_period"],
                slow_ma_type=params["slow_ma_type"],
                slow_period=params["slow_period"],
            )

    return array(ChaikinOscillator_signal(chaikin_osc))


def get_chaikin_oscillator_features(params, ohlcv_np):
    chaikin_osc = asarray(custom_chaikin_oscillator(
        ohlcv_np,
        fast_period=params["fast_period"],
        slow_period=params["slow_period"],
        fast_ma_type=params["fast_ma_type"],
        slow_ma_type=params["slow_ma_type"],
    ))
    base_name = (
        f"chosc_f{params['fast_period']}_s{params['slow_period']}_"
        f"maF{params['fast_ma_type']}_maS{params['slow_ma_type']}"
    )
    prev = concatenate(
        [zeros(1, dtype=chaikin_osc.dtype), chaikin_osc[:-1]]
    )
    return {
        f"{base_name}_chosc_diff": chaikin_osc - prev,
    }


def adl_initializer(ohlcv):
    global ADL_BYTES, ADL_SHAPE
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

