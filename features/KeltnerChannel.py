from numpy import where, count_nonzero, frombuffer, nan_to_num, isin

from functools import lru_cache
from talib import TRANGE
from pymoo.core.variable import Integer, Real, Choice
from pymoo.core.problem import ElementwiseProblem

from .ta_tools import MA_FUNCS, extract_segments_indices, keltner_channel_signal, get_ma_from_source, get_1d_ma

OHLCV_BYTES = None
OHLCV_SHAPE = None
TRANGE_BYTES = None
TRANGE_SHAPE = None


class KeltnerChannelFitting(ElementwiseProblem):
    def __init__(self, target_segments, min_match_factor=0.01, mode='match', *args, **kwargs):
        if target_segments is None:
            raise ValueError("KeltnerChannelFitting: target_segments cannot be None")

        self.mode = mode
        self.target_segments = target_segments
        self.target_segments_count = self.target_segments.shape[0]
        self.min_match_factor = min_match_factor

        all_ma_options = list(MA_FUNCS.keys())
        no_vol_ma_options = [k for k in MA_FUNCS.keys() if "VWMA" not in k]
        bands_variables = {
            "ma_type": Choice(options=all_ma_options),
            "atr_ma_type": Choice(options=no_vol_ma_options),
            "ma_period": Integer(bounds=(2, 2000)),
            "atr_period": Integer(bounds=(2, 2000)),
            "atr_multi": Real(bounds=(0.001, 15.000)),
            "source": Choice(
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
        }
        super().__init__(*args, vars=bands_variables, n_obj=1, **kwargs)

    def _evaluate(self, X, out, *args, **kwargs):
        raw_signals = custom_keltner_channel(
            ohlcv=None,
            ma_type=X["ma_type"],
            ma_period=X["ma_period"],
            atr_ma_type=X["atr_ma_type"],
            atr_period=X["atr_period"],
            atr_multi=X["atr_multi"],
            source=X["source"],
        )
        signals = where(raw_signals >= 1, 1, where(raw_signals <= -1, -1, 0))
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


def get_keltner_channel_signals(params, ohlcv_np):
    signals = custom_keltner_channel(
                ohlcv=ohlcv_np,
                ma_type=params["ma_type"],
                ma_period=params["ma_period"],
                atr_ma_type=params["atr_ma_type"],
                atr_period=params["atr_period"],
                atr_multi=params["atr_multi"],
                source=params["source"],
            )
    return where(signals >= 1, 1, where(signals <= -1, -1, 0))


def get_keltner_channel_features(params, ohlcv_np):
    kc_z = custom_keltner_channel(
        ohlcv=ohlcv_np,
        ma_type=params["ma_type"],
        ma_period=params["ma_period"],
        atr_ma_type=params["atr_ma_type"],
        atr_period=params["atr_period"],
        atr_multi=params["atr_multi"],
        source=params["source"],
    )
    base_name = (
        f"kc_ma{params['ma_type']}{params['ma_period']}_"
        f"atr{params['atr_ma_type']}{params['atr_period']}_"
        f"mul{params['atr_multi']}_src{params['source']}"
    )
    return {
        f"{base_name}_kc_z": kc_z,
    }


def keltner_channel_initializer(ohlcv):
    global TRANGE_BYTES, TRANGE_SHAPE, OHLCV_BYTES, OHLCV_SHAPE
    # Precompute the bytes representation and shape of the constant array.
    true_range = TRANGE(*ohlcv[:, 1:4].T)
    TRANGE_BYTES = true_range.tobytes()
    TRANGE_SHAPE = true_range.shape
    OHLCV_BYTES = ohlcv.tobytes()
    OHLCV_SHAPE = ohlcv.shape


@lru_cache(maxsize=48)
def get_ma_from_source_cache(ma_type: int, ma_period: int, source: str):
    global OHLCV_BYTES, OHLCV_SHAPE
    if OHLCV_BYTES is None or OHLCV_SHAPE is None:
        raise ValueError("Global OHLCV data not initialized!")
    ohlcv_array = frombuffer(OHLCV_BYTES).reshape(OHLCV_SHAPE)
    return nan_to_num(get_ma_from_source(ohlcv_array, ma_type, ma_period, source), nan=0.0, posinf=0.0, neginf=0.0)


@lru_cache(maxsize=48)
def custom_atr_cache(atr_ma_type: int, atr_period: int):
    global TRANGE_BYTES, TRANGE_SHAPE
    if TRANGE_BYTES is None or TRANGE_SHAPE is None:
        raise ValueError("Global True Range data not initialized!")
    true_range = frombuffer(TRANGE_BYTES).reshape(TRANGE_SHAPE)
    return nan_to_num(get_1d_ma(true_range, atr_ma_type, atr_period), nan=0.0, posinf=0.0, neginf=0.0)


def custom_keltner_channel(
        ohlcv,
        ma_type,
        ma_period,
        atr_ma_type,
        atr_period,
        atr_multi,
        source,
):
    if ohlcv is None:
        global OHLCV_BYTES, OHLCV_SHAPE
        global TRANGE_BYTES, TRANGE_SHAPE
        if OHLCV_BYTES is None or OHLCV_SHAPE is None or TRANGE_BYTES is None or TRANGE_SHAPE is None:
            raise ValueError(
                "custom_keltner_channel: ohlcv=None i niezainicjalizowane globale. "
                "Upewnij się, że keltner_channel_initializer został wywołany w workerze."
            )
        return keltner_channel_signal(
            np_close=frombuffer(OHLCV_BYTES).reshape(OHLCV_SHAPE)[:, 3],
            np_xMA=get_ma_from_source_cache(ma_type, ma_period, source),
            np_ATR=custom_atr_cache(atr_ma_type, atr_period),
            atr_multi=atr_multi,
        )
    else:
        return keltner_channel_signal(np_close=ohlcv[:, 3],
                                      np_xMA=get_ma_from_source(ohlcv, ma_type, ma_period, source),
                                      np_ATR=get_1d_ma(TRANGE(*ohlcv[:, 1:4].T), atr_ma_type, atr_period), 
                                      atr_multi=atr_multi)