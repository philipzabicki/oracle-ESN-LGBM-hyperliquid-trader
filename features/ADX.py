from numpy import count_nonzero, roll, where, divide, maximum, clip, zeros_like, array, frombuffer, isin, concatenate, zeros
from talib import TRANGE
from functools import lru_cache
from pymoo.core.variable import Real, Integer, Choice
from pymoo.core.problem import ElementwiseProblem

from .ta_tools import MA_FUNCS, extract_segments_indices, get_1d_ma, ADX_trend_signal, ADX_DIs_cross_above_threshold, ADX_DIs_approaching_cross_above_threshold
        
TRANGE_BYTES = None
TRANGE_SHAPE = None
UP_MOVE_BYTES = None
UP_MOVE_SHAPE = None
DOWN_MOVE_BYTES = None
DOWN_MOVE_SHAPE = None

class ADXFitting(ElementwiseProblem):
    def __init__(self, target_segments, min_match_factor=0.01, mode='match', *args, **kwargs):
        if target_segments is None:
            raise ValueError("ADXFitting: target_segments cannot be None")

        self.mode = mode
        self.target_segments = target_segments
        self.target_segments_count = self.target_segments.shape[0]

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


def get_adx_features(params, ohlcv_np):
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

    base_name = f"adx_atr{params['atr_period']}_pDM{params['posDM_period']}_nDM{params['negDM_period']}_adx{params['adx_period']}_maATR{params['ma_type_atr']}_mapDM{params['ma_type_posDM']}_manDM{params['ma_type_negDM']}_maADX{params['ma_type_adx']}"
    threshold = params["adx_threshold"]
    signal_type = params["signal_type"]

    features = {}
    if signal_type == "ADX_trend_signal":
        features[f"{base_name}_adx_minus_thr"] = adx - threshold
        features[f"{base_name}_di_spread"] = plus_DI - minus_DI
    elif signal_type == "ADX_DIs_cross_above_threshold":
        adx_minus_thr = adx - threshold
        di_spread = plus_DI - minus_DI
        di_spread_prev = concatenate(
            [zeros(1, dtype=di_spread.dtype), di_spread[:-1]]
        )
        features[f"{base_name}_adx_minus_thr"] = adx_minus_thr
        features[f"{base_name}_di_spread"] = di_spread
        features[f"{base_name}_di_spread_prev"] = di_spread_prev
    elif signal_type == "ADX_DIs_approaching_cross_above_threshold":
        adx_minus_thr = adx - threshold
        di_spread = plus_DI - minus_DI
        delta_plus = concatenate(
            [zeros(1, dtype=plus_DI.dtype), plus_DI[1:] - plus_DI[:-1]]
        )
        delta_minus = concatenate(
            [zeros(1, dtype=minus_DI.dtype), minus_DI[1:] - minus_DI[:-1]]
        )
        features[f"{base_name}_adx_minus_thr"] = adx_minus_thr
        features[f"{base_name}_delta_plus_di"] = delta_plus
        features[f"{base_name}_delta_minus_di"] = delta_minus
        features[f"{base_name}_di_spread"] = di_spread
    else:
        raise ValueError(f"Unknown ADX signal_type: {signal_type}")

    return features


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


def adx_initializer(ohlcv):
    global TRANGE_BYTES, TRANGE_SHAPE
    global UP_MOVE_BYTES, UP_MOVE_SHAPE
    global DOWN_MOVE_BYTES, DOWN_MOVE_SHAPE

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