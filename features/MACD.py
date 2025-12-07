from numpy import array, count_nonzero, frombuffer, isin, zeros, concatenate
from functools import lru_cache
from pymoo.core.variable import Integer, Choice
from pymoo.core.problem import ElementwiseProblem

from .ta_tools import MA_FUNCS, extract_segments_indices, get_ma_from_source, get_1d_ma, MACD_lines_cross_with_zero, MACD_lines_cross, MACD_lines_approaching_cross_with_zero, MACD_lines_approaching_cross, MACD_signal_line_zero_cross, MACD_line_zero_cross, MACD_histogram_reversal

OHLCV_BYTES = None
OHLCV_SHAPE = None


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


def get_macd_features(params, ohlcv_np):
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
    signal_type = params["signal_type"]
    base_name = (
        f"macd_f{params['fast_period']}_s{params['slow_period']}_sig{params['signal_period']}_"
        f"srcF{params['fast_source']}_srcS{params['slow_source']}_"
        f"maF{params['fast_ma_type']}_maS{params['slow_ma_type']}_maSig{params['signal_ma_type']}"
    )

    z_macd = zeros(1, dtype=macd.dtype)
    z_sig = zeros(1, dtype=macd_signal.dtype)
    macd_prev = concatenate([z_macd, macd[:-1]])
    signal_prev = concatenate([z_sig, macd_signal[:-1]])

    macd_hist = macd - macd_signal
    z_hist1 = zeros(1, dtype=macd_hist.dtype)
    z_hist2 = zeros(2, dtype=macd_hist.dtype)
    z_hist3 = zeros(3, dtype=macd_hist.dtype)
    macd_hist_prev = concatenate([z_hist1, macd_hist[:-1]])
    macd_hist_lag2 = concatenate([z_hist2, macd_hist[:-2]])
    macd_hist_lag3 = concatenate([z_hist3, macd_hist[:-3]])

    macd_diff = macd - macd_prev
    signal_diff = macd_signal - signal_prev

    features = {}

    if signal_type == "lines_cross_with_zero":
        features[f"{base_name}_macd"] = macd
        features[f"{base_name}_macd_signal"] = macd_signal
        features[f"{base_name}_macd_hist_prev"] = macd_hist_prev

    elif signal_type == "lines_cross":
        features[f"{base_name}_macd_hist"] = macd_hist
        features[f"{base_name}_macd_hist_prev"] = macd_hist_prev

    elif signal_type == "lines_approaching_cross_with_zero":
        features[f"{base_name}_macd"] = macd
        features[f"{base_name}_macd_signal"] = macd_signal
        features[f"{base_name}_macd_diff"] = macd_diff
        features[f"{base_name}_macd_signal_diff"] = signal_diff

    elif signal_type == "lines_approaching_cross":
        features[f"{base_name}_macd_diff"] = macd_diff
        features[f"{base_name}_macd_signal_diff"] = signal_diff

    elif signal_type == "signal_line_zero_cross":
        features[f"{base_name}_macd_signal"] = macd_signal
        features[f"{base_name}_macd_signal_prev"] = signal_prev

    elif signal_type == "MACD_line_zero_cross":
        features[f"{base_name}_macd"] = macd
        features[f"{base_name}_macd_prev"] = macd_prev

    elif signal_type == "histogram_reversal":
        features[f"{base_name}_macd_hist"] = macd_hist
        features[f"{base_name}_macd_hist_lag1"] = macd_hist_prev
        features[f"{base_name}_macd_hist_lag2"] = macd_hist_lag2
        features[f"{base_name}_macd_hist_lag3"] = macd_hist_lag3

    else:
        raise ValueError(f"Unknown MACD signal_type: {signal_type}")

    return features


def macd_initializer(ohlcv):
    global OHLCV_BYTES, OHLCV_SHAPE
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
    