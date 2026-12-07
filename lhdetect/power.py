"""Heating power and smoothing helpers on the common 1 kHz grid."""

import numpy as np
import pandas as pd

from .config import ECRH_ABS


def causal_mean(x, n):
    """Trailing (causal) moving average over n samples, NaN-tolerant."""
    return pd.Series(x).rolling(n, min_periods=max(2, n // 4)).mean().to_numpy()


def centred_mean(x, n):
    return pd.Series(x).rolling(n, center=True, min_periods=max(2, n // 4)).mean().to_numpy()


def heating_power(d):
    """Absorbed ECRH plus ohmic power (MW)."""
    pec = np.nan_to_num(d["sum_inject_PECRH"].astype(np.float64)) * 1e-6
    poh = np.nan_to_num(d["sum_OHM"].astype(np.float64)) * 1e-6
    return ECRH_ABS * pec + centred_mean(poh, 51)
