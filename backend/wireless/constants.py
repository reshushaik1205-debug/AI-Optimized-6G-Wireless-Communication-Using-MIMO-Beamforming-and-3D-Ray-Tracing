"""Physical constants and unit-conversion helpers for 6G wireless simulation."""

from __future__ import annotations

import math

import numpy as np

# Exact SI physical constants (CODATA 2018)
SPEED_OF_LIGHT_MPS: float = 299_792_458.0
BOLTZMANN_J_PER_K: float = 1.380649e-23
STANDARD_TEMPERATURE_K: float = 290.0
REFERENCE_DISTANCE_M: float = 1.0


def db_to_linear(value_db: float | np.ndarray) -> float | np.ndarray:
    """Convert a power ratio from decibels (dB) to linear scale."""
    if isinstance(value_db, np.ndarray):
        return np.power(10.0, value_db / 10.0)
    if not math.isfinite(float(value_db)):
        raise ValueError("dB value must be finite.")
    return 10.0 ** (float(value_db) / 10.0)


def linear_to_db(value_linear: float | np.ndarray) -> float | np.ndarray:
    """Convert a strictly positive linear power ratio to decibels (dB)."""
    if isinstance(value_linear, np.ndarray):
        if np.any(value_linear <= 0.0) or not np.all(np.isfinite(value_linear)):
            raise ValueError("Linear power ratio array must contain finite positive values.")
        return 10.0 * np.log10(value_linear)
    val = float(value_linear)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"Linear power ratio must be finite and > 0, got {value_linear}.")
    return 10.0 * math.log10(val)


def dbm_to_watts(power_dbm: float | np.ndarray) -> float | np.ndarray:
    """Convert power from dBm to Watts."""
    if isinstance(power_dbm, np.ndarray):
        if not np.all(np.isfinite(power_dbm)):
            raise ValueError("Power in dBm must be finite.")
        return np.power(10.0, (power_dbm - 30.0) / 10.0)
    val = float(power_dbm)
    if not math.isfinite(val):
        raise ValueError(f"Power in dBm must be finite, got {power_dbm}.")
    return 10.0 ** ((val - 30.0) / 10.0)


def watts_to_dbm(power_watts: float | np.ndarray) -> float | np.ndarray:
    """Convert strictly positive power from Watts to dBm."""
    if isinstance(power_watts, np.ndarray):
        if np.any(power_watts <= 0.0) or not np.all(np.isfinite(power_watts)):
            raise ValueError("Power in Watts must contain finite positive values.")
        return 10.0 * np.log10(power_watts) + 30.0
    val = float(power_watts)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"Power in Watts must be finite and > 0, got {power_watts}.")
    return 10.0 * math.log10(val) + 30.0
