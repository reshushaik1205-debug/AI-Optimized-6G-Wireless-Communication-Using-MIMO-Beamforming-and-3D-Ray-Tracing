"""Baseline 6G wireless propagation and AWGN channel model.

Distinguishes standardized physical formulas (Friis free-space path loss,
thermal noise floor, Shannon-Hartley theorem, QPSK over AWGN) from
illustrative research assumptions (log-distance exponent n > 2 and a
simplified sub-THz molecular absorption trend).

Unit note on FSPL:
    Exact SI Friis FSPL:
        FSPL(dB) = 20*log10(4 * pi * d_m * f_Hz / c)
                 = 20*log10(d_km) + 20*log10(f_MHz) + 20*log10(4 * pi * 1e9 / c)
    With exact c = 299,792,458 m/s, the offset is 32.447783 dB (often written
    in textbooks as 32.44 dB using c = 3e8 m/s; difference < 0.008 dB).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import erfc

from backend.wireless.constants import (
    BOLTZMANN_J_PER_K,
    REFERENCE_DISTANCE_M,
    SPEED_OF_LIGHT_MPS,
    db_to_linear,
    linear_to_db,
    watts_to_dbm,
)


def _validate_positive_scalar(value: float, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive number, got bool ({value}).")
    val = float(value)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be finite and strictly positive (> 0), got {value}.")
    return val


def _validate_positive_input(
    value: float | np.ndarray,
    name: str,
) -> tuple[float | np.ndarray, bool]:
    if isinstance(value, np.ndarray):
        if value.dtype == bool:
            raise ValueError(f"{name} array must be numeric, not boolean.")
        arr = np.asarray(value, dtype=float)
        if arr.size == 0:
            raise ValueError(f"{name} array must not be empty.")
        if not np.all(np.isfinite(arr)) or np.any(arr <= 0.0):
            raise ValueError(f"All values in {name} must be finite and strictly positive (> 0).")
        return arr, True
    return _validate_positive_scalar(value, name), False


def compute_wavelength_m(carrier_frequency_ghz: float | np.ndarray) -> float | np.ndarray:
    """Compute carrier wavelength in meters from frequency in GHz."""
    freq_ghz, is_array = _validate_positive_input(carrier_frequency_ghz, "carrier_frequency_ghz")
    return SPEED_OF_LIGHT_MPS / (freq_ghz * 1e9) if is_array else SPEED_OF_LIGHT_MPS / (float(freq_ghz) * 1e9)


def compute_free_space_path_loss_db(
    distance_m: float | np.ndarray,
    carrier_frequency_ghz: float | np.ndarray,
) -> float | np.ndarray:
    """Compute standardized Friis Free-Space Path Loss (FSPL) in dB.

    Supports scalar or vectorized NumPy inputs for distance (m) and frequency (GHz).
    Formula: FSPL(dB) = 20 * log10(4 * pi * d * f_c / c)
    """
    dist, dist_is_arr = _validate_positive_input(distance_m, "distance_m")
    freq_ghz, freq_is_arr = _validate_positive_input(carrier_frequency_ghz, "carrier_frequency_ghz")
    freq_hz = freq_ghz * 1e9
    ratio = (4.0 * math.pi * dist * freq_hz) / SPEED_OF_LIGHT_MPS
    if dist_is_arr or freq_is_arr:
        return 20.0 * np.log10(ratio)
    return 20.0 * math.log10(float(ratio))


def compute_fspl_km_mhz_db(
    distance_km: float | np.ndarray,
    frequency_mhz: float | np.ndarray,
) -> float | np.ndarray:
    """Compute FSPL in dB from distance in km and frequency in MHz using exact SI c.

    Equivalent to: 20*log10(d_km) + 20*log10(f_MHz) + 20*log10(4*pi*1e9 / c),
    where 20*log10(4*pi*1e9 / c) = 32.447783 dB (textbook rounded constant: 32.44 dB).
    """
    d_km, d_is_arr = _validate_positive_input(distance_km, "distance_km")
    f_mhz, f_is_arr = _validate_positive_input(frequency_mhz, "frequency_mhz")
    offset_db = 20.0 * math.log10((4.0 * math.pi * 1e9) / SPEED_OF_LIGHT_MPS)
    if d_is_arr or f_is_arr:
        return 20.0 * np.log10(d_km) + 20.0 * np.log10(f_mhz) + offset_db
    return 20.0 * math.log10(float(d_km)) + 20.0 * math.log10(float(f_mhz)) + offset_db


def compute_atmospheric_attenuation_db_per_km(
    carrier_frequency_ghz: float | np.ndarray,
) -> float | np.ndarray:
    """Illustrative sub-THz atmospheric absorption coefficient in dB/km.

    NOTE: Simplified smooth research approximation capturing major oxygen and
    water-vapor attenuation regions (60, 118.75, 183.3, 325.1 GHz) plus
    rising sub-THz continuum loss, NOT a full ITU-R P.676 line-by-line model.
    """
    f, is_array = _validate_positive_input(carrier_frequency_ghz, "carrier_frequency_ghz")
    if is_array:
        continuum = 0.02 * np.power(f / 30.0, 1.4)
        o2_60 = 15.0 * np.exp(-0.5 * np.square((f - 60.0) / 3.5))
        o2_118 = 2.0 * np.exp(-0.5 * np.square((f - 118.75) / 2.5))
        h2o_183 = 28.0 * np.exp(-0.5 * np.square((f - 183.3) / 4.5))
        h2o_325 = 35.0 * np.exp(-0.5 * np.square((f - 325.1) / 6.0))
        return continuum + o2_60 + o2_118 + h2o_183 + h2o_325

    f_val = float(f)
    continuum = 0.02 * (f_val / 30.0) ** 1.4
    o2_60 = 15.0 * math.exp(-0.5 * ((f_val - 60.0) / 3.5) ** 2)
    o2_118 = 2.0 * math.exp(-0.5 * ((f_val - 118.75) / 2.5) ** 2)
    h2o_183 = 28.0 * math.exp(-0.5 * ((f_val - 183.3) / 4.5) ** 2)
    h2o_325 = 35.0 * math.exp(-0.5 * ((f_val - 325.1) / 6.0) ** 2)
    return float(continuum + o2_60 + o2_118 + h2o_183 + h2o_325)


def compute_distance_dependent_path_loss_db(
    distance_m: float | np.ndarray,
    carrier_frequency_ghz: float | np.ndarray,
    path_loss_exponent: float = 2.0,
    include_atmospheric_loss: bool = True,
) -> float | np.ndarray:
    """Compute distance-dependent path loss in dB using log-distance + optional atmospheric loss.

    Formula:
        PL(d) = FSPL(d_0=1 m, f_c) + 10 * n * log10(d / d_0) + gamma_atm(f_c) * (d / 1000)

    When n = 2.0 and include_atmospheric_loss = False, this reduces identically to FSPL(d, f_c).
    """
    dist, dist_is_arr = _validate_positive_input(distance_m, "distance_m")
    freq_ghz, freq_is_arr = _validate_positive_input(carrier_frequency_ghz, "carrier_frequency_ghz")
    n = _validate_positive_scalar(path_loss_exponent, "path_loss_exponent")
    if n < 1.5:
        raise ValueError(f"path_loss_exponent must be >= 1.5 for physical propagation, got {n}.")

    pl_ref_db = compute_free_space_path_loss_db(REFERENCE_DISTANCE_M, freq_ghz)
    gamma_db_per_km = (
        compute_atmospheric_attenuation_db_per_km(freq_ghz) if include_atmospheric_loss else 0.0
    )

    if dist_is_arr or freq_is_arr:
        return (
            pl_ref_db
            + 10.0 * n * np.log10(dist / REFERENCE_DISTANCE_M)
            + gamma_db_per_km * (dist / 1000.0)
        )
    return float(
        float(pl_ref_db)
        + 10.0 * n * math.log10(float(dist) / REFERENCE_DISTANCE_M)
        + float(gamma_db_per_km) * (float(dist) / 1000.0)
    )


def compute_thermal_noise_power_watts(
    bandwidth_mhz: float,
    noise_figure_db: float = 0.0,
    temperature_k: float = 290.0,
) -> float:
    """Compute receiver thermal noise power in Watts: N = k_B * T * B * 10^(NF/10)."""
    bw_mhz = _validate_positive_scalar(bandwidth_mhz, "bandwidth_mhz")
    temp_k = _validate_positive_scalar(temperature_k, "temperature_k")
    if isinstance(noise_figure_db, bool):
        raise ValueError("noise_figure_db must be numeric, not boolean.")
    nf_db = float(noise_figure_db)
    if not math.isfinite(nf_db) or nf_db < 0.0:
        raise ValueError(f"noise_figure_db must be finite and >= 0, got {noise_figure_db}.")
    bw_hz = bw_mhz * 1e6
    return BOLTZMANN_J_PER_K * temp_k * bw_hz * float(db_to_linear(nf_db))


def compute_thermal_noise_power_dbm(
    bandwidth_mhz: float,
    noise_figure_db: float = 0.0,
    temperature_k: float = 290.0,
) -> float:
    """Compute receiver thermal noise power in dBm."""
    noise_watts = compute_thermal_noise_power_watts(bandwidth_mhz, noise_figure_db, temperature_k)
    return float(watts_to_dbm(noise_watts))


def compute_channel_gain_db(
    path_loss_db: float | np.ndarray,
    tx_antenna_gain_dbi: float = 0.0,
    rx_antenna_gain_dbi: float = 0.0,
) -> tuple[float | np.ndarray, float | np.ndarray]:
    """Return (propagation_gain_db, effective_channel_gain_db)."""
    gt = float(tx_antenna_gain_dbi)
    gr = float(rx_antenna_gain_dbi)
    if not (math.isfinite(gt) and math.isfinite(gr)):
        raise ValueError("Antenna gains must be finite.")
    if isinstance(path_loss_db, np.ndarray):
        if not np.all(np.isfinite(path_loss_db)):
            raise ValueError("path_loss_db array must contain finite values.")
        return -path_loss_db, gt + gr - path_loss_db
    pl = float(path_loss_db)
    if not math.isfinite(pl):
        raise ValueError("path_loss_db must be finite.")
    return -pl, gt + gr - pl


def compute_received_power_dbm(
    tx_power_dbm: float,
    path_loss_db: float | np.ndarray,
    tx_antenna_gain_dbi: float = 0.0,
    rx_antenna_gain_dbi: float = 0.0,
) -> float | np.ndarray:
    """Compute received signal power in dBm: P_r = P_t + G_t + G_r - PL."""
    pt = float(tx_power_dbm)
    if not math.isfinite(pt):
        raise ValueError("tx_power_dbm must be finite.")
    _, eff_gain_db = compute_channel_gain_db(path_loss_db, tx_antenna_gain_dbi, rx_antenna_gain_dbi)
    return pt + eff_gain_db


def compute_snr_db(
    received_power_dbm: float | np.ndarray,
    noise_power_dbm: float,
) -> float | np.ndarray:
    """Compute Signal-to-Noise Ratio in dB: SNR(dB) = P_r(dBm) - N(dBm)."""
    noise_dbm = float(noise_power_dbm)
    if not math.isfinite(noise_dbm):
        raise ValueError("noise_power_dbm must be finite.")
    if isinstance(received_power_dbm, np.ndarray):
        if not np.all(np.isfinite(received_power_dbm)):
            raise ValueError("received_power_dbm array must be finite.")
        return received_power_dbm - noise_dbm
    pr = float(received_power_dbm)
    if not math.isfinite(pr):
        raise ValueError("received_power_dbm must be finite.")
    return pr - noise_dbm


def compute_spectral_efficiency_bps_hz(snr_linear: float | np.ndarray) -> float | np.ndarray:
    """Compute theoretical Shannon spectral efficiency: SE = log2(1 + SNR_linear) in bits/s/Hz.

    Uses log1p(x) / ln(2) to preserve floating-point precision at low SNR.
    """
    ln2 = math.log(2.0)
    if isinstance(snr_linear, np.ndarray):
        arr = np.asarray(snr_linear, dtype=float)
        if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
            raise ValueError("snr_linear array must contain finite non-negative values.")
        return np.log1p(arr) / ln2
    val = float(snr_linear)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"snr_linear must be finite and >= 0, got {snr_linear}.")
    return math.log1p(val) / ln2


def compute_shannon_capacity_bps(
    bandwidth_mhz: float,
    snr_linear: float | np.ndarray,
) -> float | np.ndarray:
    """Compute theoretical Shannon-Hartley channel capacity: C = B * log2(1 + SNR_linear) in bps."""
    bw_mhz = _validate_positive_scalar(bandwidth_mhz, "bandwidth_mhz")
    bw_hz = bw_mhz * 1e6
    eta = compute_spectral_efficiency_bps_hz(snr_linear)
    return bw_hz * eta


def simulate_awgn_transmission(
    tx_power_watts: float,
    effective_channel_gain_linear: float,
    noise_power_watts: float,
    num_symbols: int = 4000,
    seed: int = 42,
) -> dict[str, float]:
    """Simulate complex baseband QPSK transmission over a flat AWGN wireless channel.

    Transmits unit-energy QPSK symbols scaled by sqrt(P_t) * h, adds calibrated
    circularly symmetric complex Gaussian noise CN(0, N_0), performs coherent
    matched-filter detection, and measures empirical Rx power, SNR, and BER.
    """
    pt_w = _validate_positive_scalar(tx_power_watts, "tx_power_watts")
    gain_lin = _validate_positive_scalar(effective_channel_gain_linear, "effective_channel_gain_linear")
    n_w = _validate_positive_scalar(noise_power_watts, "noise_power_watts")
    if num_symbols <= 0:
        raise ValueError(f"num_symbols must be > 0, got {num_symbols}.")

    rng = np.random.default_rng(seed)
    tx_bits = rng.integers(0, 2, size=(num_symbols, 2))
    # Gray-mapped unit-energy QPSK constellation
    i_comp = 1.0 - 2.0 * tx_bits[:, 0]
    q_comp = 1.0 - 2.0 * tx_bits[:, 1]
    tx_symbols = (i_comp + 1j * q_comp) / math.sqrt(2.0)

    random_phase = rng.uniform(0.0, 2.0 * math.pi)
    channel_coeff = math.sqrt(gain_lin) * np.exp(1j * random_phase)
    rx_clean = math.sqrt(pt_w) * channel_coeff * tx_symbols

    noise_std_per_dim = math.sqrt(n_w / 2.0)
    awgn = rng.normal(0.0, noise_std_per_dim, size=num_symbols) + 1j * rng.normal(
        0.0, noise_std_per_dim, size=num_symbols
    )
    rx_noisy = rx_clean + awgn

    # Coherent equalization and hard decision
    rx_eq = rx_noisy / (math.sqrt(pt_w) * channel_coeff)
    rx_bits_i = (np.real(rx_eq) < 0.0).astype(int)
    rx_bits_q = (np.imag(rx_eq) < 0.0).astype(int)
    rx_bits = np.column_stack((rx_bits_i, rx_bits_q))

    bit_errors = int(np.sum(tx_bits != rx_bits))
    empirical_ber = bit_errors / (2.0 * num_symbols)

    empirical_rx_power_w = float(np.mean(np.abs(rx_clean) ** 2))
    empirical_noise_w = float(np.mean(np.abs(awgn) ** 2))
    empirical_snr_lin = empirical_rx_power_w / empirical_noise_w

    theoretical_snr_lin = (pt_w * gain_lin) / n_w
    # For unit-energy Gray QPSK with Es/N0 = SNR_linear, Eb/N0 = SNR_linear / 2 -> BER = Q(sqrt(SNR_linear))
    theoretical_qpsk_ber = float(0.5 * erfc(math.sqrt(theoretical_snr_lin / 2.0)))

    return {
        "empirical_rx_power_dbm": float(watts_to_dbm(empirical_rx_power_w)),
        "empirical_noise_power_dbm": float(watts_to_dbm(empirical_noise_w)),
        "empirical_snr_db": float(linear_to_db(empirical_snr_lin)),
        "empirical_qpsk_ber": float(empirical_ber),
        "theoretical_qpsk_ber": theoretical_qpsk_ber,
        "num_symbols": float(num_symbols),
    }
