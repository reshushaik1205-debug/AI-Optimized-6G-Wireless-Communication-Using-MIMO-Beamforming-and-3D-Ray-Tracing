"""Comprehensive unit tests for Phase 1 wireless formulas, unit conversions, and edge cases."""

from __future__ import annotations

import math

import numpy as np
import pytest

from backend.wireless.channel_model import (
    compute_atmospheric_attenuation_db_per_km,
    compute_channel_gain_db,
    compute_distance_dependent_path_loss_db,
    compute_free_space_path_loss_db,
    compute_fspl_km_mhz_db,
    compute_received_power_dbm,
    compute_shannon_capacity_bps,
    compute_snr_db,
    compute_spectral_efficiency_bps_hz,
    compute_thermal_noise_power_dbm,
    compute_thermal_noise_power_watts,
    compute_wavelength_m,
    simulate_awgn_transmission,
)
from backend.wireless.constants import (
    BOLTZMANN_J_PER_K,
    SPEED_OF_LIGHT_MPS,
    db_to_linear,
    dbm_to_watts,
    linear_to_db,
    watts_to_dbm,
)


def test_unit_conversion_roundtrips_scalar_and_array() -> None:
    """Verify dB/linear and dBm/Watt roundtrips for scalars and NumPy arrays."""
    for val_db in (-30.0, 0.0, 10.0, 23.5):
        assert math.isclose(linear_to_db(db_to_linear(val_db)), val_db, abs_tol=1e-12)
    for p_dbm in (-100.0, 0.0, 23.0, 43.0):
        assert math.isclose(watts_to_dbm(dbm_to_watts(p_dbm)), p_dbm, abs_tol=1e-12)

    arr_db = np.array([-20.0, 0.0, 15.0, 30.0])
    assert np.allclose(linear_to_db(db_to_linear(arr_db)), arr_db, atol=1e-12)
    assert np.allclose(watts_to_dbm(dbm_to_watts(arr_db)), arr_db, atol=1e-12)


def test_fspl_matches_textbook_km_mhz_formula() -> None:
    """Verify FSPL(dB) matches 20*log10(d_km) + 20*log10(f_MHz) + 32.44 within c rounding."""
    cases = [
        (0.05, 140_000.0),   # 50 m, 140 GHz
        (1.0, 1_000.0),      # 1 km, 1 GHz
        (10.0, 28_000.0),    # 10 km, 28 GHz
        (0.001, 2_400.0),    # 1 m, 2.4 GHz
    ]
    for d_km, f_mhz in cases:
        fspl_si = compute_free_space_path_loss_db(d_km * 1000.0, f_mhz / 1000.0)
        fspl_km_mhz = compute_fspl_km_mhz_db(d_km, f_mhz)
        fspl_textbook_3244 = 20.0 * math.log10(d_km) + 20.0 * math.log10(f_mhz) + 32.44
        assert math.isclose(fspl_si, fspl_km_mhz, abs_tol=1e-12)
        # Difference between exact SI c=299,792,458 and textbook c=3e8 rounded 32.44 is < 0.008 dB
        assert math.isclose(fspl_si, fspl_textbook_3244, abs_tol=0.01)


def test_wavelength_and_extreme_distance_fspl() -> None:
    """Verify wavelength and FSPL behavior at extreme short and long distances."""
    assert math.isclose(compute_wavelength_m(3.0), SPEED_OF_LIGHT_MPS / 3e9, rel_tol=1e-12)

    # Vectorized frequency wavelength check
    freqs = np.array([28.0, 140.0, 280.0])
    wls = compute_wavelength_m(freqs)
    assert np.allclose(wls * freqs * 1e9, SPEED_OF_LIGHT_MPS, rtol=1e-12)

    # Extreme distance values (0.5 m to 50,000 m at 140 GHz)
    d_extreme = np.array([0.5, 1.0, 100.0, 10_000.0, 50_000.0])
    fspl_extreme = compute_free_space_path_loss_db(d_extreme, 140.0)
    assert np.all(np.isfinite(fspl_extreme))
    assert np.all(np.diff(fspl_extreme) > 0.0)
    # 10x distance -> +20 dB FSPL
    assert math.isclose(fspl_extreme[3] - fspl_extreme[2], 40.0, abs_tol=1e-9)


def test_frequency_changes_and_atmospheric_peaks() -> None:
    """Verify FSPL rises +6.02 dB per frequency octave and atmospheric peaks occur at 60/183 GHz."""
    f_low = compute_free_space_path_loss_db(50.0, 30.0)
    f_double = compute_free_space_path_loss_db(50.0, 60.0)
    assert math.isclose(f_double - f_low, 20.0 * math.log10(2.0), abs_tol=1e-9)

    atm = compute_atmospheric_attenuation_db_per_km(np.array([28.0, 60.0, 100.0, 183.3]))
    assert atm[1] > atm[0]  # 60 GHz oxygen absorption peak > 28 GHz
    assert atm[3] > atm[2]  # 183.3 GHz water-vapor peak > 100 GHz


def test_distance_dependent_path_loss_reduces_to_fspl_when_n2_no_atm() -> None:
    """When n=2.0 and atmospheric loss is disabled, total PL must equal FSPL."""
    distances = np.array([1.0, 10.0, 50.0, 250.0])
    fspl = compute_free_space_path_loss_db(distances, 28.0)
    pl = compute_distance_dependent_path_loss_db(
        distances, 28.0, path_loss_exponent=2.0, include_atmospheric_loss=False
    )
    assert np.allclose(pl, fspl, atol=1e-12)


def test_received_power_and_channel_gain() -> None:
    """Verify Friis received power P_r = P_t + G_t + G_r - PL."""
    pl_db = 105.5
    prop_gain_db, eff_gain_db = compute_channel_gain_db(
        pl_db, tx_antenna_gain_dbi=12.0, rx_antenna_gain_dbi=8.0
    )
    assert math.isclose(prop_gain_db, -105.5, abs_tol=1e-12)
    assert math.isclose(eff_gain_db, -85.5, abs_tol=1e-12)

    rx_power_dbm = compute_received_power_dbm(
        tx_power_dbm=20.0,
        path_loss_db=pl_db,
        tx_antenna_gain_dbi=12.0,
        rx_antenna_gain_dbi=8.0,
    )
    assert math.isclose(rx_power_dbm, 20.0 + 12.0 + 8.0 - 105.5, abs_tol=1e-12)


def test_thermal_noise_bandwidth_scaling_and_snr() -> None:
    """Verify thermal noise floor, +3.01 dB per bandwidth doubling, and SNR."""
    n1 = compute_thermal_noise_power_dbm(100.0, noise_figure_db=6.0, temperature_k=290.0)
    n2 = compute_thermal_noise_power_dbm(200.0, noise_figure_db=6.0, temperature_k=290.0)
    assert math.isclose(n2 - n1, 10.0 * math.log10(2.0), abs_tol=1e-9)

    expected_w = BOLTZMANN_J_PER_K * 290.0 * 100e6 * (10.0 ** 0.6)
    assert math.isclose(compute_thermal_noise_power_watts(100.0, 6.0, 290.0), expected_w, rel_tol=1e-12)
    assert math.isclose(compute_snr_db(-65.0, n1), -65.0 - n1, abs_tol=1e-12)


def test_shannon_capacity_and_boundary_snr_precision() -> None:
    """Verify Shannon capacity, spectral efficiency, and numerical precision at boundary SNRs."""
    # Zero linear SNR -> zero capacity and spectral efficiency
    assert compute_spectral_efficiency_bps_hz(0.0) == 0.0
    assert compute_shannon_capacity_bps(1000.0, 0.0) == 0.0

    # Extreme low SNR (-100 dB -> 1e-10 linear): log1p keeps precision (~1.4427e-10 bps/Hz)
    se_tiny = compute_spectral_efficiency_bps_hz(1e-10)
    assert math.isclose(se_tiny, 1e-10 / math.log(2.0), rel_tol=1e-6)

    # SNR = 0 dB (SNR_linear = 1) -> SE = 1 bps/Hz, C = B
    assert math.isclose(compute_spectral_efficiency_bps_hz(1.0), 1.0, abs_tol=1e-12)
    assert math.isclose(compute_shannon_capacity_bps(500.0, 1.0), 500e6, rel_tol=1e-12)

    # Doubling bandwidth at fixed SNR doubles capacity
    c_1g = compute_shannon_capacity_bps(1000.0, 15.0)
    c_2g = compute_shannon_capacity_bps(2000.0, 15.0)
    assert math.isclose(c_2g, 2.0 * c_1g, rel_tol=1e-12)


def test_awgn_reproducibility_with_fixed_seed() -> None:
    """Identical random seeds must yield identical empirical AWGN results."""
    tx_w = float(dbm_to_watts(20.0))
    gain_lin = float(db_to_linear(-90.0))
    noise_w = float(dbm_to_watts(-85.0))

    run_a = simulate_awgn_transmission(tx_w, gain_lin, noise_w, num_symbols=5000, seed=77)
    run_b = simulate_awgn_transmission(tx_w, gain_lin, noise_w, num_symbols=5000, seed=77)
    assert run_a == run_b
    assert math.isclose(run_a["empirical_snr_db"], 15.0, abs_tol=0.25)


@pytest.mark.parametrize("bad_distance", [0.0, -5.0, float("nan"), float("inf"), True])
def test_invalid_distance_raises(bad_distance: float | bool) -> None:
    with pytest.raises(ValueError):
        compute_free_space_path_loss_db(bad_distance, 28.0)


@pytest.mark.parametrize("bad_freq", [0.0, -140.0, float("nan"), float("inf"), False])
def test_invalid_frequency_raises(bad_freq: float | bool) -> None:
    with pytest.raises(ValueError):
        compute_free_space_path_loss_db(10.0, bad_freq)
    with pytest.raises(ValueError):
        compute_wavelength_m(bad_freq)


@pytest.mark.parametrize(
    "bw,nf,temp",
    [
        (0.0, 5.0, 290.0),
        (-100.0, 5.0, 290.0),
        (100.0, -1.0, 290.0),
        (100.0, 5.0, 0.0),
        (100.0, 5.0, -50.0),
        (100.0, True, 290.0),
    ],
)
def test_invalid_noise_parameters_raise(bw: float, nf: float | bool, temp: float) -> None:
    with pytest.raises(ValueError):
        compute_thermal_noise_power_dbm(bw, nf, temp)


def test_invalid_capacity_and_unit_conversions_raise() -> None:
    with pytest.raises(ValueError):
        compute_spectral_efficiency_bps_hz(-0.1)
    with pytest.raises(ValueError):
        compute_shannon_capacity_bps(0.0, 10.0)
    with pytest.raises(ValueError):
        linear_to_db(0.0)
    with pytest.raises(ValueError):
        linear_to_db(-1.0)
    with pytest.raises(ValueError):
        watts_to_dbm(0.0)
    with pytest.raises(ValueError):
        compute_free_space_path_loss_db(np.array([10.0, -1.0]), 28.0)
    with pytest.raises(ValueError):
        compute_free_space_path_loss_db(np.array([]), 28.0)
    with pytest.raises(ValueError):
        compute_distance_dependent_path_loss_db(10.0, 28.0, path_loss_exponent=1.0)
