"""Unit tests for MIMO channel generation, detectors (ZF/MMSE), capacity, and stability."""

from __future__ import annotations

import math

import numpy as np
import pytest

from backend.wireless.channel_model import compute_shannon_capacity_bps
from backend.wireless.mimo_channel import (
    analyze_mimo_channel,
    apply_mimo_channel,
    compute_mimo_capacity_bps,
    generate_mimo_channel_matrix,
)
from backend.wireless.mimo_system import mmse_detect, zf_detect


@pytest.mark.parametrize("nt,nr", [(1, 1), (2, 2), (4, 4), (8, 8), (16, 16), (4, 2), (2, 4)])
def test_channel_matrix_dimensions_and_models(nt: int, nr: int) -> None:
    for model in ("Rayleigh", "Rician", "AWGN"):
        H = generate_mimo_channel_matrix(nr, nt, channel_model=model, k_factor_db=6.0, seed=42)
        assert H.shape == (nr, nt)
        assert np.iscomplexobj(H)
        assert np.all(np.isfinite(H))


def test_rayleigh_channel_statistics_and_reproducibility() -> None:
    """Verify Rayleigh entries average unit power and match identically under fixed seed."""
    H1 = generate_mimo_channel_matrix(16, 16, channel_model="Rayleigh", seed=123)
    H2 = generate_mimo_channel_matrix(16, 16, channel_model="Rayleigh", seed=123)
    assert np.array_equal(H1, H2)

    # Across 500 draws of 4x4 Rayleigh, empirical mean |h_ij|^2 ~ 1.0
    rng = np.random.default_rng(7)
    powers = [
        float(np.mean(np.abs(generate_mimo_channel_matrix(4, 4, "Rayleigh", rng=rng)) ** 2))
        for _ in range(400)
    ]
    assert math.isclose(float(np.mean(powers)), 1.0, abs_tol=0.05)


def test_rician_k_factor_behavior() -> None:
    """High K-factor should approach unit-modulus LoS matrix; K=-60 dB approaches Rayleigh."""
    H_high_k = generate_mimo_channel_matrix(4, 4, channel_model="Rician", k_factor_db=40.0, seed=10)
    assert np.allclose(np.abs(H_high_k), 1.0, atol=0.05)

    H_low_k = generate_mimo_channel_matrix(4, 4, channel_model="Rician", k_factor_db=-60.0, seed=10)
    H_ray = generate_mimo_channel_matrix(4, 4, channel_model="Rayleigh", seed=10)
    assert np.allclose(H_low_k, H_ray, atol=1e-2)


def test_awgn_channel_and_propagation_y_equals_hx_plus_n() -> None:
    """Verify AWGN SISO/MIMO reference channels and noise power calibration in y = Hx + n."""
    H_siso = generate_mimo_channel_matrix(1, 1, channel_model="AWGN")
    assert np.allclose(H_siso, np.array([[1.0 + 0j]]))

    H_4x4 = generate_mimo_channel_matrix(4, 4, channel_model="AWGN")
    assert np.allclose((H_4x4 @ H_4x4.conj().T) / 4.0, np.eye(4), atol=1e-12)

    rng = np.random.default_rng(99)
    snr_lin = 10.0  # 10 dB
    x = np.ones((4, 5000), dtype=np.complex128) / math.sqrt(4.0)
    y, noise, noise_var = apply_mimo_channel(H_4x4, x, snr_lin, rng)
    assert y.shape == (4, 5000)
    assert math.isclose(noise_var, 0.1, abs_tol=1e-12)
    assert math.isclose(float(np.mean(np.abs(noise) ** 2)), 0.1, abs_tol=0.01)


def test_zf_and_mmse_detectors() -> None:
    """Verify exact noiseless recovery for ZF/MMSE and error on underdetermined ZF."""
    H = generate_mimo_channel_matrix(4, 4, channel_model="Rayleigh", seed=21)
    x = np.array([[1 + 1j], [-1 + 1j], [1 - 1j], [-1 - 1j]], dtype=np.complex128) / math.sqrt(8.0)
    y_clean = H @ x

    x_zf = zf_detect(H, y_clean)
    assert np.allclose(x_zf, x, atol=1e-10)

    x_mmse_hi_snr = mmse_detect(H, y_clean, noise_var=1e-12, signal_power_per_stream=0.25)
    assert np.allclose(x_mmse_hi_snr, x, atol=1e-8)

    # Underdetermined Nr < Nt must raise ValueError in direct ZF
    H_under = generate_mimo_channel_matrix(2, 4, channel_model="Rayleigh", seed=5)
    with pytest.raises(ValueError):
        zf_detect(H_under, np.ones((2, 10), dtype=np.complex128))


def test_mimo_capacity_matches_siso_and_scales_with_slogdet_stability() -> None:
    """Verify MIMO capacity reduces to Shannon formula for SISO and remains stable at 16x16 / high SNR."""
    bw_mhz = 1000.0
    snr_lin = 31.0  # log2(1 + 31) = 5 bps/Hz -> 5 Gbps

    H_siso = generate_mimo_channel_matrix(1, 1, channel_model="AWGN")
    c_mimo_siso = compute_mimo_capacity_bps(H_siso, bw_mhz, snr_lin)
    c_shannon = compute_shannon_capacity_bps(bw_mhz, snr_lin)
    assert math.isclose(c_mimo_siso, c_shannon, rel_tol=1e-12)

    # 8x8 orthogonal AWGN MIMO gives 8x SISO capacity
    H_8x8 = generate_mimo_channel_matrix(8, 8, channel_model="AWGN")
    c_8x8 = compute_mimo_capacity_bps(H_8x8, bw_mhz, snr_lin)
    assert math.isclose(c_8x8, 8.0 * c_shannon, rel_tol=1e-11)

    # Extreme 16x16 at 80 dB SNR (1e8 linear): direct det would overflow/underflow risk; slogdet stays finite
    H_16x16 = generate_mimo_channel_matrix(16, 16, channel_model="Rayleigh", seed=88)
    c_16_hi = compute_mimo_capacity_bps(H_16x16, bw_mhz, 1e8)
    assert math.isfinite(c_16_hi) and c_16_hi > 0.0


def test_numerical_stability_on_ill_conditioned_matrix() -> None:
    """Near-singular rank-1 matrix should not crash ZF, MMSE, or analyze_mimo_channel."""
    H_rank1 = np.ones((4, 4), dtype=np.complex128)
    stats = analyze_mimo_channel(H_rank1)
    assert stats["effective_rank"] == 1.0
    assert math.isinf(float(stats["condition_number"]))

    y = np.ones((4, 5), dtype=np.complex128)
    x_zf = zf_detect(H_rank1, y)
    x_mmse = mmse_detect(H_rank1, y, noise_var=0.1)
    assert np.all(np.isfinite(x_zf))
    assert np.all(np.isfinite(x_mmse))


@pytest.mark.parametrize("bad_count", [0, -1, -8, True, 2.5])
def test_invalid_antenna_configurations_raise(bad_count: object) -> None:
    with pytest.raises(ValueError):
        generate_mimo_channel_matrix(bad_count, 4)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        generate_mimo_channel_matrix(4, bad_count)  # type: ignore[arg-type]


def test_invalid_channel_model_and_dimensions_raise() -> None:
    with pytest.raises(ValueError):
        generate_mimo_channel_matrix(4, 4, channel_model="Nakagami")
    H = generate_mimo_channel_matrix(4, 4, channel_model="Rayleigh", seed=1)
    with pytest.raises(ValueError):
        apply_mimo_channel(H, np.ones((3, 10), dtype=np.complex128), 10.0, np.random.default_rng(1))
    with pytest.raises(ValueError):
        mmse_detect(H, np.ones((2, 10), dtype=np.complex128), noise_var=0.1)
    with pytest.raises(ValueError):
        compute_mimo_capacity_bps(H, 100.0, -1.0)
