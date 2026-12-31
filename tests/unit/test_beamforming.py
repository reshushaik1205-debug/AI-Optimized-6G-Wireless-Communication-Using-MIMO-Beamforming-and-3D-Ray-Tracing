"""Unit tests for Module 3: Antenna arrays, beamforming algorithms, and patterns."""

from __future__ import annotations

import math

import numpy as np
import pytest

from backend.wireless.beamforming import (
    BeamformingEngine,
    VALID_BF_ALGORITHMS,
    analyze_beam_pattern,
    compute_array_factor,
    compute_beamforming_weights,
    compute_steering_vector,
)


@pytest.mark.parametrize("array_type", ["ULA", "UPA"])
@pytest.mark.parametrize("n_ant", [4, 8, 16])
def test_steering_vector_unit_norm(array_type: str, n_ant: int) -> None:
    a = compute_steering_vector(n_ant, azimuth_deg=25.0, elevation_deg=10.0, array_type=array_type)
    assert a.shape == (n_ant,)
    assert math.isclose(float(np.linalg.norm(a)), 1.0, abs_tol=1e-12)


@pytest.mark.parametrize("target_deg", [-45.0, -15.0, 0.0, 20.0, 50.0])
def test_beam_steering_accuracy_ula(target_deg: float) -> None:
    """Main lobe of Conventional/MRT ULA beamforming must align with target azimuth."""
    w = compute_beamforming_weights("Conventional", num_antennas=16, target_azimuth_deg=target_deg)
    angles, p_gain, p_db = compute_array_factor(w, num_antennas=16)
    main_deg, hpbw, sll, gain_db = analyze_beam_pattern(angles, p_gain, p_db, target_deg)
    assert abs(main_deg - target_deg) <= 0.6
    assert hpbw < 15.0
    assert sll < -10.0
    assert math.isclose(gain_db, 10.0 * math.log10(16.0), abs_tol=0.1)


def test_all_beamforming_algorithms_and_interference_nulling() -> None:
    """ZF and MMSE should achieve higher SINR than unsteered/conventional with interferers."""
    engine = BeamformingEngine()
    res = engine.evaluate_beamforming(
        algorithm="MMSE",
        num_antennas=8,
        target_azimuth_deg=15.0,
        interferer_azimuths_deg=(-35.0, 40.0),
    )
    assert set(res.comparison_df["algorithm"]) == set(VALID_BF_ALGORITHMS)

    df = res.comparison_df.set_index("algorithm")
    assert df.loc["MMSE", "sinr_db"] > df.loc["Without Beamforming", "sinr_db"]
    assert df.loc["Zero-Forcing", "sinr_db"] > df.loc["Without Beamforming", "sinr_db"]


def test_antenna_spacing_grating_lobes() -> None:
    """Spacing d = 1.0*lambda produces grating lobes (higher sidelobes than d = 0.5*lambda)."""
    w_half = compute_beamforming_weights("Conventional", 8, 30.0, spacing_wavelengths=0.5)
    ang_h, pg_h, pdb_h = compute_array_factor(w_half, 8, spacing_wavelengths=0.5)
    _, _, sll_half, _ = analyze_beam_pattern(ang_h, pg_h, pdb_h, 30.0)

    w_full = compute_beamforming_weights("Conventional", 8, 30.0, spacing_wavelengths=1.0)
    ang_f, pg_f, pdb_f = compute_array_factor(w_full, 8, spacing_wavelengths=1.0)
    _, _, sll_full, _ = analyze_beam_pattern(ang_f, pg_f, pdb_f, 30.0)

    assert sll_full > sll_half


def test_invalid_beamforming_inputs_raise() -> None:
    with pytest.raises(ValueError):
        compute_steering_vector(0, 10.0)
    with pytest.raises(ValueError):
        compute_steering_vector(8, 10.0, array_type="Circular")
    with pytest.raises(ValueError):
        compute_steering_vector(8, 10.0, spacing_wavelengths=0.0)
    with pytest.raises(ValueError):
        compute_beamforming_weights("InvalidAlgo", 8, 10.0)
