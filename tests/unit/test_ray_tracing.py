"""Unit and scientific validation tests for 3D Environment and 3D Ray Tracing."""

from __future__ import annotations

import math

import numpy as np
import pytest

from backend.ray_tracing.environment_3d import (
    MATERIAL_LIBRARY,
    BuildingObstacle,
    WirelessEnvironment3D,
)
from backend.ray_tracing.ray_tracer import (
    RayTracer3D,
    analytical_two_ray_received_power_dbm,
    compute_fresnel_reflection,
)
from backend.wireless.channel_model import compute_free_space_path_loss_db
from backend.wireless.constants import SPEED_OF_LIGHT_MPS


def test_3d_environment_geometry_and_los_detection() -> None:
    env = WirelessEnvironment3D(
        tx_position=(10.0, 0.0, 10.0),
        rx_position=(70.0, 0.0, 2.0),
        obstacles=[],
    )
    assert math.isclose(env.distance_2d_m(), 60.0, abs_tol=1e-12)
    assert math.isclose(env.distance_3d_m(), math.hypot(60.0, 8.0), abs_tol=1e-12)
    assert env.check_line_of_sight().is_los is True

    # Add central concrete blocker intersecting Tx->Rx segment
    env.add_building(BuildingObstacle("Blocker", 40.0, 0.0, 8.0, 12.0, 16.0, "Concrete"))
    los = env.check_line_of_sight()
    assert los.is_los is False
    assert "Blocker" in los.blocking_obstacles
    assert los.first_hit_point is not None

    assert env.remove_building("Blocker") is True
    assert env.check_line_of_sight().is_los is True


def test_material_library_and_fresnel_coefficients() -> None:
    for mat in ("Concrete", "Glass", "Brick", "Metal", "Wood"):
        assert mat in MATERIAL_LIBRARY
        for pol in ("TE", "TM"):
            gamma = compute_fresnel_reflection(math.radians(35.0), mat, 140.0, polarization=pol)
            assert np.isfinite(gamma)
            assert abs(gamma) <= 1.0 + 1e-12

    gamma_metal = compute_fresnel_reflection(math.radians(20.0), "Metal", 140.0, "TE")
    assert abs(gamma_metal) > 0.98


def test_scientific_validation_fspl_and_two_ray_analytical_match() -> None:
    """Compare numerical ray tracer against closed-form Friis FSPL and analytical 2-ray ground model."""
    tracer = RayTracer3D()
    env_open = WirelessEnvironment3D(
        tx_position=(10.0, 0.0, 10.0),
        rx_position=(60.0, 0.0, 2.0),
        obstacles=[],
    )

    # Order 0 without ground/atm must match Friis FSPL identically
    res_los = tracer.trace(
        env_open,
        carrier_frequency_ghz=28.0,
        tx_power_dbm=23.0,
        max_reflection_order=0,
        include_atmospheric_loss=False,
        include_ground=False,
    )
    assert res_los.num_paths == 1
    d3 = env_open.distance_3d_m()
    expected_fspl = compute_free_space_path_loss_db(d3, 28.0)
    assert math.isclose(res_los.effective_path_loss_db, expected_fspl, abs_tol=1e-6)
    assert math.isclose(res_los.rays[0].delay_ns, (d3 / SPEED_OF_LIGHT_MPS) * 1e9, rel_tol=1e-9)

    # Order 1 with flat ground only must match analytical two-ray formula
    res_2ray = tracer.trace(
        env_open,
        carrier_frequency_ghz=28.0,
        tx_power_dbm=23.0,
        max_reflection_order=1,
        polarization="TE",
        include_atmospheric_loss=False,
        include_ground=True,
    )
    assert res_2ray.num_paths == 2
    expected_2ray_dbm = analytical_two_ray_received_power_dbm(
        tx_power_dbm=23.0,
        carrier_frequency_ghz=28.0,
        d_horizontal_m=50.0,
        ht_m=10.0,
        hr_m=2.0,
        ground_material="Asphalt",
        polarization="TE",
    )
    assert math.isclose(res_2ray.total_received_power_dbm, expected_2ray_dbm, abs_tol=0.05)


def test_multibounce_and_no_valid_path_handling() -> None:
    tracer = RayTracer3D()
    env_multi = WirelessEnvironment3D.from_preset("Multiple Reflections")
    res = tracer.trace(env_multi, carrier_frequency_ghz=140.0, max_reflection_order=2)
    assert res.has_valid_path is True
    assert res.num_paths >= 2
    assert res.rms_delay_spread_ns >= 0.0

    # Fully blocked LoS with reflections disabled -> graceful 0-path response
    res_none = tracer.trace(
        env_multi,
        carrier_frequency_ghz=140.0,
        max_reflection_order=0,
        include_ground=False,
    )
    assert res_none.has_valid_path is False
    assert res_none.num_paths == 0


def test_invalid_3d_geometry_raises() -> None:
    with pytest.raises(ValueError):
        WirelessEnvironment3D(tx_position=(10.0, 0.0, -1.0))
    with pytest.raises(ValueError):
        BuildingObstacle("Bad", 10.0, 0.0, -5.0, 4.0, 10.0, "Concrete")
    with pytest.raises(ValueError):
        BuildingObstacle("BadMat", 10.0, 0.0, 5.0, 4.0, 10.0, "Plastic")
