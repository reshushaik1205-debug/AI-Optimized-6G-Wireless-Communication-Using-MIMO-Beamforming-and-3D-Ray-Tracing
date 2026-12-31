"""Prompt 8: Deterministic 3D Geometric Ray Tracing & Signal Propagation Engine.

Supports:
    - Order 0: Direct Line-of-Sight (LoS) propagation
    - Order 1: Single-bounce specular reflections (ground + building walls)
    - Order 2: Double-bounce specular reflections (image-source method)
    - Simplified Fresnel TE/TM reflection coefficients from material permittivity/conductivity
    - Coherent complex channel summation, Power Delay Profile (PDP), and RMS delay spread

Modelling Limitations (Explicitly Documented):
    - Geometrical Optics specular reflections only; diffuse scattering and knife-edge
      diffraction are not modeled (not a full-wave FDTD/MoM Maxwell solver).
    - Far-field point-source isotropic ray launch across finite reflector facets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from backend.ray_tracing.environment_3d import (
    MATERIAL_LIBRARY,
    BuildingObstacle,
    WirelessEnvironment3D,
    segment_intersects_aabb,
)
from backend.wireless.channel_model import (
    compute_atmospheric_attenuation_db_per_km,
    compute_free_space_path_loss_db,
    compute_wavelength_m,
)
from backend.wireless.constants import SPEED_OF_LIGHT_MPS, dbm_to_watts, watts_to_dbm


@dataclass(frozen=True)
class ReflectorPlane:
    """Finite 3D planar reflector defined by a point, outward normal, and AABB bounds."""

    name: str
    point: np.ndarray
    normal: np.ndarray
    u_bounds: tuple[float, float]
    v_bounds: tuple[float, float]
    plane_axis: int  # 0=x, 1=y, 2=z
    material: str


@dataclass(frozen=True)
class RayPath:
    """Single traced geometric propagation path from Tx to Rx."""

    ray_id: int
    order: int
    path_type: str  # "LoS" or "NLoS (1-Bounce)" / "NLoS (2-Bounce)"
    waypoints: tuple[np.ndarray, ...]
    reflection_surfaces: tuple[str, ...]
    path_length_m: float
    delay_ns: float
    incidence_angles_deg: tuple[float, ...]
    reflection_gain_linear: float
    path_loss_db: float
    complex_gain: complex
    received_power_dbm: float
    aod_azimuth_deg: float
    aod_elevation_deg: float
    aoa_azimuth_deg: float
    aoa_elevation_deg: float


@dataclass(frozen=True)
class RayTracingResult:
    """Complete 3D ray tracing propagation summary and multipath impulse response."""

    has_valid_path: bool
    is_los_available: bool
    num_paths: int
    rays: tuple[RayPath, ...]
    total_received_power_dbm: float
    incoherent_received_power_dbm: float
    effective_path_loss_db: float
    channel_gain_db: float
    complex_channel_sum: complex
    mean_excess_delay_ns: float
    rms_delay_spread_ns: float
    pdp_df: pd.DataFrame


def compute_fresnel_reflection(
    incidence_angle_rad: float,
    material_name: str,
    carrier_frequency_ghz: float,
    polarization: str = "TE",
) -> complex:
    """Compute simplified complex Fresnel reflection coefficient at an interface.

    Uses complex relative permittivity: eps_c = eps_r - j * (17.975 * sigma / f_GHz).
    """
    if material_name not in MATERIAL_LIBRARY:
        raise ValueError(f"Unknown material {material_name!r}.")
    if polarization not in ("TE", "TM"):
        raise ValueError(f"polarization must be 'TE' or 'TM', got {polarization!r}.")

    mat = MATERIAL_LIBRARY[material_name]
    theta_i = min(max(float(incidence_angle_rad), 0.0), math.pi / 2.0 - 1e-6)
    cos_i = math.cos(theta_i)
    sin_i_sq = math.sin(theta_i) ** 2

    eps_c = complex(
        mat.relative_permittivity,
        -(17.97510357 * mat.conductivity_s_per_m) / max(float(carrier_frequency_ghz), 0.1),
    )
    root_term = np.sqrt(eps_c - sin_i_sq + 0j)

    if polarization == "TE":
        num = cos_i - root_term
        den = cos_i + root_term
    else:
        num = eps_c * cos_i - root_term
        den = eps_c * cos_i + root_term

    gamma = complex(num / den) if abs(den) > 1e-12 else -1.0 + 0j
    # Clamp magnitude <= 1.0 for passive physical media
    if abs(gamma) > 1.0:
        gamma /= abs(gamma)
    return gamma


def _extract_reflector_planes(env: WirelessEnvironment3D) -> list[ReflectorPlane]:
    """Build finite reflector planes from the ground and all building vertical faces."""
    planes: list[ReflectorPlane] = [
        ReflectorPlane(
            name="Ground",
            point=np.array([0.0, 0.0, 0.0]),
            normal=np.array([0.0, 0.0, 1.0]),
            u_bounds=env.bounds_x,
            v_bounds=env.bounds_y,
            plane_axis=2,
            material=env.ground_material,
        )
    ]

    for b in env.obstacles:
        bmin, bmax = b.min_bounds, b.max_bounds
        # Four vertical faces: -X, +X, -Y, +Y
        planes.extend(
            [
                ReflectorPlane(
                    f"{b.name} (West)",
                    np.array([bmin[0], b.center_y, b.base_z]),
                    np.array([-1.0, 0.0, 0.0]),
                    (bmin[1], bmax[1]),
                    (bmin[2], bmax[2]),
                    0,
                    b.material,
                ),
                ReflectorPlane(
                    f"{b.name} (East)",
                    np.array([bmax[0], b.center_y, b.base_z]),
                    np.array([1.0, 0.0, 0.0]),
                    (bmin[1], bmax[1]),
                    (bmin[2], bmax[2]),
                    0,
                    b.material,
                ),
                ReflectorPlane(
                    f"{b.name} (South)",
                    np.array([b.center_x, bmin[1], b.base_z]),
                    np.array([0.0, -1.0, 0.0]),
                    (bmin[0], bmax[0]),
                    (bmin[2], bmax[2]),
                    1,
                    b.material,
                ),
                ReflectorPlane(
                    f"{b.name} (North)",
                    np.array([b.center_x, bmax[1], b.base_z]),
                    np.array([0.0, 1.0, 0.0]),
                    (bmin[0], bmax[0]),
                    (bmin[2], bmax[2]),
                    1,
                    b.material,
                ),
            ]
        )
    return planes


def _mirror_point(pt: np.ndarray, plane: ReflectorPlane) -> np.ndarray:
    """Reflect a 3D point across an infinite plane."""
    dist = float(np.dot(pt - plane.point, plane.normal))
    return pt - 2.0 * dist * plane.normal


def _intersect_segment_with_plane(
    p_a: np.ndarray,
    p_b: np.ndarray,
    plane: ReflectorPlane,
    eps: float = 1e-6,
) -> np.ndarray | None:
    """Find intersection of segment p_a -> p_b with finite ReflectorPlane."""
    direction = p_b - p_a
    denom = float(np.dot(direction, plane.normal))
    if abs(denom) < 1e-9:
        return None
    t = float(np.dot(plane.point - p_a, plane.normal)) / denom
    if not (eps < t < 1.0 - eps):
        return None
    hit = p_a + t * direction

    # Check finite plane bounds on the two orthogonal axes
    other_axes = [ax for ax in (0, 1, 2) if ax != plane.plane_axis]
    u_val, v_val = float(hit[other_axes[0]]), float(hit[other_axes[1]])
    if not (
        plane.u_bounds[0] - 1e-6 <= u_val <= plane.u_bounds[1] + 1e-6
        and plane.v_bounds[0] - 1e-6 <= v_val <= plane.v_bounds[1] + 1e-6
    ):
        return None
    return hit


def _segment_clear(
    p_a: np.ndarray,
    p_b: np.ndarray,
    obstacles: list[BuildingObstacle],
) -> bool:
    """Return True if segment p_a -> p_b does not pass through any obstacle interior or ground."""
    if p_a[2] < -1e-6 or p_b[2] < -1e-6:
        return False
    for obs in obstacles:
        hit, _, _ = segment_intersects_aabb(p_a, p_b, obs.min_bounds, obs.max_bounds, eps=1e-4)
        if hit:
            return False
    return True


def _direction_angles_deg(vec: np.ndarray) -> tuple[float, float]:
    """Convert 3D direction vector to (azimuth_deg, elevation_deg)."""
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-12:
        return 0.0, 0.0
    u = vec / norm
    az = math.degrees(math.atan2(float(u[1]), float(u[0])))
    el = math.degrees(math.asin(max(-1.0, min(1.0, float(u[2])))))
    return az, el


class RayTracer3D:
    """Deterministic 3D image-method ray tracer with Fresnel reflections."""

    def trace(
        self,
        env: WirelessEnvironment3D,
        carrier_frequency_ghz: float = 140.0,
        tx_power_dbm: float = 23.0,
        max_reflection_order: int = 2,
        polarization: str = "TE",
        include_atmospheric_loss: bool = True,
        include_ground: bool = True,
    ) -> RayTracingResult:
        """Trace direct (LoS) and up to max_reflection_order specular NLoS rays."""
        if max_reflection_order < 0 or max_reflection_order > 3:
            raise ValueError(f"max_reflection_order must be in [0, 3], got {max_reflection_order}.")
        wavelength_m = float(compute_wavelength_m(carrier_frequency_ghz))
        pt_w = float(dbm_to_watts(tx_power_dbm))
        atm_db_km = (
            float(compute_atmospheric_attenuation_db_per_km(carrier_frequency_ghz))
            if include_atmospheric_loss
            else 0.0
        )

        tx = env.tx_vec
        rx = env.rx_vec
        if float(np.linalg.norm(rx - tx)) < 1e-6:
            raise ValueError("Tx and Rx positions must be distinct.")

        planes = _extract_reflector_planes(env)
        if not include_ground:
            planes = [p for p in planes if p.name != "Ground"]

        rays: list[RayPath] = []
        ray_counter = 1

        def _make_ray(
            order: int,
            waypoints: list[np.ndarray],
            surfaces: list[str],
            planes_hit: list[ReflectorPlane],
        ) -> RayPath:
            nonlocal ray_counter
            total_len = sum(
                float(np.linalg.norm(waypoints[k + 1] - waypoints[k]))
                for k in range(len(waypoints) - 1)
            )
            delay_ns = (total_len / SPEED_OF_LIGHT_MPS) * 1e9

            inc_angles_deg: list[float] = []
            refl_coeff: complex = 1.0 + 0j
            for idx_b, pl in enumerate(planes_hit):
                inc_vec = waypoints[idx_b + 1] - waypoints[idx_b]
                inc_unit = inc_vec / max(float(np.linalg.norm(inc_vec)), 1e-12)
                cos_i = min(1.0, max(0.0, abs(float(np.dot(inc_unit, pl.normal)))))
                theta_i = math.acos(cos_i)
                inc_angles_deg.append(math.degrees(theta_i))
                refl_coeff *= compute_fresnel_reflection(
                    theta_i, pl.material, carrier_frequency_ghz, polarization=polarization
                )

            atm_loss_db = atm_db_km * (total_len / 1000.0)
            atm_amp = 10.0 ** (-atm_loss_db / 20.0)
            phase = -2.0 * math.pi * total_len / wavelength_m
            fspl_amp = wavelength_m / (4.0 * math.pi * total_len)
            h_ray = fspl_amp * atm_amp * refl_coeff * np.exp(1j * phase)

            power_w = pt_w * (abs(h_ray) ** 2)
            rx_dbm = float(watts_to_dbm(max(power_w, 1e-25)))
            pl_db = float(-20.0 * math.log10(max(abs(h_ray), 1e-20)))

            aod_az, aod_el = _direction_angles_deg(waypoints[1] - waypoints[0])
            aoa_az, aoa_el = _direction_angles_deg(waypoints[-2] - waypoints[-1])

            label = "LoS" if order == 0 else f"NLoS ({order}-Bounce)"
            rp = RayPath(
                ray_id=ray_counter,
                order=order,
                path_type=label,
                waypoints=tuple(waypoints),
                reflection_surfaces=tuple(surfaces),
                path_length_m=total_len,
                delay_ns=delay_ns,
                incidence_angles_deg=tuple(inc_angles_deg),
                reflection_gain_linear=float(abs(refl_coeff)),
                path_loss_db=pl_db,
                complex_gain=complex(h_ray),
                received_power_dbm=rx_dbm,
                aod_azimuth_deg=aod_az,
                aod_elevation_deg=aod_el,
                aoa_azimuth_deg=aoa_az,
                aoa_elevation_deg=aoa_el,
            )
            ray_counter += 1
            return rp

        # Order 0: Direct LoS
        los_res = env.check_line_of_sight(tx, rx)
        if los_res.is_los:
            rays.append(_make_ray(0, [tx, rx], [], []))

        # Order 1: Single-bounce specular reflections
        if max_reflection_order >= 1:
            for pl in planes:
                # Must be on front side of plane (unless ground which is always z>=0)
                if float(np.dot(tx - pl.point, pl.normal)) <= 1e-6:
                    continue
                if float(np.dot(rx - pl.point, pl.normal)) <= 1e-6:
                    continue
                tx_img = _mirror_point(tx, pl)
                p_hit = _intersect_segment_with_plane(tx_img, rx, pl)
                if p_hit is None:
                    continue
                if _segment_clear(tx, p_hit, env.obstacles) and _segment_clear(p_hit, rx, env.obstacles):
                    rays.append(_make_ray(1, [tx, p_hit, rx], [pl.name], [pl]))

        # Order 2: Double-bounce specular reflections
        if max_reflection_order >= 2:
            for i, pl1 in enumerate(planes):
                if float(np.dot(tx - pl1.point, pl1.normal)) <= 1e-6:
                    continue
                img1 = _mirror_point(tx, pl1)
                for j, pl2 in enumerate(planes):
                    if i == j:
                        continue
                    if float(np.dot(rx - pl2.point, pl2.normal)) <= 1e-6:
                        continue
                    img2 = _mirror_point(img1, pl2)
                    p2 = _intersect_segment_with_plane(img2, rx, pl2)
                    if p2 is None:
                        continue
                    p1 = _intersect_segment_with_plane(img1, p2, pl1)
                    if p1 is None:
                        continue
                    if (
                        _segment_clear(tx, p1, env.obstacles)
                        and _segment_clear(p1, p2, env.obstacles)
                        and _segment_clear(p2, rx, env.obstacles)
                    ):
                        rays.append(_make_ray(2, [tx, p1, p2, rx], [pl1.name, pl2.name], [pl1, pl2]))

        if not rays:
            return RayTracingResult(
                has_valid_path=False,
                is_los_available=False,
                num_paths=0,
                rays=(),
                total_received_power_dbm=-200.0,
                incoherent_received_power_dbm=-200.0,
                effective_path_loss_db=200.0 + tx_power_dbm,
                channel_gain_db=-200.0 - tx_power_dbm,
                complex_channel_sum=0.0 + 0j,
                mean_excess_delay_ns=0.0,
                rms_delay_spread_ns=0.0,
                pdp_df=pd.DataFrame(
                    columns=[
                        "ray_id",
                        "order",
                        "path_type",
                        "surfaces",
                        "path_length_m",
                        "delay_ns",
                        "path_loss_db",
                        "received_power_dbm",
                    ]
                ),
            )

        # Sort rays by arrival delay
        rays_sorted = sorted(rays, key=lambda r: r.delay_ns)
        h_total = sum((r.complex_gain for r in rays_sorted), 0.0 + 0j)
        coherent_power_w = pt_w * (abs(h_total) ** 2)
        incoherent_power_w = sum(pt_w * (abs(r.complex_gain) ** 2) for r in rays_sorted)

        coherent_dbm = float(watts_to_dbm(max(coherent_power_w, 1e-25)))
        incoherent_dbm = float(watts_to_dbm(max(incoherent_power_w, 1e-25)))
        eff_pl_db = tx_power_dbm - coherent_dbm
        ch_gain_db = -eff_pl_db

        # Power Delay Profile & RMS delay spread
        tap_powers = np.array([abs(r.complex_gain) ** 2 for r in rays_sorted], dtype=float)
        delays_ns = np.array([r.delay_ns for r in rays_sorted], dtype=float)
        p_sum = max(float(np.sum(tap_powers)), 1e-30)
        mean_delay = float(np.sum(tap_powers * delays_ns) / p_sum)
        rms_delay = float(math.sqrt(max(0.0, float(np.sum(tap_powers * (delays_ns - mean_delay) ** 2) / p_sum))))

        pdp_df = pd.DataFrame(
            [
                {
                    "ray_id": r.ray_id,
                    "order": r.order,
                    "path_type": r.path_type,
                    "surfaces": " → ".join(r.reflection_surfaces) if r.reflection_surfaces else "Direct",
                    "path_length_m": r.path_length_m,
                    "delay_ns": r.delay_ns,
                    "excess_delay_ns": r.delay_ns - rays_sorted[0].delay_ns,
                    "path_loss_db": r.path_loss_db,
                    "received_power_dbm": r.received_power_dbm,
                    "aod_az_deg": r.aod_azimuth_deg,
                    "aoa_az_deg": r.aoa_azimuth_deg,
                }
                for r in rays_sorted
            ]
        )

        return RayTracingResult(
            has_valid_path=True,
            is_los_available=los_res.is_los,
            num_paths=len(rays_sorted),
            rays=tuple(rays_sorted),
            total_received_power_dbm=coherent_dbm,
            incoherent_received_power_dbm=incoherent_dbm,
            effective_path_loss_db=eff_pl_db,
            channel_gain_db=ch_gain_db,
            complex_channel_sum=complex(h_total),
            mean_excess_delay_ns=mean_delay,
            rms_delay_spread_ns=rms_delay,
            pdp_df=pdp_df,
        )


def analytical_two_ray_received_power_dbm(
    tx_power_dbm: float,
    carrier_frequency_ghz: float,
    d_horizontal_m: float,
    ht_m: float,
    hr_m: float,
    ground_material: str = "Asphalt",
    polarization: str = "TE",
) -> float:
    """Analytical two-ray ground-reflection reference formula for scientific validation."""
    lam = float(compute_wavelength_m(carrier_frequency_ghz))
    pt_w = float(dbm_to_watts(tx_power_dbm))
    d1 = math.hypot(d_horizontal_m, ht_m - hr_m)
    d2 = math.hypot(d_horizontal_m, ht_m + hr_m)
    theta_i = math.atan2(d_horizontal_m, ht_m + hr_m)
    gamma = compute_fresnel_reflection(theta_i, ground_material, carrier_frequency_ghz, polarization)
    h1 = (lam / (4.0 * math.pi * d1)) * np.exp(-1j * 2.0 * math.pi * d1 / lam)
    h2 = (lam / (4.0 * math.pi * d2)) * gamma * np.exp(-1j * 2.0 * math.pi * d2 / lam)
    return float(watts_to_dbm(pt_w * (abs(h1 + h2) ** 2)))
