"""Prompt 9: Integration of 3D Ray Tracing with 6G Link, MIMO, and Beamforming."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from backend.ray_tracing.environment_3d import WirelessEnvironment3D
from backend.ray_tracing.ray_tracer import RayTracer3D, RayTracingResult
from backend.simulation.config import WirelessSystemConfig
from backend.wireless.beamforming import compute_beamforming_weights, compute_steering_vector
from backend.wireless.channel_model import compute_thermal_noise_power_watts
from backend.wireless.constants import dbm_to_watts, linear_to_db, watts_to_dbm
from backend.wireless.mimo_channel import compute_mimo_capacity_bps


@dataclass(frozen=True)
class IntegratedRayMIMOConfig:
    """Configuration bundle for coupled 3D Ray Tracing + MIMO + Beamforming."""

    num_tx: int = 8
    num_rx: int = 4
    bf_algorithm: str = "MMSE"
    array_type: str = "ULA"
    max_reflection_order: int = 2
    polarization: str = "TE"


@dataclass(frozen=True)
class IntegratedRayMIMOResult:
    """Combined propagation, MIMO channel, beamforming, and capacity metrics."""

    ray_result: RayTracingResult
    channel_matrix_rt: np.ndarray
    bf_weights: np.ndarray
    dominant_aod_deg: float
    received_power_dbm: float
    path_loss_db: float
    channel_gain_db: float
    noise_power_dbm: float
    snr_siso_db: float
    snr_bf_db: float
    sinr_bf_db: float
    mimo_capacity_gbps: float
    spectral_efficiency_bps_hz: float
    rms_delay_spread_ns: float


def build_ray_traced_mimo_channel(
    ray_result: RayTracingResult,
    num_tx: int,
    num_rx: int,
    array_type: str = "ULA",
    spacing_wavelengths: float = 0.5,
) -> np.ndarray:
    """Construct complex multipath MIMO channel H_RT (Nr x Nt) from traced 3D rays.

    Formula:
        H_RT = sqrt(Nt * Nr) * sum_{l=1}^{L} alpha_l * a_r(aoa_l) * a_t^H(aod_l)
    where alpha_l carries physical path loss, Fresnel gain, and phase e^{-j 2*pi*f*tau_l}.
    """
    if not ray_result.has_valid_path:
        return np.zeros((num_rx, num_tx), dtype=np.complex128)

    H = np.zeros((num_rx, num_tx), dtype=np.complex128)
    scale = math.sqrt(num_tx * num_rx)
    for ray in ray_result.rays:
        a_r = compute_steering_vector(
            num_rx, ray.aoa_azimuth_deg, ray.aoa_elevation_deg, array_type, spacing_wavelengths
        )
        a_t = compute_steering_vector(
            num_tx, ray.aod_azimuth_deg, ray.aod_elevation_deg, array_type, spacing_wavelengths
        )
        H += scale * ray.complex_gain * np.outer(a_r, a_t.conj())
    return H


class IntegratedRayTracingEngine:
    """Couples 3D Ray Tracing with Phase 1 RF noise, MIMO capacity, and Beamforming."""

    def __init__(self) -> None:
        self._tracer = RayTracer3D()

    def evaluate_scene(
        self,
        env: WirelessEnvironment3D,
        sys_cfg: WirelessSystemConfig,
        rt_mimo_cfg: IntegratedRayMIMOConfig | None = None,
        interferer_azimuths_deg: tuple[float, ...] = (-45.0, 50.0),
    ) -> IntegratedRayMIMOResult:
        """Trace 3D environment and compute coupled MIMO + Beamforming performance."""
        cfg = rt_mimo_cfg or IntegratedRayMIMOConfig()
        tx_cfg = sys_cfg.transmitter
        rx_cfg = sys_cfg.receiver
        ch_cfg = sys_cfg.channel

        ray_res = self._tracer.trace(
            env=env,
            carrier_frequency_ghz=tx_cfg.carrier_frequency_ghz,
            tx_power_dbm=tx_cfg.tx_power_dbm,
            max_reflection_order=cfg.max_reflection_order,
            polarization=cfg.polarization,
            include_atmospheric_loss=ch_cfg.include_atmospheric_loss,
        )

        noise_w = compute_thermal_noise_power_watts(
            ch_cfg.bandwidth_mhz, rx_cfg.noise_figure_db, rx_cfg.temperature_k
        )
        noise_dbm = float(watts_to_dbm(noise_w))
        pt_w = float(dbm_to_watts(tx_cfg.tx_power_dbm))

        if not ray_res.has_valid_path:
            return IntegratedRayMIMOResult(
                ray_result=ray_res,
                channel_matrix_rt=np.zeros((cfg.num_rx, cfg.num_tx), dtype=np.complex128),
                bf_weights=np.zeros(cfg.num_tx, dtype=np.complex128),
                dominant_aod_deg=0.0,
                received_power_dbm=-200.0,
                path_loss_db=ray_res.effective_path_loss_db,
                channel_gain_db=ray_res.channel_gain_db,
                noise_power_dbm=noise_dbm,
                snr_siso_db=-120.0,
                snr_bf_db=-120.0,
                sinr_bf_db=-120.0,
                mimo_capacity_gbps=0.0,
                spectral_efficiency_bps_hz=0.0,
                rms_delay_spread_ns=0.0,
            )

        H_rt = build_ray_traced_mimo_channel(
            ray_res, num_tx=cfg.num_tx, num_rx=cfg.num_rx, array_type=cfg.array_type
        )
        strongest_ray = max(ray_res.rays, key=lambda r: abs(r.complex_gain))
        dom_aod = strongest_ray.aod_azimuth_deg

        # Normalize H_rt by physical SISO scale for Beamforming weight computation
        siso_power_w = pt_w * (abs(ray_res.complex_channel_sum) ** 2)
        snr_siso_lin = max(siso_power_w / noise_w, 1e-12)
        snr_siso_db = float(linear_to_db(snr_siso_lin))

        # Construct normalized desired channel vector across Tx antennas from dominant Rx combining
        u, _, _ = np.linalg.svd(H_rt, full_matrices=False)
        h_des_vec = H_rt.conj().T @ u[:, 0]
        h_scale = max(float(np.linalg.norm(h_des_vec)), 1e-20)
        h_des_norm = (h_des_vec / h_scale) * math.sqrt(cfg.num_tx)

        w_bf = compute_beamforming_weights(
            algorithm=cfg.bf_algorithm,
            num_antennas=cfg.num_tx,
            target_azimuth_deg=dom_aod,
            interferer_azimuths_deg=interferer_azimuths_deg,
            array_type=cfg.array_type,
            snr_linear=snr_siso_lin,
            desired_channel=h_des_norm,
        )

        # Effective received power with beamforming across H_rt
        rx_vec = H_rt @ w_bf
        rx_power_bf_w = pt_w * float(np.sum(np.abs(rx_vec) ** 2))
        rx_power_bf_dbm = float(watts_to_dbm(max(rx_power_bf_w, 1e-25)))
        snr_bf_lin = max(rx_power_bf_w / noise_w, 1e-12)
        snr_bf_db = float(linear_to_db(snr_bf_lin))

        # Interference power from interferer angles
        int_w = 0.0
        for az in interferer_azimuths_deg:
            a_i = compute_steering_vector(cfg.num_tx, float(az), 0.0, cfg.array_type)
            proj = float(np.abs(np.vdot(w_bf, math.sqrt(cfg.num_tx) * a_i)) ** 2)
            int_w += 0.25 * siso_power_w * proj
        sinr_bf_db = float(linear_to_db(max(rx_power_bf_w / (int_w + noise_w), 1e-12)))

        # Physical MIMO capacity using H_rt directly: C = B * log2 det(I + (Pt / (Nt * N0)) H_rt H_rt^H)
        cap_bps = compute_mimo_capacity_bps(H_rt, ch_cfg.bandwidth_mhz, pt_w / noise_w)
        bw_hz = ch_cfg.bandwidth_mhz * 1e6

        return IntegratedRayMIMOResult(
            ray_result=ray_res,
            channel_matrix_rt=H_rt,
            bf_weights=w_bf,
            dominant_aod_deg=dom_aod,
            received_power_dbm=rx_power_bf_dbm,
            path_loss_db=ray_res.effective_path_loss_db,
            channel_gain_db=ray_res.channel_gain_db,
            noise_power_dbm=noise_dbm,
            snr_siso_db=snr_siso_db,
            snr_bf_db=snr_bf_db,
            sinr_bf_db=sinr_bf_db,
            mimo_capacity_gbps=cap_bps / 1e9,
            spectral_efficiency_bps_hz=cap_bps / bw_hz,
            rms_delay_spread_ns=ray_res.rms_delay_spread_ns,
        )

    def compare_scenarios(
        self,
        sys_cfg: WirelessSystemConfig,
        rt_mimo_cfg: IntegratedRayMIMOConfig | None = None,
    ) -> pd.DataFrame:
        """Compare 5 standard propagation scenarios with identical RF & array settings."""
        cfg = rt_mimo_cfg or IntegratedRayMIMOConfig()
        scenarios = [
            ("1. Open LoS", WirelessEnvironment3D.from_preset("Open LoS")),
            ("2. Building Obstruction (NLoS)", WirelessEnvironment3D.from_preset("Building Obstruction")),
            ("3. Multiple Reflections", WirelessEnvironment3D.from_preset("Multiple Reflections")),
            ("4. Urban Street Canyon (75 m)", WirelessEnvironment3D.from_preset("Urban Street Canyon")),
            (
                "5. Extended Distance Urban (110 m)",
                WirelessEnvironment3D(
                    tx_position=(5.0, -2.0, 12.0),
                    rx_position=(115.0, 3.0, 1.5),
                    obstacles=WirelessEnvironment3D.from_preset("Urban Street Canyon").obstacles,
                ),
            ),
        ]

        rows = []
        for name, env in scenarios:
            res = self.evaluate_scene(env, sys_cfg, cfg)
            rows.append(
                {
                    "scenario": name,
                    "is_los": res.ray_result.is_los_available,
                    "num_paths": res.ray_result.num_paths,
                    "received_power_dbm": res.received_power_dbm,
                    "path_loss_db": res.path_loss_db,
                    "snr_siso_db": res.snr_siso_db,
                    "snr_bf_db": res.snr_bf_db,
                    "sinr_bf_db": res.sinr_bf_db,
                    "mimo_capacity_gbps": res.mimo_capacity_gbps,
                    "spectral_efficiency_bps_hz": res.spectral_efficiency_bps_hz,
                    "rms_delay_spread_ns": res.rms_delay_spread_ns,
                }
            )
        return pd.DataFrame(rows)
