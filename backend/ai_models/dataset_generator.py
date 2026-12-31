"""Prompt 10: Simulation-Driven AI Dataset Generator for 6G Wireless Optimization.

Generates genuine training/validation/test samples by running the 3D Ray Tracer,
MIMO channel builder, and Beamforming evaluator across diverse geometries,
frequencies, antenna counts, and interference angles.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from backend.ray_tracing.environment_3d import BuildingObstacle, WirelessEnvironment3D
from backend.ray_tracing.ray_mimo_integration import build_ray_traced_mimo_channel
from backend.ray_tracing.ray_tracer import RayTracer3D
from backend.wireless.beamforming import compute_beamforming_weights, compute_steering_vector
from backend.wireless.channel_model import compute_thermal_noise_power_watts
from backend.wireless.constants import dbm_to_watts, linear_to_db
from backend.wireless.mimo_channel import compute_mimo_capacity_bps

DEFAULT_DATASET_PATH = (
    Path(__file__).resolve().parents[2] / "datasets" / "raw" / "ai_wireless_dataset.csv"
)

FEATURE_COLUMNS = [
    "distance_m",
    "carrier_frequency_ghz",
    "bandwidth_mhz",
    "num_tx",
    "num_rx",
    "is_los",
    "num_paths",
    "ray_path_loss_db",
    "dominant_aod_deg",
    "rms_delay_spread_ns",
    "interferer_azimuth_deg",
]

TARGET_COLUMNS = [
    "optimal_beam_angle_deg",
    "optimal_tx_power_dbm",
    "optimal_spectral_efficiency_bps_hz",
]


def evaluate_candidate_configuration(
    H_rt: np.ndarray,
    num_tx: int,
    bandwidth_mhz: float,
    noise_watts: float,
    siso_power_per_watt_tx: float,
    beam_angle_deg: float,
    tx_power_dbm: float,
    interferer_azimuth_deg: float,
    power_penalty_weight: float = 0.08,
) -> tuple[float, float, float, float]:
    """Evaluate exact physics metrics for a candidate (beam_angle, tx_power_dbm).

    Returns (objective_score, spectral_efficiency_bps_hz, sinr_db, throughput_gbps).
    """
    pt_w = float(dbm_to_watts(tx_power_dbm))
    snr_siso_lin = max((pt_w * siso_power_per_watt_tx) / noise_watts, 1e-12)

    u, _, _ = np.linalg.svd(H_rt, full_matrices=False)
    h_des = H_rt.conj().T @ u[:, 0]
    h_nrm = max(float(np.linalg.norm(h_des)), 1e-20)
    h_des_unit = (h_des / h_nrm) * math.sqrt(num_tx)

    # Blend steered vector toward candidate angle with MMSE interference nulling
    a_steer = compute_steering_vector(num_tx, beam_angle_deg, 0.0, "ULA", 0.5)
    h_effective_target = 0.65 * (math.sqrt(num_tx) * a_steer) + 0.35 * h_des_unit
    w = compute_beamforming_weights(
        algorithm="MMSE",
        num_antennas=num_tx,
        target_azimuth_deg=beam_angle_deg,
        interferer_azimuths_deg=(interferer_azimuth_deg,),
        array_type="ULA",
        snr_linear=snr_siso_lin,
        desired_channel=h_effective_target,
    )

    rx_sig_w = pt_w * float(np.sum(np.abs(H_rt @ w) ** 2))
    a_int = compute_steering_vector(num_tx, interferer_azimuth_deg, 0.0, "ULA", 0.5)
    int_proj = float(np.abs(np.vdot(w, math.sqrt(num_tx) * a_int)) ** 2)
    rx_int_w = 0.25 * pt_w * siso_power_per_watt_tx * int_proj

    sinr_lin = max(rx_sig_w / (rx_int_w + noise_watts), 1e-12)
    sinr_db = float(linear_to_db(sinr_lin))

    # Effective MIMO + Beamforming capacity using ray-traced channel
    cap_bps = compute_mimo_capacity_bps(H_rt, bandwidth_mhz, pt_w / noise_watts)
    se_mimo = cap_bps / (bandwidth_mhz * 1e6)
    se_beam = math.log2(1.0 + sinr_lin)
    se_combined = 0.5 * se_mimo + 0.5 * se_beam
    throughput_gbps = (se_combined * bandwidth_mhz * 1e6) / 1e9

    # Energy-aware utility balancing spectral efficiency and transmit power
    objective = se_combined - power_penalty_weight * (tx_power_dbm - 10.0)
    return float(objective), float(se_combined), sinr_db, float(throughput_gbps)


def generate_simulation_dataset(
    num_samples: int = 180,
    seed: int = 42,
    save_path: Path | str | None = DEFAULT_DATASET_PATH,
) -> pd.DataFrame:
    """Generate a simulation-evaluated dataset for AI wireless optimization."""
    if num_samples < 20:
        raise ValueError(f"num_samples must be >= 20, got {num_samples}.")

    rng = np.random.default_rng(seed)
    tracer = RayTracer3D()

    freq_choices = [28.0, 60.0, 100.0, 140.0, 220.0]
    bw_choices = [400.0, 1000.0, 2000.0]
    ant_choices = [(4, 2), (4, 4), (8, 4), (8, 8)]

    candidate_angles_offset = np.linspace(-25.0, 25.0, 11)
    candidate_powers_dbm = np.linspace(12.0, 32.0, 9)

    rows: list[dict[str, float]] = []
    attempts = 0
    max_attempts = num_samples * 4

    while len(rows) < num_samples and attempts < max_attempts:
        attempts += 1
        rx_x = float(rng.uniform(25.0, 95.0))
        rx_y = float(rng.uniform(-12.0, 12.0))
        rx_z = float(rng.uniform(1.2, 2.5))
        tx_z = float(rng.uniform(6.0, 14.0))

        # Mix LoS and obstructed NLoS scenarios
        obstacles = [
            BuildingObstacle("North Wall", 55.0, 17.0, 50.0, 8.0, 22.0, "Glass"),
            BuildingObstacle("South Wall", 55.0, -17.0, 50.0, 8.0, 22.0, "Concrete"),
        ]
        if rng.random() < 0.45:
            obs_x = float(rng.uniform(22.0, max(24.0, rx_x - 8.0)))
            obs_y = float(rng.uniform(-4.0, 4.0))
            obstacles.append(BuildingObstacle("Blocker", obs_x, obs_y, 7.0, 9.0, 16.0, "Concrete"))

        env = WirelessEnvironment3D(
            tx_position=(10.0, 0.0, tx_z),
            rx_position=(rx_x, rx_y, rx_z),
            obstacles=obstacles,
        )

        f_ghz = float(freq_choices[int(rng.integers(0, len(freq_choices)))])
        bw_mhz = float(bw_choices[int(rng.integers(0, len(bw_choices)))])
        nt, nr = ant_choices[int(rng.integers(0, len(ant_choices)))]
        interferer_az = float(rng.choice([-45.0, -30.0, 30.0, 45.0]))

        ray_res = tracer.trace(
            env=env,
            carrier_frequency_ghz=f_ghz,
            tx_power_dbm=20.0,
            max_reflection_order=1,
            include_atmospheric_loss=True,
        )
        if not ray_res.has_valid_path:
            continue

        H_rt = build_ray_traced_mimo_channel(ray_res, num_tx=nt, num_rx=nr, array_type="ULA")
        noise_w = compute_thermal_noise_power_watts(bw_mhz, noise_figure_db=7.0, temperature_k=290.0)
        siso_gain_lin = abs(ray_res.complex_channel_sum) ** 2
        strongest_ray = max(ray_res.rays, key=lambda r: abs(r.complex_gain))
        dom_aod = strongest_ray.aod_azimuth_deg

        # Exhaustive mathematical grid evaluation for ground-truth optimal label
        best_obj = -1e18
        best_angle = dom_aod
        best_power = 23.0
        best_se = 0.0

        for d_ang in candidate_angles_offset:
            cand_ang = float(np.clip(dom_aod + d_ang, -75.0, 75.0))
            for cand_pwr in candidate_powers_dbm:
                obj, se_val, _, _ = evaluate_candidate_configuration(
                    H_rt=H_rt,
                    num_tx=nt,
                    bandwidth_mhz=bw_mhz,
                    noise_watts=noise_w,
                    siso_power_per_watt_tx=siso_gain_lin,
                    beam_angle_deg=cand_ang,
                    tx_power_dbm=float(cand_pwr),
                    interferer_azimuth_deg=interferer_az,
                )
                if obj > best_obj:
                    best_obj = obj
                    best_angle = cand_ang
                    best_power = float(cand_pwr)
                    best_se = se_val

        rows.append(
            {
                "distance_m": env.distance_3d_m(),
                "carrier_frequency_ghz": f_ghz,
                "bandwidth_mhz": bw_mhz,
                "num_tx": float(nt),
                "num_rx": float(nr),
                "is_los": 1.0 if ray_res.is_los_available else 0.0,
                "num_paths": float(ray_res.num_paths),
                "ray_path_loss_db": ray_res.effective_path_loss_db,
                "dominant_aod_deg": dom_aod,
                "rms_delay_spread_ns": ray_res.rms_delay_spread_ns,
                "interferer_azimuth_deg": interferer_az,
                "optimal_beam_angle_deg": best_angle,
                "optimal_tx_power_dbm": best_power,
                "optimal_spectral_efficiency_bps_hz": best_se,
            }
        )

    df = pd.DataFrame(rows)
    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
    return df
