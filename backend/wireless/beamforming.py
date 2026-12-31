"""Module 3: Antenna Array Modeling and Advanced Beamforming Algorithms.

Supports Uniform Linear Arrays (ULA) and Uniform Planar Arrays (UPA) with:
    1. Conventional Beamforming (matched steering vector)
    2. Phase-Shift Beamforming (quantized analog phase-shifter codebook)
    3. Maximum Ratio Transmission (MRT)
    4. Zero-Forcing (ZF) multi-user interference-nulling beamforming
    5. Minimum Mean Square Error (MMSE) regularized multi-user beamforming

Modelling Assumptions:
    - Far-field planar wavefront propagation across array elements.
    - Ideal omnidirectional isotropic array elements unless Tx/Rx gain is applied.
    - Half-wavelength default spacing (d = 0.5 * lambda) avoids spatial grating lobes
      over [-90, +90] degrees; configurable spacing allows studying grating lobes.
    - Total transmit power across active beamforming weights is normalized (||w||_2 = 1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from backend.wireless.channel_model import _validate_positive_scalar, compute_wavelength_m
from backend.wireless.constants import db_to_linear, dbm_to_watts, linear_to_db
from backend.wireless.mimo_channel import validate_antenna_count

VALID_ARRAY_TYPES = ("ULA", "UPA")
VALID_BF_ALGORITHMS = (
    "Without Beamforming",
    "Conventional",
    "Phase-Shift",
    "MRT",
    "Zero-Forcing",
    "MMSE",
)


@dataclass(frozen=True)
class BeamPatternMetrics:
    """Radiation pattern and link-quality metrics for a beamforming weight vector."""

    algorithm: str
    array_type: str
    num_antennas: int
    spacing_wavelengths: float
    target_azimuth_deg: float
    target_elevation_deg: float
    main_lobe_azimuth_deg: float
    beamwidth_3db_deg: float
    sidelobe_level_db: float
    array_gain_db: float
    desired_signal_power_dbm: float
    interference_power_dbm: float
    sinr_db: float
    snr_db: float


@dataclass(frozen=True)
class BeamformingResult:
    """Complete beamforming evaluation including polar/Cartesian patterns and comparisons."""

    metrics: BeamPatternMetrics
    weights: np.ndarray
    angles_deg: np.ndarray
    array_factor_db: np.ndarray
    comparison_df: pd.DataFrame
    all_patterns_df: pd.DataFrame


def _infer_upa_grid(num_antennas: int) -> tuple[int, int]:
    """Factor num_antennas into balanced (n_x, n_y) planar array dimensions."""
    n = validate_antenna_count(num_antennas, "num_antennas")
    root = int(math.isqrt(n))
    for nx in range(root, 0, -1):
        if n % nx == 0:
            return nx, n // nx
    return 1, n


def compute_steering_vector(
    num_antennas: int,
    azimuth_deg: float,
    elevation_deg: float = 0.0,
    array_type: str = "ULA",
    spacing_wavelengths: float = 0.5,
) -> np.ndarray:
    """Compute unit-norm array steering vector a(theta, phi) of shape (num_antennas,).

    For ULA along x-axis:
        a_m(theta) = exp(j * 2*pi * d_lambda * m * sin(theta)) / sqrt(N)
    For UPA in x-z plane:
        a_{mx, mz}(theta, phi) = exp(j * 2*pi * d_lambda * (mx*sin(theta)*cos(phi) + mz*sin(phi))) / sqrt(N)
    """
    n = validate_antenna_count(num_antennas, "num_antennas")
    if array_type not in VALID_ARRAY_TYPES:
        raise ValueError(f"array_type must be one of {VALID_ARRAY_TYPES}, got {array_type!r}.")
    d_lam = _validate_positive_scalar(spacing_wavelengths, "spacing_wavelengths")
    if isinstance(azimuth_deg, bool) or not math.isfinite(float(azimuth_deg)):
        raise ValueError(f"azimuth_deg must be finite, got {azimuth_deg}.")
    if isinstance(elevation_deg, bool) or not math.isfinite(float(elevation_deg)):
        raise ValueError(f"elevation_deg must be finite, got {elevation_deg}.")

    az = math.radians(float(azimuth_deg))
    el = math.radians(float(elevation_deg))

    if array_type == "ULA":
        idx = np.arange(n, dtype=float)
        phase = 2.0 * math.pi * d_lam * idx * math.sin(az)
        return np.exp(1j * phase) / math.sqrt(n)

    nx, nz = _infer_upa_grid(n)
    ix = np.arange(nx, dtype=float)[:, None]
    iz = np.arange(nz, dtype=float)[None, :]
    phase = 2.0 * math.pi * d_lam * (ix * math.sin(az) * math.cos(el) + iz * math.sin(el))
    return (np.exp(1j * phase).ravel()) / math.sqrt(n)


def compute_beamforming_weights(
    algorithm: str,
    num_antennas: int,
    target_azimuth_deg: float,
    target_elevation_deg: float = 0.0,
    interferer_azimuths_deg: list[float] | tuple[float, ...] = (-35.0, 40.0),
    array_type: str = "ULA",
    spacing_wavelengths: float = 0.5,
    snr_linear: float = 100.0,
    desired_channel: np.ndarray | None = None,
    phase_bits: int = 4,
) -> np.ndarray:
    """Compute unit-norm transmit beamforming weight vector w of shape (num_antennas,)."""
    n = validate_antenna_count(num_antennas, "num_antennas")
    if algorithm not in VALID_BF_ALGORITHMS:
        raise ValueError(f"Unsupported algorithm {algorithm!r}. Expected {VALID_BF_ALGORITHMS}.")
    if phase_bits < 1:
        raise ValueError(f"phase_bits must be >= 1, got {phase_bits}.")

    a_des = compute_steering_vector(
        n, target_azimuth_deg, target_elevation_deg, array_type, spacing_wavelengths
    )

    if algorithm == "Without Beamforming":
        # Single isotropic / omnidirectional feed (only antenna 0 active) -> 0 dB array gain
        w = np.zeros(n, dtype=np.complex128)
        w[0] = 1.0 + 0.0j
        return w

    if algorithm == "Conventional":
        return a_des

    if algorithm == "Phase-Shift":
        # Quantized RF phase-shifter codebook (equal-gain analog beamforming)
        phases = np.angle(a_des)
        levels = 2 ** phase_bits
        step = (2.0 * math.pi) / levels
        q_phases = np.round(phases / step) * step
        return np.exp(1j * q_phases) / math.sqrt(n)

    h_des = desired_channel if desired_channel is not None else (math.sqrt(n) * a_des)
    if h_des.shape != (n,):
        raise ValueError(f"desired_channel must have shape ({n},), got {h_des.shape}.")

    if algorithm == "MRT":
        norm = float(np.linalg.norm(h_des))
        return (h_des / norm) if norm > 1e-12 else a_des

    # Multi-user channel columns C = [h_des, h_int_1, ...], shape (N, K), so C^H w = e_0
    valid_ints = [float(ang) for ang in interferer_azimuths_deg if abs(float(ang) - target_azimuth_deg) > 1.0]
    cols = [h_des]
    for int_az in valid_ints[: max(0, n - 1)]:
        a_int = compute_steering_vector(
            n, int_az, target_elevation_deg, array_type, spacing_wavelengths
        )
        cols.append(math.sqrt(n) * a_int)
    c_mat = np.column_stack(cols)  # shape (N, K)

    if algorithm == "Zero-Forcing":
        # W = C (C^H C)^(-1), column 0 satisfies h_des^H w = 1 and h_int^H w = 0
        gram = c_mat.conj().T @ c_mat + 1e-10 * np.eye(c_mat.shape[1], dtype=np.complex128)
        w_all = c_mat @ np.linalg.inv(gram)
        w = w_all[:, 0]
        norm = float(np.linalg.norm(w))
        return (w / norm) if norm > 1e-12 else a_des

    # MMSE Beamforming: W = (C C^H + (K / SNR) I)^(-1) C
    snr_val = max(float(snr_linear), 1e-6)
    reg = c_mat.shape[1] / snr_val
    mat = c_mat @ c_mat.conj().T + reg * np.eye(n, dtype=np.complex128)
    w_all = np.linalg.solve(mat, c_mat)
    w = w_all[:, 0]
    norm = float(np.linalg.norm(w))
    return (w / norm) if norm > 1e-12 else a_des


def compute_array_factor(
    weights: np.ndarray,
    num_antennas: int,
    angles_deg: np.ndarray | None = None,
    elevation_deg: float = 0.0,
    array_type: str = "ULA",
    spacing_wavelengths: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute complex array response and normalized power pattern (dB) across azimuth angles.

    Returns (angles_deg, power_linear_gain, power_db_normalized).
    Note: power_linear_gain = |w^H * sqrt(N) * a(theta)|^2 gives directivity gain up to N.
    """
    n = validate_antenna_count(num_antennas, "num_antennas")
    if weights.shape != (n,):
        raise ValueError(f"weights must have shape ({n},), got {weights.shape}.")
    grid = np.linspace(-90.0, 90.0, 721) if angles_deg is None else np.asarray(angles_deg, dtype=float)
    if grid.size == 0:
        raise ValueError("angles_deg must not be empty.")

    # Vectorized steering matrix A of shape (N, M) for M angles
    d_lam = _validate_positive_scalar(spacing_wavelengths, "spacing_wavelengths")
    az_rad = np.radians(grid)
    el_rad = math.radians(float(elevation_deg))

    if array_type == "ULA":
        idx = np.arange(n, dtype=float)[:, None]
        phases = 2.0 * math.pi * d_lam * idx * np.sin(az_rad)[None, :]
        steering_mat = np.exp(1j * phases)
    elif array_type == "UPA":
        nx, nz = _infer_upa_grid(n)
        ix = np.arange(nx, dtype=float)[:, None, None]
        iz = np.arange(nz, dtype=float)[None, :, None]
        phases = 2.0 * math.pi * d_lam * (
            ix * np.sin(az_rad)[None, None, :] * math.cos(el_rad) + iz * math.sin(el_rad)
        )
        steering_mat = np.exp(1j * phases).reshape(n, grid.size)
    else:
        raise ValueError(f"Unsupported array_type {array_type!r}.")

    # Normalize weights to ||w|| = 1; isotropic reference has gain = 1 (0 dB)
    response = weights.conj() @ steering_mat
    power_gain = np.abs(response) ** 2
    max_gain = max(float(np.max(power_gain)), 1e-12)
    power_db_norm = 10.0 * np.log10(np.maximum(power_gain / max_gain, 1e-6))
    return grid, power_gain, power_db_norm


def analyze_beam_pattern(
    angles_deg: np.ndarray,
    power_gain: np.ndarray,
    power_db_norm: np.ndarray,
    target_azimuth_deg: float,
) -> tuple[float, float, float, float]:
    """Extract (main_lobe_deg, hpbw_3db_deg, sidelobe_level_db, array_gain_db)."""
    peak_idx = int(np.argmax(power_gain))
    main_lobe_deg = float(angles_deg[peak_idx])

    # Target direction gain
    target_idx = int(np.argmin(np.abs(angles_deg - target_azimuth_deg)))
    target_gain = max(float(power_gain[target_idx]), 1e-12)
    array_gain_db = float(linear_to_db(target_gain))

    # Half-Power Beamwidth (-3 dB around main peak)
    above_3db = np.where(power_db_norm >= -3.0)[0]
    if above_3db.size <= 1 or above_3db.size == angles_deg.size:
        hpbw_deg = float(angles_deg[-1] - angles_deg[0])
    else:
        # Contiguous region containing peak_idx
        left = peak_idx
        while left > 0 and power_db_norm[left - 1] >= -3.0:
            left -= 1
        right = peak_idx
        while right < angles_deg.size - 1 and power_db_norm[right + 1] >= -3.0:
            right += 1
        hpbw_deg = float(angles_deg[right] - angles_deg[left])

    # Side-lobe level: peak outside main lobe (beyond first null or +/- max(hpbw, 8 deg))
    exclusion_half = max(hpbw_deg * 1.2, 6.0)
    outside_mask = np.abs(angles_deg - main_lobe_deg) > exclusion_half
    if np.any(outside_mask):
        sll_db = float(np.max(power_db_norm[outside_mask]))
    else:
        sll_db = -30.0

    return main_lobe_deg, hpbw_deg, sll_db, array_gain_db


class BeamformingEngine:
    """Evaluates and compares single- and multi-user beamforming algorithms."""

    def evaluate_beamforming(
        self,
        algorithm: str = "MMSE",
        num_antennas: int = 8,
        array_type: str = "ULA",
        spacing_wavelengths: float = 0.5,
        carrier_frequency_ghz: float = 140.0,
        target_azimuth_deg: float = 20.0,
        target_elevation_deg: float = 0.0,
        interferer_azimuths_deg: list[float] | tuple[float, ...] = (-35.0, 45.0),
        tx_power_dbm: float = 23.0,
        path_loss_db: float = 109.0,
        noise_power_dbm: float = -77.0,
        phase_bits: int = 4,
    ) -> BeamformingResult:
        """Compute beamforming weights, radiation pattern, SINR, and algorithm comparison."""
        _ = compute_wavelength_m(carrier_frequency_ghz)
        pt_w = float(dbm_to_watts(tx_power_dbm))
        pl_lin = float(db_to_linear(path_loss_db))
        noise_w = float(dbm_to_watts(noise_power_dbm))
        base_snr_lin = (pt_w / pl_lin) / noise_w

        def _eval_one(algo_name: str) -> tuple[BeamPatternMetrics, np.ndarray, np.ndarray, np.ndarray]:
            w = compute_beamforming_weights(
                algorithm=algo_name,
                num_antennas=num_antennas,
                target_azimuth_deg=target_azimuth_deg,
                target_elevation_deg=target_elevation_deg,
                interferer_azimuths_deg=interferer_azimuths_deg,
                array_type=array_type,
                spacing_wavelengths=spacing_wavelengths,
                snr_linear=base_snr_lin,
                phase_bits=phase_bits,
            )
            angles, power_gain, power_db_norm = compute_array_factor(
                w,
                num_antennas=num_antennas,
                elevation_deg=target_elevation_deg,
                array_type=array_type,
                spacing_wavelengths=spacing_wavelengths,
            )
            main_deg, hpbw_deg, sll_db, gain_db = analyze_beam_pattern(
                angles, power_gain, power_db_norm, target_azimuth_deg
            )

            # Evaluate desired signal power and residual interference power at interferer angles
            a_des = compute_steering_vector(
                num_antennas, target_azimuth_deg, target_elevation_deg, array_type, spacing_wavelengths
            )
            des_gain = float(np.abs(np.vdot(w, math.sqrt(num_antennas) * a_des)) ** 2)
            des_rx_w = (pt_w / pl_lin) * des_gain

            int_rx_w = 0.0
            for int_az in interferer_azimuths_deg:
                a_int = compute_steering_vector(
                    num_antennas, float(int_az), target_elevation_deg, array_type, spacing_wavelengths
                )
                int_gain = float(np.abs(np.vdot(w, math.sqrt(num_antennas) * a_int)) ** 2)
                # Assume interferer experiences comparable link budget (-6 dB relative power)
                int_rx_w += 0.25 * (pt_w / pl_lin) * int_gain

            snr_db = float(linear_to_db(max(des_rx_w / noise_w, 1e-12)))
            sinr_db = float(linear_to_db(max(des_rx_w / (int_rx_w + noise_w), 1e-12)))
            des_dbm = 10.0 * math.log10(max(des_rx_w, 1e-20)) + 30.0
            int_dbm = 10.0 * math.log10(max(int_rx_w, 1e-20)) + 30.0

            m = BeamPatternMetrics(
                algorithm=algo_name,
                array_type=array_type,
                num_antennas=num_antennas,
                spacing_wavelengths=spacing_wavelengths,
                target_azimuth_deg=target_azimuth_deg,
                target_elevation_deg=target_elevation_deg,
                main_lobe_azimuth_deg=main_deg,
                beamwidth_3db_deg=hpbw_deg,
                sidelobe_level_db=sll_db,
                array_gain_db=gain_db,
                desired_signal_power_dbm=des_dbm,
                interference_power_dbm=int_dbm,
                sinr_db=sinr_db,
                snr_db=snr_db,
            )
            return m, w, angles, power_db_norm

        selected_metrics, selected_w, angles_deg, selected_pattern_db = _eval_one(algorithm)

        comp_rows: list[dict[str, float | str]] = []
        pattern_dict: dict[str, np.ndarray] = {"angle_deg": angles_deg}
        for algo_name in VALID_BF_ALGORITHMS:
            m_algo, _, _, pat_db = _eval_one(algo_name)
            pattern_dict[algo_name] = pat_db
            comp_rows.append(
                {
                    "algorithm": algo_name,
                    "main_lobe_deg": m_algo.main_lobe_azimuth_deg,
                    "beamwidth_3db_deg": m_algo.beamwidth_3db_deg,
                    "sidelobe_level_db": m_algo.sidelobe_level_db,
                    "array_gain_db": m_algo.array_gain_db,
                    "snr_db": m_algo.snr_db,
                    "sinr_db": m_algo.sinr_db,
                    "desired_rx_dbm": m_algo.desired_signal_power_dbm,
                    "interference_rx_dbm": m_algo.interference_power_dbm,
                }
            )

        return BeamformingResult(
            metrics=selected_metrics,
            weights=selected_w,
            angles_deg=angles_deg,
            array_factor_db=selected_pattern_db,
            comparison_df=pd.DataFrame(comp_rows),
            all_patterns_df=pd.DataFrame(pattern_dict),
        )
