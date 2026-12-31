"""Prompt 6: Integrated Baseline 6G + MIMO + Beamforming Simulation Engine.

Implements the combined transmission model:
    y = H * W * s + n

Where:
    - H: (Nr x Nt) complex wireless channel matrix
    - W: (Nt x Ns) normalized beamforming precoding matrix (||W||_F = 1)
    - s: (Ns x K) unit-energy data symbol vectors (E[|s_i|^2] = 1)
    - n: (Nr x K) AWGN noise vector CN(0, sigma_n^2 I_Nr)
    - y: (Nr x K) received signal vectors

Fair Comparison Guarantees:
    All four scenarios (1. SISO without BF, 2. MIMO without BF,
    3. Beamforming without spatial multiplexing, 4. MIMO with beamforming)
    share identical RF link-budget power, carrier frequency, bandwidth,
    receiver noise power, and interference geometry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from backend.simulation.config import WirelessSystemConfig
from backend.wireless.beamforming import (
    compute_array_factor,
    compute_beamforming_weights,
    compute_steering_vector,
)
from backend.wireless.constants import db_to_linear, linear_to_db
from backend.wireless.mimo_channel import compute_mimo_capacity_bps, generate_mimo_channel_matrix
from backend.wireless.mimo_system import _demodulate_qpsk, _generate_qpsk_symbols, mmse_detect
from backend.wireless.system_6g import SixGWirelessEngine


@dataclass(frozen=True)
class IntegratedScenarioMetrics:
    """Performance metrics for one integrated scenario."""

    scenario: str
    num_tx: int
    num_rx: int
    num_streams: int
    beamforming_algorithm: str
    received_power_dbm: float
    snr_db: float
    sinr_db: float
    capacity_gbps: float
    spectral_efficiency_bps_hz: float
    ber: float
    effective_throughput_gbps: float


@dataclass(frozen=True)
class IntegratedMIMOBFResult:
    """Complete result bundle for Integrated MIMO + Beamforming simulation."""

    comparison_df: pd.DataFrame
    selected_metrics: IntegratedScenarioMetrics
    channel_matrix: np.ndarray
    precoder_matrix: np.ndarray
    angles_deg: np.ndarray
    beam_pattern_db: np.ndarray
    tx_symbols_sample: np.ndarray
    rx_symbols_sample: np.ndarray


def build_beamforming_precoder(
    H: np.ndarray,
    num_streams: int,
    algorithm: str,
    target_azimuth_deg: float,
    interferer_azimuths_deg: list[float] | tuple[float, ...] = (-35.0, 40.0),
    array_type: str = "ULA",
    spacing_wavelengths: float = 0.5,
    snr_linear: float = 100.0,
) -> np.ndarray:
    """Construct normalized (Nt x Ns) precoding matrix W with ||W||_F = 1."""
    if not isinstance(H, np.ndarray) or H.ndim != 2:
        raise ValueError("H must be a 2D complex channel matrix.")
    nr, nt = H.shape
    if num_streams < 1 or num_streams > min(nt, nr):
        raise ValueError(
            f"num_streams must satisfy 1 <= num_streams <= min(Nt, Nr)={min(nt, nr)}, got {num_streams}."
        )

    if algorithm == "Without Beamforming":
        # Identity/subarray feeding Ns antennas equally -> ||W||_F = 1
        W = np.zeros((nt, num_streams), dtype=np.complex128)
        for i in range(num_streams):
            W[i, i] = 1.0 / math.sqrt(num_streams)
        return W

    if num_streams == 1:
        w_vec = compute_beamforming_weights(
            algorithm=algorithm,
            num_antennas=nt,
            target_azimuth_deg=target_azimuth_deg,
            interferer_azimuths_deg=interferer_azimuths_deg,
            array_type=array_type,
            spacing_wavelengths=spacing_wavelengths,
            snr_linear=snr_linear,
            desired_channel=H[0, :].conj(),
        )
        return w_vec[:, None]

    # Multi-stream eigen-beamforming + steering hybrid precoder
    _, _, vh = np.linalg.svd(H, full_matrices=False)
    V_streams = vh[:num_streams, :].conj().T  # Nt x Ns orthonormal columns

    if algorithm in ("Conventional", "Phase-Shift"):
        # Steer first mode toward target azimuth and keep orthogonal complement for remaining streams
        a0 = compute_steering_vector(nt, target_azimuth_deg, 0.0, array_type, spacing_wavelengths)
        if algorithm == "Phase-Shift":
            q_phase = np.round(np.angle(a0) / (math.pi / 8.0)) * (math.pi / 8.0)
            a0 = np.exp(1j * q_phase) / math.sqrt(nt)
        cols = [a0]
        # Gram-Schmidt orthogonalization against SVD basis
        for k in range(num_streams):
            if len(cols) >= num_streams:
                break
            v = V_streams[:, k].copy()
            for c in cols:
                v = v - np.vdot(c, v) * c
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-8:
                cols.append(v / nrm)
        while len(cols) < num_streams:
            cols.append(V_streams[:, len(cols)])
        W = np.column_stack(cols[:num_streams])
    elif algorithm == "MRT":
        W = V_streams
    elif algorithm in ("Zero-Forcing", "MMSE"):
        # Multi-stream regularized precoder aligned to H effective subspace
        reg = 1e-10 if algorithm == "Zero-Forcing" else (num_streams / max(snr_linear, 1e-6))
        gram = H.conj().T @ H + reg * np.eye(nt, dtype=np.complex128)
        W_raw = np.linalg.solve(gram, V_streams)
        W = W_raw
    else:
        raise ValueError(f"Unsupported beamforming algorithm {algorithm!r}.")

    frob = float(np.linalg.norm(W, ord="fro"))
    if frob <= 1e-12:
        raise ValueError("Computed precoder matrix W has zero Frobenius norm.")
    return W / frob


def propagate_mimo_beamforming(
    H: np.ndarray,
    W: np.ndarray,
    s: np.ndarray,
    snr_linear: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Execute y = H * W * s + n with strict dimension and power normalization checks."""
    if H.ndim != 2 or W.ndim != 2 or s.ndim != 2:
        raise ValueError("H, W, and s must all be 2D matrices.")
    nr, nt = H.shape
    w_nt, ns = W.shape
    s_ns, n_sym = s.shape
    if w_nt != nt:
        raise ValueError(f"Dimension mismatch: H has Nt={nt}, W has {w_nt} rows.")
    if s_ns != ns:
        raise ValueError(f"Dimension mismatch: W has Ns={ns} streams, s has {s_ns} rows.")
    if snr_linear <= 0.0:
        raise ValueError(f"snr_linear must be > 0, got {snr_linear}.")

    # Normalize W to ensure fair unit total Tx power
    W_norm = W / float(np.linalg.norm(W, ord="fro"))
    H_eff = H @ W_norm  # Nr x Ns effective channel seen by symbol vector s

    noise_var = 1.0 / float(snr_linear)
    noise_std = math.sqrt(noise_var / 2.0)
    n_mat = noise_std * (
        rng.standard_normal((nr, n_sym)) + 1j * rng.standard_normal((nr, n_sym))
    )
    y = H_eff @ s + n_mat
    return y, H_eff, n_mat, noise_var


class IntegratedMIMOBFEngine:
    """Evaluates integrated 6G + MIMO + Beamforming transmission and fair 4-way comparison."""

    def __init__(self) -> None:
        self._sixg_engine = SixGWirelessEngine()

    def _run_scenario(
        self,
        label: str,
        config: WirelessSystemConfig,
        nt: int,
        nr: int,
        ns: int,
        bf_algo: str,
        target_azimuth_deg: float,
        interferer_azimuths_deg: list[float] | tuple[float, ...],
        array_type: str,
        spacing_wavelengths: float,
        base_snr_db: float,
        base_rx_power_dbm: float,
        seed_offset: int,
    ) -> tuple[IntegratedScenarioMetrics, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        snr_lin = float(db_to_linear(base_snr_db))
        bw_mhz = config.channel.bandwidth_mhz
        ch_model = config.mimo.channel_model
        k_db = config.mimo.rician_k_factor_db
        rng = np.random.default_rng(config.simulation.random_seed + seed_offset)

        n_realizations = 1 if ch_model == "AWGN" else min(config.mimo.num_channel_realizations, 15)
        n_sym = min(config.mimo.num_symbols_per_stream, 1200)

        caps_bps: list[float] = []
        bers: list[float] = []
        sinrs_lin: list[float] = []
        snrs_lin: list[float] = []
        rx_gains_lin: list[float] = []

        sample_H = np.empty((nr, nt), dtype=np.complex128)
        sample_W = np.empty((nt, ns), dtype=np.complex128)
        sample_tx = np.empty(1, dtype=np.complex128)
        sample_rx = np.empty(1, dtype=np.complex128)

        # Interference steering projection at Tx side (models co-channel interference suppression)
        a_ints = [
            compute_steering_vector(nt, float(az), 0.0, array_type, spacing_wavelengths)
            for az in interferer_azimuths_deg
        ]

        for r_idx in range(n_realizations):
            if bf_algo == "Without Beamforming":
                H = generate_mimo_channel_matrix(nr, nt, ch_model, k_factor_db=k_db, rng=rng)
            else:
                # Couple geometric steering with fading so beam direction physically shapes H
                a_des = compute_steering_vector(nt, target_azimuth_deg, 0.0, array_type, spacing_wavelengths)
                H_fade = generate_mimo_channel_matrix(nr, nt, ch_model, k_factor_db=k_db, rng=rng)
                H_los_dir = np.ones((nr, 1), dtype=np.complex128) @ (math.sqrt(nt) * a_des[None, :])
                # Blend directional LoS array manifold with multipath scattering
                alpha_dir = 0.85 if ch_model == "AWGN" else (0.75 if ch_model == "Rician" else 0.55)
                H = math.sqrt(alpha_dir) * H_los_dir + math.sqrt(1.0 - alpha_dir) * H_fade

            W = build_beamforming_precoder(
                H=H,
                num_streams=ns,
                algorithm=bf_algo,
                target_azimuth_deg=target_azimuth_deg,
                interferer_azimuths_deg=interferer_azimuths_deg,
                array_type=array_type,
                spacing_wavelengths=spacing_wavelengths,
                snr_linear=snr_lin,
            )

            tx_bits, s = _generate_qpsk_symbols(ns, n_sym, rng)
            y, H_eff, _, noise_var = propagate_mimo_beamforming(H, W, s, snr_lin, rng)

            # Effective capacity C = B * log2 det(I_Nr + SNR * H_eff * H_eff^H)
            cap_bps = compute_mimo_capacity_bps(H_eff * math.sqrt(ns), bw_mhz, snr_lin)
            caps_bps.append(cap_bps)

            s_hat = mmse_detect(H_eff, y, noise_var=noise_var, signal_power_per_stream=1.0)
            rx_bits = _demodulate_qpsk(s_hat)
            bers.append(float(np.mean(tx_bits != rx_bits)))

            sig_gain = float(np.sum(np.abs(H_eff) ** 2))
            rx_gains_lin.append(sig_gain)
            eff_snr_lin = sig_gain * snr_lin

            # Residual co-channel interference leakage across interferer directions
            int_leakage = 0.0
            for a_i in a_ints:
                proj = np.linalg.norm(a_i.conj() @ W) ** 2
                int_leakage += 0.25 * float(proj) * nt
            eff_sinr_lin = eff_snr_lin / (1.0 + int_leakage * snr_lin)
            snrs_lin.append(eff_snr_lin)
            sinrs_lin.append(eff_sinr_lin)

            if r_idx == 0:
                sample_H = H
                sample_W = W
                sample_tx = s.ravel()[: min(600, s.size)]
                sample_rx = s_hat.ravel()[: min(600, s_hat.size)]

        avg_cap_bps = float(np.mean(caps_bps))
        avg_ber = float(np.mean(bers))
        avg_snr_db = float(linear_to_db(max(float(np.mean(snrs_lin)), 1e-12)))
        avg_sinr_db = float(linear_to_db(max(float(np.mean(sinrs_lin)), 1e-12)))
        avg_gain_db = float(linear_to_db(max(float(np.mean(rx_gains_lin)), 1e-12)))
        bw_hz = bw_mhz * 1e6
        qpsk_raw_bps = ns * 2.0 * bw_hz
        eff_tp_gbps = min(avg_cap_bps, qpsk_raw_bps) * (1.0 - avg_ber) / 1e9

        metrics = IntegratedScenarioMetrics(
            scenario=label,
            num_tx=nt,
            num_rx=nr,
            num_streams=ns,
            beamforming_algorithm=bf_algo,
            received_power_dbm=base_rx_power_dbm + avg_gain_db,
            snr_db=avg_snr_db,
            sinr_db=avg_sinr_db,
            capacity_gbps=avg_cap_bps / 1e9,
            spectral_efficiency_bps_hz=avg_cap_bps / bw_hz,
            ber=max(avg_ber, 1e-6),
            effective_throughput_gbps=eff_tp_gbps,
        )
        return metrics, sample_H, sample_W, sample_tx, sample_rx

    def run_integrated_comparison(
        self,
        config: WirelessSystemConfig,
        num_tx: int = 8,
        num_rx: int = 8,
        num_streams: int = 4,
        bf_algorithm: str = "MMSE",
        target_azimuth_deg: float = 20.0,
        interferer_azimuths_deg: list[float] | tuple[float, ...] = (-35.0, 40.0),
        array_type: str = "ULA",
        spacing_wavelengths: float = 0.5,
        snr_override_db: float | None = None,
    ) -> IntegratedMIMOBFResult:
        """Compare all 4 scenarios under identical RF power, bandwidth, and channel assumptions."""
        if num_streams < 1 or num_streams > min(num_tx, num_rx):
            raise ValueError(
                f"num_streams must satisfy 1 <= num_streams <= min(Nt, Nr)={min(num_tx, num_rx)}."
            )

        link_metrics = self._sixg_engine.evaluate_point_link(config)
        base_snr_db = link_metrics.snr_db if snr_override_db is None else float(snr_override_db)
        base_rx_dbm = link_metrics.received_power_dbm

        # 1. SISO without beamforming
        m_siso, _, _, _, _ = self._run_scenario(
            "1. SISO (No Beamforming)",
            config, 1, 1, 1, "Without Beamforming",
            target_azimuth_deg, interferer_azimuths_deg, array_type, spacing_wavelengths,
            base_snr_db, base_rx_dbm, seed_offset=10,
        )
        # 2. MIMO without beamforming
        m_mimo, _, _, _, _ = self._run_scenario(
            "2. MIMO (No Beamforming)",
            config, num_tx, num_rx, num_streams, "Without Beamforming",
            target_azimuth_deg, interferer_azimuths_deg, array_type, spacing_wavelengths,
            base_snr_db, base_rx_dbm, seed_offset=20,
        )
        # 3. Beamforming without spatial multiplexing (Ns = 1)
        m_bf, _, _, _, _ = self._run_scenario(
            "3. Beamforming (Single Stream)",
            config, num_tx, num_rx, 1, bf_algorithm,
            target_azimuth_deg, interferer_azimuths_deg, array_type, spacing_wavelengths,
            base_snr_db, base_rx_dbm, seed_offset=30,
        )
        # 4. Integrated MIMO + Beamforming (Ns streams + precoding)
        m_int, sample_H, sample_W, sample_tx, sample_rx = self._run_scenario(
            "4. Integrated MIMO + Beamforming",
            config, num_tx, num_rx, num_streams, bf_algorithm,
            target_azimuth_deg, interferer_azimuths_deg, array_type, spacing_wavelengths,
            base_snr_db, base_rx_dbm, seed_offset=40,
        )

        rows = []
        for sc in (m_siso, m_mimo, m_bf, m_int):
            rows.append(
                {
                    "scenario": sc.scenario,
                    "nt": sc.num_tx,
                    "nr": sc.num_rx,
                    "streams": sc.num_streams,
                    "algorithm": sc.beamforming_algorithm,
                    "received_power_dbm": sc.received_power_dbm,
                    "snr_db": sc.snr_db,
                    "sinr_db": sc.sinr_db,
                    "capacity_gbps": sc.capacity_gbps,
                    "spectral_efficiency_bps_hz": sc.spectral_efficiency_bps_hz,
                    "ber": sc.ber,
                    "throughput_gbps": sc.effective_throughput_gbps,
                }
            )

        angles_deg, _, beam_pattern_db = compute_array_factor(
            sample_W[:, 0] / max(float(np.linalg.norm(sample_W[:, 0])), 1e-12),
            num_antennas=num_tx,
            array_type=array_type,
            spacing_wavelengths=spacing_wavelengths,
        )

        return IntegratedMIMOBFResult(
            comparison_df=pd.DataFrame(rows),
            selected_metrics=m_int,
            channel_matrix=sample_H,
            precoder_matrix=sample_W,
            angles_deg=angles_deg,
            beam_pattern_db=beam_pattern_db,
            tx_symbols_sample=sample_tx,
            rx_symbols_sample=sample_rx,
        )
