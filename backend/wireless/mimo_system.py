"""Module 2: MIMO Transmission, Detection (ZF/MMSE), Diversity, and Capacity Comparisons."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from backend.simulation.config import WirelessSystemConfig
from backend.wireless.constants import db_to_linear, linear_to_db
from backend.wireless.mimo_channel import (
    analyze_mimo_channel,
    apply_mimo_channel,
    compute_mimo_capacity_bps,
    generate_mimo_channel_matrix,
    validate_antenna_count,
)
from backend.wireless.system_6g import SixGWirelessEngine


@dataclass(frozen=True)
class MIMOMetrics:
    """Computed MIMO performance metrics for a given configuration."""

    num_tx: int
    num_rx: int
    num_spatial_streams: int
    channel_model: str
    transmission_mode: str
    detector_type: str
    snr_db: float
    received_power_dbm: float
    bandwidth_mhz: float
    ergodic_capacity_bps: float
    ergodic_capacity_gbps: float
    spectral_efficiency_bps_hz: float
    siso_capacity_gbps: float
    siso_spectral_efficiency_bps_hz: float
    spatial_multiplexing_gain: float
    ber: float
    effective_throughput_gbps: float
    avg_channel_gain_linear: float
    condition_number: float


@dataclass(frozen=True)
class MIMOSimulationResult:
    """Complete MIMO simulation payload including visualizable matrices and comparisons."""

    metrics: MIMOMetrics
    sample_channel_matrix: np.ndarray
    sample_tx_symbols: np.ndarray
    sample_rx_symbols: np.ndarray
    singular_values: np.ndarray
    antenna_snr_sweep_df: pd.DataFrame
    detector_comparison_df: pd.DataFrame
    channel_comparison_df: pd.DataFrame
    antenna_scaling_df: pd.DataFrame


def _generate_qpsk_symbols(
    num_streams: int,
    num_symbols: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate unit-energy Gray-coded QPSK symbols of shape (num_streams, num_symbols)."""
    bits = rng.integers(0, 2, size=(num_streams, num_symbols, 2))
    i_comp = 1.0 - 2.0 * bits[:, :, 0]
    q_comp = 1.0 - 2.0 * bits[:, :, 1]
    symbols = (i_comp + 1j * q_comp) / math.sqrt(2.0)
    return bits, symbols.astype(np.complex128)


def _demodulate_qpsk(rx_symbols: np.ndarray) -> np.ndarray:
    """Hard-decision Gray QPSK demodulator returning bit array of shape (..., 2)."""
    bits_i = (np.real(rx_symbols) < 0.0).astype(int)
    bits_q = (np.imag(rx_symbols) < 0.0).astype(int)
    return np.stack((bits_i, bits_q), axis=-1)


def _validate_detector_inputs(H: np.ndarray, y: np.ndarray) -> tuple[int, int]:
    if not isinstance(H, np.ndarray) or H.ndim != 2 or H.size == 0:
        raise ValueError("H must be a non-empty 2D array.")
    if not isinstance(y, np.ndarray) or y.ndim not in (1, 2):
        raise ValueError("y must be a 1D or 2D array.")
    nr, nt = H.shape
    if y.shape[0] != nr:
        raise ValueError(f"Row mismatch: H has {nr} Rx antennas, y has {y.shape[0]} rows.")
    if not (np.all(np.isfinite(H)) and np.all(np.isfinite(y))):
        raise ValueError("Inputs H and y must contain only finite entries.")
    return nr, nt


def zf_detect(H: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Zero-Forcing (ZF) linear MIMO detector: x_hat = (H^H H)^(-1) H^H y.

    Uses SVD-based pseudo-inverse for numerical stability and requires Nr >= Nt.
    """
    nr, nt = _validate_detector_inputs(H, y)
    if nr < nt:
        raise ValueError(
            f"Zero-Forcing detection requires num_rx >= num_tx (got {nr} < {nt})."
        )
    w_zf = np.linalg.pinv(H, rcond=1e-10)
    return w_zf @ y


def mmse_detect(
    H: np.ndarray,
    y: np.ndarray,
    noise_var: float,
    signal_power_per_stream: float | None = None,
) -> np.ndarray:
    """Minimum Mean Square Error (MMSE) linear MIMO detector.

    Formula:
        W_MMSE = (H^H H + (noise_var / P_stream) * I_Nt)^(-1) H^H
    """
    _, nt = _validate_detector_inputs(H, y)
    if isinstance(noise_var, bool) or not math.isfinite(float(noise_var)) or float(noise_var) < 0.0:
        raise ValueError(f"noise_var must be finite and >= 0, got {noise_var}.")
    p_stream = (1.0 / nt) if signal_power_per_stream is None else float(signal_power_per_stream)
    if p_stream <= 0.0 or not math.isfinite(p_stream):
        raise ValueError(f"signal_power_per_stream must be > 0, got {signal_power_per_stream}.")

    reg = max(float(noise_var) / p_stream, 1e-12)
    gram = H.conj().T @ H + reg * np.eye(nt, dtype=np.complex128)
    rhs = H.conj().T @ y
    return np.linalg.solve(gram, rhs)


def _simulate_diversity_slot(
    H: np.ndarray,
    snr_linear: float,
    num_symbols: int,
    rng: np.random.Generator,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Simulate Diversity transmission (MRC for 1xNr, Alamouti STBC for 2xNr, SVD MRT otherwise)."""
    nr, nt = H.shape
    # Make num_symbols even for Alamouti pairing
    n_sym = num_symbols if num_symbols % 2 == 0 else num_symbols + 1
    tx_bits, tx_sym = _generate_qpsk_symbols(1, n_sym, rng)
    s = tx_sym[0]  # shape (n_sym,)

    if nt == 1:
        # SIMO Maximal Ratio Combining (MRC): y = h * s + n -> s_hat = (h^H y) / ||h||^2
        x = s[None, :]
        y, _, _ = apply_mimo_channel(H, x, snr_linear, rng)
        h_vec = H[:, 0]
        norm_sq = max(float(np.vdot(h_vec, h_vec).real), 1e-12)
        s_hat = (h_vec.conj() @ y) / norm_sq
    elif nt == 2:
        # Exact Alamouti 2 x Nr Space-Time Block Code (rate 1, diversity 2*Nr)
        s1 = s[0::2]
        s2 = s[1::2]
        n_pairs = s1.size
        # Slot 1: [s1, s2]^T / sqrt(2); Slot 2: [-s2*, s1*]^T / sqrt(2)
        x_slot1 = np.vstack((s1, s2)) / math.sqrt(2.0)
        x_slot2 = np.vstack((-np.conj(s2), np.conj(s1))) / math.sqrt(2.0)
        y1, _, _ = apply_mimo_channel(H, x_slot1, snr_linear, rng)
        y2, _, _ = apply_mimo_channel(H, x_slot2, snr_linear, rng)

        h1 = H[:, 0][:, None]
        h2 = H[:, 1][:, None]
        gain_sum = max(float(np.sum(np.abs(H) ** 2)), 1e-12)
        # Linear Alamouti combining
        s1_hat = np.sum(np.conj(h1) * y1 + h2 * np.conj(y2), axis=0) * math.sqrt(2.0) / gain_sum
        s2_hat = np.sum(np.conj(h2) * y1 - h1 * np.conj(y2), axis=0) * math.sqrt(2.0) / gain_sum
        s_hat = np.empty(n_sym, dtype=np.complex128)
        s_hat[0::2] = s1_hat
        s_hat[1::2] = s2_hat
        _ = n_pairs
    else:
        # General Nt x Nr SVD dominant-eigenmode transmit/receive diversity (MRT + MRC)
        u, singular_vals, vh = np.linalg.svd(H, full_matrices=False)
        v1 = vh[0, :].conj()[:, None]  # Nt x 1 precoder
        u1 = u[:, 0]                   # Nr receive combiner
        sigma1 = max(float(singular_vals[0]), 1e-12)
        x = v1 @ s[None, :]
        y, _, _ = apply_mimo_channel(H, x, snr_linear, rng)
        s_hat = (u1.conj() @ y) / sigma1

    rx_bits = _demodulate_qpsk(s_hat[None, :])
    ber = float(np.mean(tx_bits != rx_bits))
    return ber, s, s_hat


class MIMOEngine:
    """Core MIMO simulation engine integrated with Phase 1 RF link budgets."""

    def __init__(self) -> None:
        self._sixg_engine = SixGWirelessEngine()

    def evaluate_mimo_link(
        self,
        config: WirelessSystemConfig,
        num_tx: int | None = None,
        num_rx: int | None = None,
        channel_model: str | None = None,
        detector_type: str | None = None,
        transmission_mode: str | None = None,
        snr_db_override: float | None = None,
        k_factor_db: float | None = None,
        seed_offset: int = 0,
    ) -> tuple[MIMOMetrics, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate MIMO ergodic capacity, BER, and sample Tx/Rx signals."""
        mimo_cfg = config.mimo
        nt = validate_antenna_count(num_tx if num_tx is not None else mimo_cfg.num_tx_antennas, "num_tx")
        nr = validate_antenna_count(num_rx if num_rx is not None else mimo_cfg.num_rx_antennas, "num_rx")
        ch_model = channel_model or mimo_cfg.channel_model
        det = detector_type or mimo_cfg.detector_type
        tx_mode = transmission_mode or mimo_cfg.transmission_mode
        k_db = mimo_cfg.rician_k_factor_db if k_factor_db is None else float(k_factor_db)

        link_metrics = self._sixg_engine.evaluate_point_link(config)
        if snr_db_override is not None:
            snr_db = float(snr_db_override)
        elif mimo_cfg.use_link_budget_snr:
            snr_db = link_metrics.snr_db
        else:
            snr_db = mimo_cfg.manual_snr_db

        snr_lin = float(db_to_linear(snr_db))
        bw_mhz = config.channel.bandwidth_mhz
        rng = np.random.default_rng(config.simulation.random_seed + seed_offset)

        n_realizations = 1 if ch_model == "AWGN" else mimo_cfg.num_channel_realizations
        n_sym = mimo_cfg.num_symbols_per_stream
        n_streams = min(nt, nr) if tx_mode == "Spatial Multiplexing" else 1

        capacities_bps: list[float] = []
        bers: list[float] = []
        siso_caps_bps: list[float] = []
        gains: list[float] = []
        conds: list[float] = []

        sample_H = np.empty((nr, nt), dtype=np.complex128)
        sample_tx = np.empty(1, dtype=np.complex128)
        sample_rx = np.empty(1, dtype=np.complex128)
        sample_sv = np.empty(min(nr, nt), dtype=float)

        for idx in range(n_realizations):
            H = generate_mimo_channel_matrix(nr, nt, ch_model, k_factor_db=k_db, rng=rng)
            cap_bps = compute_mimo_capacity_bps(H, bw_mhz, snr_lin)
            capacities_bps.append(cap_bps)

            h_siso = generate_mimo_channel_matrix(1, 1, ch_model, k_factor_db=k_db, rng=rng)
            siso_caps_bps.append(compute_mimo_capacity_bps(h_siso, bw_mhz, snr_lin))

            h_stats = analyze_mimo_channel(H)
            gains.append(float(h_stats["avg_element_gain_linear"]))
            if math.isfinite(float(h_stats["condition_number"])):
                conds.append(float(h_stats["condition_number"]))

            if tx_mode == "Spatial Multiplexing":
                # Activate n_streams = min(nt, nr) streams with normalized total Tx power = 1
                h_active = H[:, :n_streams]
                tx_bits, tx_sym_unit = _generate_qpsk_symbols(n_streams, n_sym, rng)
                x = tx_sym_unit / math.sqrt(n_streams)
                y, _, noise_var = apply_mimo_channel(h_active, x, snr_lin, rng)

                if det == "ZF":
                    x_hat = zf_detect(h_active, y)
                else:
                    x_hat = mmse_detect(
                        h_active, y, noise_var=noise_var, signal_power_per_stream=1.0 / n_streams
                    )
                s_hat = x_hat * math.sqrt(n_streams)
                rx_bits = _demodulate_qpsk(s_hat)
                ber_val = float(np.mean(tx_bits != rx_bits))
                tx_flat = tx_sym_unit.ravel()
                rx_flat = s_hat.ravel()
            else:
                ber_val, tx_flat, rx_flat = _simulate_diversity_slot(H, snr_lin, n_sym, rng)

            bers.append(ber_val)
            if idx == 0:
                sample_H = H
                sample_tx = tx_flat[: min(600, tx_flat.size)]
                sample_rx = rx_flat[: min(600, rx_flat.size)]
                sample_sv = np.asarray(h_stats["singular_values"], dtype=float)

        ergodic_cap_bps = float(np.mean(capacities_bps))
        siso_cap_bps = float(np.mean(siso_caps_bps))
        bw_hz = bw_mhz * 1e6
        se = ergodic_cap_bps / bw_hz
        siso_se = siso_cap_bps / bw_hz
        avg_ber = float(np.mean(bers))
        # Goodput reflects Shannon capacity weighted by (1 - BER) or QPSK net data throughput
        qpsk_raw_rate_bps = n_streams * 2.0 * bw_hz
        eff_throughput_gbps = min(ergodic_cap_bps, qpsk_raw_rate_bps) * (1.0 - avg_ber) / 1e9
        sm_gain = (ergodic_cap_bps / siso_cap_bps) if siso_cap_bps > 0 else float(n_streams)

        metrics = MIMOMetrics(
            num_tx=nt,
            num_rx=nr,
            num_spatial_streams=n_streams,
            channel_model=ch_model,
            transmission_mode=tx_mode,
            detector_type=det,
            snr_db=snr_db,
            received_power_dbm=link_metrics.received_power_dbm,
            bandwidth_mhz=bw_mhz,
            ergodic_capacity_bps=ergodic_cap_bps,
            ergodic_capacity_gbps=ergodic_cap_bps / 1e9,
            spectral_efficiency_bps_hz=se,
            siso_capacity_gbps=siso_cap_bps / 1e9,
            siso_spectral_efficiency_bps_hz=siso_se,
            spatial_multiplexing_gain=sm_gain,
            ber=avg_ber,
            effective_throughput_gbps=eff_throughput_gbps,
            avg_channel_gain_linear=float(np.mean(gains)),
            condition_number=float(np.mean(conds)) if conds else float("inf"),
        )
        return metrics, sample_H, sample_tx, sample_rx, sample_sv

    def run_mimo_suite(self, config: WirelessSystemConfig) -> MIMOSimulationResult:
        """Run single-point MIMO simulation plus SISO/MIMO, ZF/MMSE, and channel comparisons."""
        # Reduce Monte Carlo repetitions slightly for multi-curve sweep responsiveness
        sweep_cfg = config.model_copy(
            update={
                "mimo": config.mimo.model_copy(
                    update={
                        "num_channel_realizations": min(config.mimo.num_channel_realizations, 10),
                        "num_symbols_per_stream": min(config.mimo.num_symbols_per_stream, 800),
                    }
                )
            }
        )

        metrics, sample_H, sample_tx, sample_rx, sample_sv = self.evaluate_mimo_link(config)

        snr_grid = np.linspace(
            config.mimo.snr_sweep_min_db,
            config.mimo.snr_sweep_max_db,
            config.mimo.snr_sweep_steps,
        )
        standard_configs = [("SISO (1x1)", 1, 1), ("2x2 MIMO", 2, 2), ("4x4 MIMO", 4, 4), ("8x8 MIMO", 8, 8), ("16x16 MIMO", 16, 16)]

        # 1. Antenna configs vs SNR
        snr_rows: list[dict[str, float | str | int]] = []
        for label, nt, nr in standard_configs:
            for s_idx, snr_val in enumerate(snr_grid):
                m_pt, _, _, _, _ = self.evaluate_mimo_link(
                    sweep_cfg,
                    num_tx=nt,
                    num_rx=nr,
                    snr_db_override=float(snr_val),
                    seed_offset=1000 + nt * 100 + s_idx,
                )
                snr_rows.append(
                    {
                        "config_label": label,
                        "antenna_count": nt,
                        "snr_db": float(snr_val),
                        "capacity_gbps": m_pt.ergodic_capacity_gbps,
                        "spectral_efficiency_bps_hz": m_pt.spectral_efficiency_bps_hz,
                        "ber": max(m_pt.ber, 1e-6),
                        "effective_throughput_gbps": m_pt.effective_throughput_gbps,
                    }
                )
        antenna_snr_sweep_df = pd.DataFrame(snr_rows)

        # 2. ZF vs MMSE detector comparison on selected Nt x Nr (if Nr >= Nt, else 4x4)
        det_nt = metrics.num_tx if metrics.num_rx >= metrics.num_tx else 4
        det_nr = metrics.num_rx if metrics.num_rx >= metrics.num_tx else 4
        det_rows: list[dict[str, float | str]] = []
        for det_name in ("ZF", "MMSE"):
            for s_idx, snr_val in enumerate(snr_grid):
                m_det, _, _, _, _ = self.evaluate_mimo_link(
                    sweep_cfg,
                    num_tx=det_nt,
                    num_rx=det_nr,
                    detector_type=det_name,
                    transmission_mode="Spatial Multiplexing",
                    snr_db_override=float(snr_val),
                    seed_offset=3000 + s_idx,
                )
                det_rows.append(
                    {
                        "detector": f"{det_name} ({det_nt}x{det_nr})",
                        "snr_db": float(snr_val),
                        "ber": max(m_det.ber, 1e-6),
                        "effective_throughput_gbps": m_det.effective_throughput_gbps,
                    }
                )
        detector_comparison_df = pd.DataFrame(det_rows)

        # 3. Channel condition comparison at active operating SNR across SISO & active MIMO
        ch_rows: list[dict[str, float | str]] = []
        for ch_name, k_val in (("Rayleigh", 0.0), ("Rician (K=6 dB)", 6.0), ("Rician (K=15 dB)", 15.0), ("AWGN", 0.0)):
            actual_model = "Rician" if ch_name.startswith("Rician") else ch_name
            m_siso, _, _, _, _ = self.evaluate_mimo_link(
                sweep_cfg,
                num_tx=1,
                num_rx=1,
                channel_model=actual_model,
                k_factor_db=k_val,
                snr_db_override=metrics.snr_db,
                seed_offset=5000,
            )
            m_mimo, _, _, _, _ = self.evaluate_mimo_link(
                sweep_cfg,
                num_tx=metrics.num_tx,
                num_rx=metrics.num_rx,
                channel_model=actual_model,
                k_factor_db=k_val,
                snr_db_override=metrics.snr_db,
                seed_offset=5100,
            )
            ch_rows.append(
                {
                    "channel_condition": ch_name,
                    "siso_capacity_gbps": m_siso.ergodic_capacity_gbps,
                    "mimo_capacity_gbps": m_mimo.ergodic_capacity_gbps,
                    "siso_se_bps_hz": m_siso.spectral_efficiency_bps_hz,
                    "mimo_se_bps_hz": m_mimo.spectral_efficiency_bps_hz,
                    "mimo_ber": max(m_mimo.ber, 1e-6),
                }
            )
        channel_comparison_df = pd.DataFrame(ch_rows)

        # 4. Antenna scaling snapshot at active operating SNR
        scale_rows: list[dict[str, float | str | int]] = []
        for label, nt, nr in standard_configs:
            m_sc, _, _, _, _ = self.evaluate_mimo_link(
                sweep_cfg,
                num_tx=nt,
                num_rx=nr,
                snr_db_override=metrics.snr_db,
                seed_offset=6000 + nt,
            )
            scale_rows.append(
                {
                    "config_label": label,
                    "antenna_count": nt,
                    "capacity_gbps": m_sc.ergodic_capacity_gbps,
                    "effective_throughput_gbps": m_sc.effective_throughput_gbps,
                    "spectral_efficiency_bps_hz": m_sc.spectral_efficiency_bps_hz,
                    "spatial_multiplexing_gain": m_sc.spatial_multiplexing_gain,
                    "ber": max(m_sc.ber, 1e-6),
                }
            )
        antenna_scaling_df = pd.DataFrame(scale_rows)

        return MIMOSimulationResult(
            metrics=metrics,
            sample_channel_matrix=sample_H,
            sample_tx_symbols=sample_tx,
            sample_rx_symbols=sample_rx,
            singular_values=sample_sv,
            antenna_snr_sweep_df=antenna_snr_sweep_df,
            detector_comparison_df=detector_comparison_df,
            channel_comparison_df=channel_comparison_df,
            antenna_scaling_df=antenna_scaling_df,
        )
