"""Module 1: Core 6G Wireless Communication System Engine."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from backend.simulation.config import WirelessSystemConfig
from backend.wireless.channel_model import (
    compute_atmospheric_attenuation_db_per_km,
    compute_channel_gain_db,
    compute_distance_dependent_path_loss_db,
    compute_free_space_path_loss_db,
    compute_received_power_dbm,
    compute_shannon_capacity_bps,
    compute_snr_db,
    compute_spectral_efficiency_bps_hz,
    compute_thermal_noise_power_dbm,
    compute_thermal_noise_power_watts,
    compute_wavelength_m,
    simulate_awgn_transmission,
)
from backend.wireless.constants import REFERENCE_DISTANCE_M, db_to_linear, dbm_to_watts, watts_to_dbm


@dataclass(frozen=True)
class LinkMetrics:
    """Computed physical-layer link budget and capacity metrics for a single operating point."""

    carrier_frequency_ghz: float
    wavelength_mm: float
    distance_m: float
    bandwidth_mhz: float
    tx_power_dbm: float
    fspl_db: float
    atmospheric_loss_db: float
    total_path_loss_db: float
    propagation_gain_db: float
    effective_channel_gain_db: float
    effective_channel_gain_linear: float
    noise_power_dbm: float
    noise_power_watts: float
    received_power_dbm: float
    received_power_watts: float
    snr_db: float
    snr_linear: float
    spectral_efficiency_bps_hz: float
    shannon_capacity_bps: float
    shannon_capacity_mbps: float
    shannon_capacity_gbps: float
    empirical_rx_power_dbm: float
    empirical_snr_db: float
    empirical_qpsk_ber: float
    theoretical_qpsk_ber: float


class SixGWirelessEngine:
    """Encapsulates single-point link evaluation and vectorized parametric sweeps."""

    def evaluate_point_link(self, config: WirelessSystemConfig) -> LinkMetrics:
        """Compute all analytical link metrics and empirical AWGN transmission results."""
        tx = config.transmitter
        rx = config.receiver
        ch = config.channel

        wavelength_m = float(compute_wavelength_m(tx.carrier_frequency_ghz))
        fspl_db = float(compute_free_space_path_loss_db(ch.distance_m, tx.carrier_frequency_ghz))
        atm_coeff_db_km = (
            float(compute_atmospheric_attenuation_db_per_km(tx.carrier_frequency_ghz))
            if ch.include_atmospheric_loss
            else 0.0
        )
        atm_loss_db = atm_coeff_db_km * (ch.distance_m / 1000.0)
        # Reuse fspl_db when n == 2.0 to avoid duplicate path-loss computation
        if math.isclose(ch.path_loss_exponent, 2.0, rel_tol=0.0, abs_tol=1e-12):
            total_pl_db = fspl_db + atm_loss_db
        else:
            pl_ref = float(compute_free_space_path_loss_db(REFERENCE_DISTANCE_M, tx.carrier_frequency_ghz))
            total_pl_db = (
                pl_ref
                + 10.0 * ch.path_loss_exponent * math.log10(ch.distance_m / REFERENCE_DISTANCE_M)
                + atm_loss_db
            )

        prop_gain_db, eff_gain_db = compute_channel_gain_db(
            path_loss_db=total_pl_db,
            tx_antenna_gain_dbi=tx.tx_antenna_gain_dbi,
            rx_antenna_gain_dbi=rx.rx_antenna_gain_dbi,
        )
        eff_gain_lin = float(db_to_linear(eff_gain_db))

        noise_w = compute_thermal_noise_power_watts(
            bandwidth_mhz=ch.bandwidth_mhz,
            noise_figure_db=rx.noise_figure_db,
            temperature_k=rx.temperature_k,
        )
        noise_dbm = float(watts_to_dbm(noise_w))

        rx_power_dbm = float(
            compute_received_power_dbm(
                tx_power_dbm=tx.tx_power_dbm,
                path_loss_db=total_pl_db,
                tx_antenna_gain_dbi=tx.tx_antenna_gain_dbi,
                rx_antenna_gain_dbi=rx.rx_antenna_gain_dbi,
            )
        )
        rx_power_w = float(dbm_to_watts(rx_power_dbm))

        snr_db = float(compute_snr_db(rx_power_dbm, noise_dbm))
        snr_lin = float(db_to_linear(snr_db))

        eta = float(compute_spectral_efficiency_bps_hz(snr_lin))
        cap_bps = float(compute_shannon_capacity_bps(ch.bandwidth_mhz, snr_lin))

        awgn_stats = simulate_awgn_transmission(
            tx_power_watts=float(dbm_to_watts(tx.tx_power_dbm)),
            effective_channel_gain_linear=eff_gain_lin,
            noise_power_watts=noise_w,
            num_symbols=config.simulation.num_awgn_symbols,
            seed=config.simulation.random_seed,
        )

        return LinkMetrics(
            carrier_frequency_ghz=tx.carrier_frequency_ghz,
            wavelength_mm=wavelength_m * 1e3,
            distance_m=ch.distance_m,
            bandwidth_mhz=ch.bandwidth_mhz,
            tx_power_dbm=tx.tx_power_dbm,
            fspl_db=fspl_db,
            atmospheric_loss_db=atm_loss_db,
            total_path_loss_db=total_pl_db,
            propagation_gain_db=float(prop_gain_db),
            effective_channel_gain_db=float(eff_gain_db),
            effective_channel_gain_linear=eff_gain_lin,
            noise_power_dbm=noise_dbm,
            noise_power_watts=noise_w,
            received_power_dbm=rx_power_dbm,
            received_power_watts=rx_power_w,
            snr_db=snr_db,
            snr_linear=snr_lin,
            spectral_efficiency_bps_hz=eta,
            shannon_capacity_bps=cap_bps,
            shannon_capacity_mbps=cap_bps / 1e6,
            shannon_capacity_gbps=cap_bps / 1e9,
            empirical_rx_power_dbm=awgn_stats["empirical_rx_power_dbm"],
            empirical_snr_db=awgn_stats["empirical_snr_db"],
            empirical_qpsk_ber=awgn_stats["empirical_qpsk_ber"],
            theoretical_qpsk_ber=awgn_stats["theoretical_qpsk_ber"],
        )

    def _build_link_sweep_dataframe(
        self,
        config: WirelessSystemConfig,
        fspl_arr: np.ndarray,
        total_pl_arr: np.ndarray,
        index_col_name: str,
        index_values: np.ndarray,
        extra_cols: dict[str, np.ndarray] | None = None,
    ) -> pd.DataFrame:
        """Shared vectorized helper to build distance or frequency sweep DataFrames."""
        tx = config.transmitter
        rx = config.receiver
        ch = config.channel

        prop_gain_arr, eff_gain_arr = compute_channel_gain_db(
            path_loss_db=total_pl_arr,
            tx_antenna_gain_dbi=tx.tx_antenna_gain_dbi,
            rx_antenna_gain_dbi=rx.rx_antenna_gain_dbi,
        )
        noise_dbm = compute_thermal_noise_power_dbm(
            bandwidth_mhz=ch.bandwidth_mhz,
            noise_figure_db=rx.noise_figure_db,
            temperature_k=rx.temperature_k,
        )
        rx_power_arr = compute_received_power_dbm(
            tx_power_dbm=tx.tx_power_dbm,
            path_loss_db=total_pl_arr,
            tx_antenna_gain_dbi=tx.tx_antenna_gain_dbi,
            rx_antenna_gain_dbi=rx.rx_antenna_gain_dbi,
        )
        snr_db_arr = compute_snr_db(rx_power_arr, noise_dbm)
        snr_lin_arr = db_to_linear(snr_db_arr)
        eta_arr = compute_spectral_efficiency_bps_hz(snr_lin_arr)
        cap_bps_arr = compute_shannon_capacity_bps(ch.bandwidth_mhz, snr_lin_arr)

        data: dict[str, np.ndarray] = {index_col_name: index_values}
        if extra_cols:
            data.update(extra_cols)
        data.update(
            {
                "fspl_db": fspl_arr,
                "total_path_loss_db": total_pl_arr,
                "propagation_gain_db": prop_gain_arr,
                "effective_gain_db": eff_gain_arr,
                "received_power_dbm": rx_power_arr,
                "snr_db": snr_db_arr,
                "spectral_efficiency_bps_hz": eta_arr,
                "capacity_gbps": cap_bps_arr / 1e9,
            }
        )
        return pd.DataFrame(data)

    def sweep_distance(self, config: WirelessSystemConfig) -> pd.DataFrame:
        """Sweep Tx-Rx distance and compute path loss, Rx power, SNR, and capacity."""
        sim = config.simulation
        tx = config.transmitter
        ch = config.channel

        distances = np.linspace(sim.min_distance_m, sim.max_distance_m, sim.num_samples_sweep)
        fspl_arr = compute_free_space_path_loss_db(distances, tx.carrier_frequency_ghz)
        total_pl_arr = compute_distance_dependent_path_loss_db(
            distance_m=distances,
            carrier_frequency_ghz=tx.carrier_frequency_ghz,
            path_loss_exponent=ch.path_loss_exponent,
            include_atmospheric_loss=ch.include_atmospheric_loss,
        )
        return self._build_link_sweep_dataframe(
            config=config,
            fspl_arr=fspl_arr,
            total_pl_arr=total_pl_arr,
            index_col_name="distance_m",
            index_values=distances,
        )

    def sweep_frequency(self, config: WirelessSystemConfig) -> pd.DataFrame:
        """Sweep carrier frequency (GHz) at fixed distance and compute path loss & capacity."""
        sim = config.simulation
        ch = config.channel

        frequencies_ghz = np.linspace(
            sim.min_frequency_ghz, sim.max_frequency_ghz, sim.num_samples_sweep
        )
        wavelengths_mm = compute_wavelength_m(frequencies_ghz) * 1e3
        fspl_arr = compute_free_space_path_loss_db(ch.distance_m, frequencies_ghz)
        atm_coeff_arr = (
            compute_atmospheric_attenuation_db_per_km(frequencies_ghz)
            if ch.include_atmospheric_loss
            else np.zeros_like(frequencies_ghz)
        )
        total_pl_arr = compute_distance_dependent_path_loss_db(
            distance_m=ch.distance_m,
            carrier_frequency_ghz=frequencies_ghz,
            path_loss_exponent=ch.path_loss_exponent,
            include_atmospheric_loss=ch.include_atmospheric_loss,
        )
        return self._build_link_sweep_dataframe(
            config=config,
            fspl_arr=fspl_arr,
            total_pl_arr=total_pl_arr,
            index_col_name="frequency_ghz",
            index_values=frequencies_ghz,
            extra_cols={
                "wavelength_mm": wavelengths_mm,
                "atmospheric_loss_db_per_km": atm_coeff_arr,
            },
        )

    def sweep_snr_capacity(self, config: WirelessSystemConfig) -> pd.DataFrame:
        """Sweep SNR (dB) and compute Shannon capacity and spectral efficiency."""
        ch = config.channel
        snr_db_arr = np.linspace(
            ch.snr_sweep_min_db,
            ch.snr_sweep_max_db,
            config.simulation.num_samples_sweep,
        )
        snr_lin_arr = db_to_linear(snr_db_arr)
        eta_arr = compute_spectral_efficiency_bps_hz(snr_lin_arr)
        cap_bps_arr = compute_shannon_capacity_bps(ch.bandwidth_mhz, snr_lin_arr)

        return pd.DataFrame(
            {
                "snr_db": snr_db_arr,
                "snr_linear": snr_lin_arr,
                "spectral_efficiency_bps_hz": eta_arr,
                "capacity_gbps": cap_bps_arr / 1e9,
            }
        )
