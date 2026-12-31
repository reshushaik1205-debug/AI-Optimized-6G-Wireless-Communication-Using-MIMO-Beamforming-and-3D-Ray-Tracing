"""End-to-end simulation runner for Phase 1 core 6G wireless baseline."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from backend.simulation.config import WirelessSystemConfig
from backend.wireless.system_6g import LinkMetrics, SixGWirelessEngine


@dataclass(frozen=True)
class Core6GSimulationResult:
    """Container holding validated config, point metrics, and sweep dataframes."""

    config: WirelessSystemConfig
    point_metrics: LinkMetrics
    distance_sweep_df: pd.DataFrame
    frequency_sweep_df: pd.DataFrame
    snr_capacity_df: pd.DataFrame
    assumptions: dict[str, str]


def run_core_6g_simulation(config: WirelessSystemConfig) -> Core6GSimulationResult:
    """Execute the core 6G link evaluation and parametric sweeps."""
    engine = SixGWirelessEngine()
    point_metrics = engine.evaluate_point_link(config)
    distance_sweep_df = engine.sweep_distance(config)
    frequency_sweep_df = engine.sweep_frequency(config)
    snr_capacity_df = engine.sweep_snr_capacity(config)

    assumptions = {
        "standardized_models": (
            "Friis Free-Space Path Loss (FSPL), k_B * T * B * NF thermal noise floor, "
            "complex AWGN baseband QPSK link, and Shannon-Hartley channel capacity."
        ),
        "illustrative_assumptions": (
            "Sub-THz carrier frequencies (e.g., 140 GHz), wideband 1 GHz single-carrier "
            "flat-fading approximation, configurable log-distance path-loss exponent n >= 1.5, "
            "and a smooth simplified atmospheric attenuation trend (not full ITU-R P.676)."
        ),
        "scope_note": (
            "Phase 1 baseline SISO AWGN link only. Massive MIMO, beamforming, 3D ray tracing, "
            "and AI optimization will be integrated in upcoming phases."
        ),
    }

    return Core6GSimulationResult(
        config=config,
        point_metrics=point_metrics,
        distance_sweep_df=distance_sweep_df,
        frequency_sweep_df=frequency_sweep_df,
        snr_capacity_df=snr_capacity_df,
        assumptions=assumptions,
    )
