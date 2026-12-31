"""Integration tests for Phase 1 config, experiments, visualizations, and dashboard imports."""

from __future__ import annotations

import importlib
import math
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.simulation.config import (
    ChannelConfig,
    SimulationRunConfig,
    TransmitterConfig,
    WirelessSystemConfig,
)
from backend.simulation.experiments import run_baseline_experiments
from backend.simulation.runner import run_core_6g_simulation
from backend.visualization.plots_6g import (
    plot_capacity_vs_snr,
    plot_frequency_vs_path_loss,
    plot_path_loss_vs_distance,
    plot_received_power_vs_distance,
    plot_snr_vs_distance,
    plot_spectral_efficiency_vs_snr,
)


def test_yaml_config_and_end_to_end_simulation() -> None:
    """Verify YAML loading, distance/frequency/SNR sweeps, and physical monotonicity."""
    cfg = WirelessSystemConfig.from_yaml()
    result = run_core_6g_simulation(cfg)

    m = result.point_metrics
    assert m.fspl_db > 0.0
    assert m.total_path_loss_db >= m.fspl_db
    assert m.shannon_capacity_gbps > 0.0
    assert math.isclose(
        m.shannon_capacity_gbps * 1e3,
        m.bandwidth_mhz * m.spectral_efficiency_bps_hz,
        rel_tol=1e-9,
    )
    assert len(result.distance_sweep_df) == cfg.simulation.num_samples_sweep
    assert len(result.frequency_sweep_df) == cfg.simulation.num_samples_sweep
    assert len(result.snr_capacity_df) == cfg.simulation.num_samples_sweep

    assert result.distance_sweep_df["total_path_loss_db"].is_monotonic_increasing
    assert result.distance_sweep_df["received_power_dbm"].is_monotonic_decreasing
    assert result.frequency_sweep_df["fspl_db"].is_monotonic_increasing
    assert result.snr_capacity_df["capacity_gbps"].is_monotonic_increasing
    assert result.snr_capacity_df["spectral_efficiency_bps_hz"].is_monotonic_increasing


def test_parameter_changes_update_simulation_and_all_six_figures() -> None:
    """Verify changing frequency/bandwidth/power updates metrics and all 6 Plotly graphs."""
    cfg_low = WirelessSystemConfig(
        transmitter=TransmitterConfig(carrier_frequency_ghz=28.0, tx_power_dbm=20.0),
        channel=ChannelConfig(bandwidth_mhz=500.0, distance_m=50.0),
    )
    cfg_high = WirelessSystemConfig(
        transmitter=TransmitterConfig(carrier_frequency_ghz=140.0, tx_power_dbm=30.0),
        channel=ChannelConfig(bandwidth_mhz=2000.0, distance_m=50.0),
    )

    res_low = run_core_6g_simulation(cfg_low)
    res_high = run_core_6g_simulation(cfg_high)

    assert res_high.point_metrics.fspl_db > res_low.point_metrics.fspl_db
    assert res_high.point_metrics.shannon_capacity_gbps != res_low.point_metrics.shannon_capacity_gbps

    m = res_high.point_metrics
    figs = [
        plot_received_power_vs_distance(res_high.distance_sweep_df, m.distance_m, m.received_power_dbm),
        plot_snr_vs_distance(res_high.distance_sweep_df, m.distance_m, m.snr_db),
        plot_path_loss_vs_distance(
            res_high.distance_sweep_df, m.distance_m, m.fspl_db, m.total_path_loss_db
        ),
        plot_capacity_vs_snr(res_high.snr_capacity_df, m.snr_db, m.shannon_capacity_gbps, m.bandwidth_mhz),
        plot_spectral_efficiency_vs_snr(
            res_high.snr_capacity_df, m.snr_db, m.spectral_efficiency_bps_hz
        ),
        plot_frequency_vs_path_loss(
            res_high.frequency_sweep_df,
            m.carrier_frequency_ghz,
            m.fspl_db,
            m.total_path_loss_db,
            m.distance_m,
        ),
    ]
    for fig in figs:
        assert len(fig.data) >= 2


def test_baseline_experiments_reproducible_and_saved(tmp_path: Path) -> None:
    """Verify baseline experiments produce repeatable calculations and save CSV/JSON files."""
    suite1 = run_baseline_experiments(output_dir=tmp_path / "run1", base_seed=42)
    suite2 = run_baseline_experiments(output_dir=tmp_path / "run2", base_seed=42)

    assert suite1.combined_summary.equals(suite2.combined_summary)
    assert (tmp_path / "run1" / "exp_distance.csv").exists()
    assert (tmp_path / "run1" / "exp_frequency.csv").exists()
    assert (tmp_path / "run1" / "exp_tx_power.csv").exists()
    assert (tmp_path / "run1" / "exp_bandwidth.csv").exists()
    assert (tmp_path / "run1" / "exp_noise_figure.csv").exists()
    assert (tmp_path / "run1" / "all_baseline_experiments.csv").exists()
    assert (tmp_path / "run1" / "baseline_experiments_summary.json").exists()


def test_dashboard_modules_import_cleanly() -> None:
    """Verify all dashboard and backend modules import without errors."""
    modules = [
        "frontend.app",
        "frontend.dashboard.components.sidebar_controls",
        "frontend.dashboard.pages.core_6g_dashboard",
        "backend.simulation.config",
        "backend.simulation.runner",
        "backend.simulation.experiments",
        "backend.visualization.plots_6g",
        "backend.wireless.constants",
        "backend.wireless.channel_model",
        "backend.wireless.system_6g",
    ]
    for mod_name in modules:
        mod = importlib.import_module(mod_name)
        assert mod is not None


def test_invalid_configs_and_missing_yaml_raise() -> None:
    with pytest.raises(ValidationError):
        TransmitterConfig(carrier_frequency_ghz=0.0)
    with pytest.raises(ValidationError):
        ChannelConfig(distance_m=-10.0)
    with pytest.raises(ValidationError):
        ChannelConfig(bandwidth_mhz=0.0)
    with pytest.raises(ValidationError):
        SimulationRunConfig(min_frequency_ghz=200.0, max_frequency_ghz=100.0)
    with pytest.raises(FileNotFoundError):
        WirelessSystemConfig.from_yaml("nonexistent_config_file.yaml")
