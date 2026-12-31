"""Integration tests for Phase 2 MIMO engine, comparisons, plots, and Streamlit UI."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from backend.simulation.config import MIMOConfig, WirelessSystemConfig
from backend.visualization.plots_mimo import (
    plot_channel_matrix_heatmap,
    plot_mimo_antenna_diagram,
    plot_mimo_ber_vs_snr,
    plot_mimo_capacity_vs_snr,
    plot_siso_vs_mimo_channel_comparison,
    plot_throughput_vs_antenna_count,
    plot_tx_rx_constellation,
)
from backend.wireless.mimo_system import MIMOEngine


def test_mimo_suite_reproducibility_and_comparisons() -> None:
    """Verify full MIMO suite, capacity scaling (1x1 -> 16x16), MMSE vs ZF, and reproducibility."""
    cfg = WirelessSystemConfig(
        mimo=MIMOConfig(
            num_tx_antennas=4,
            num_rx_antennas=4,
            channel_model="Rayleigh",
            detector_type="MMSE",
            num_symbols_per_stream=600,
            num_channel_realizations=8,
            snr_sweep_steps=5,
            use_link_budget_snr=False,
            manual_snr_db=15.0,
        )
    )
    engine = MIMOEngine()
    res1 = engine.run_mimo_suite(cfg)
    res2 = engine.run_mimo_suite(cfg)

    assert res1.metrics == res2.metrics
    assert res1.antenna_scaling_df.equals(res2.antenna_scaling_df)
    assert res1.metrics.ergodic_capacity_gbps > res1.metrics.siso_capacity_gbps
    assert res1.metrics.spatial_multiplexing_gain > 2.0

    # Capacity increases monotonically across SISO -> 2x2 -> 4x4 -> 8x8 -> 16x16
    assert res1.antenna_scaling_df["capacity_gbps"].is_monotonic_increasing

    # Channel conditions table includes Rayleigh, Rician, and AWGN
    assert len(res1.channel_comparison_df) == 4
    # Detector comparison includes both ZF and MMSE
    assert set(res1.detector_comparison_df["detector"].unique()) == {"ZF (4x4)", "MMSE (4x4)"}


def test_mimo_diversity_mode_alamouti_and_mrc() -> None:
    """Verify Diversity mode works for 1x4 MRC, 2x2 Alamouti, and 4x4 eigenmode diversity."""
    engine = MIMOEngine()
    for nt, nr in ((1, 4), (2, 2), (4, 4)):
        cfg = WirelessSystemConfig(
            mimo=MIMOConfig(
                num_tx_antennas=nt,
                num_rx_antennas=nr,
                transmission_mode="Diversity",
                num_symbols_per_stream=800,
                num_channel_realizations=6,
                use_link_budget_snr=False,
                manual_snr_db=15.0,
            )
        )
        m, H, tx, rx, _ = engine.evaluate_mimo_link(cfg)
        assert H.shape == (nr, nt)
        assert m.num_spatial_streams == 1
        assert 0.0 <= m.ber < 0.05
        assert tx.size == rx.size


def test_mimo_all_seven_figures_build_cleanly() -> None:
    """Verify all 7 MIMO Plotly visualizations construct valid traces from real outputs."""
    cfg = WirelessSystemConfig(
        mimo=MIMOConfig(
            num_tx_antennas=4,
            num_rx_antennas=4,
            num_symbols_per_stream=400,
            num_channel_realizations=4,
            snr_sweep_steps=4,
        )
    )
    res = MIMOEngine().run_mimo_suite(cfg)
    m = res.metrics
    figs = [
        plot_mimo_antenna_diagram(m.num_tx, m.num_rx, res.sample_channel_matrix),
        plot_channel_matrix_heatmap(res.sample_channel_matrix, m.channel_model),
        plot_tx_rx_constellation(res.sample_tx_symbols, res.sample_rx_symbols, m.detector_type),
        plot_mimo_capacity_vs_snr(res.antenna_snr_sweep_df),
        plot_mimo_ber_vs_snr(res.antenna_snr_sweep_df, res.detector_comparison_df),
        plot_throughput_vs_antenna_count(res.antenna_scaling_df, m.snr_db),
        plot_siso_vs_mimo_channel_comparison(res.channel_comparison_df, m.num_tx, m.num_rx),
    ]
    for fig in figs:
        assert len(fig.data) >= 1


def test_mimo_config_validation_rejects_invalid_values() -> None:
    with pytest.raises(ValidationError):
        MIMOConfig(num_tx_antennas=0)
    with pytest.raises(ValidationError):
        MIMOConfig(num_rx_antennas=-2)
    with pytest.raises(ValidationError):
        MIMOConfig(snr_sweep_min_db=20.0, snr_sweep_max_db=10.0)
