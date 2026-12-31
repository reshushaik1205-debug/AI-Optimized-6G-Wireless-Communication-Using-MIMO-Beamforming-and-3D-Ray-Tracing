"""End-to-end integration tests for MIMO+BF, Ray Tracing Integration, AI, Research, and 13-page UI."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from backend.ai_models.dataset_generator import generate_simulation_dataset
from backend.ai_models.models import (
    load_model_bundle,
    preprocess_dataset,
    train_and_evaluate_models,
)
from backend.ai_models.optimizer import AIWirelessOptimizer
from backend.ray_tracing.environment_3d import WirelessEnvironment3D
from backend.ray_tracing.ray_mimo_integration import IntegratedRayMIMOConfig, IntegratedRayTracingEngine
from backend.simulation.config import WirelessSystemConfig
from backend.simulation.research_analysis import run_research_comparison
from backend.wireless.mimo_beamforming import (
    IntegratedMIMOBFEngine,
    build_beamforming_precoder,
    propagate_mimo_beamforming,
)
from frontend.dashboard.components.sidebar_controls import DASHBOARD_PAGES


def test_integrated_mimo_beamforming_y_equals_hws_plus_n() -> None:
    """Verify matrix compatibility, Frobenius normalization, and 4-way fair comparison."""
    cfg = WirelessSystemConfig()
    engine = IntegratedMIMOBFEngine()
    res = engine.run_integrated_comparison(cfg, num_tx=8, num_rx=4, num_streams=4, bf_algorithm="MMSE")

    assert len(res.comparison_df) == 4
    assert res.channel_matrix.shape == (4, 8)
    assert res.precoder_matrix.shape == (8, 4)
    assert np.isclose(np.linalg.norm(res.precoder_matrix, ord="fro"), 1.0, atol=1e-9)

    # Verify dimension mismatch rejection
    bad_W = build_beamforming_precoder(res.channel_matrix, 2, "MMSE", 15.0)
    with pytest.raises(ValueError):
        propagate_mimo_beamforming(
            res.channel_matrix,
            bad_W,
            np.ones((4, 10), dtype=np.complex128),  # 4 != 2 streams
            10.0,
            np.random.default_rng(1),
        )


def test_ray_tracing_mimo_bf_integration_and_5_scenarios() -> None:
    cfg = WirelessSystemConfig()
    rt_engine = IntegratedRayTracingEngine()
    env = WirelessEnvironment3D.from_preset("Urban Street Canyon")
    res = rt_engine.evaluate_scene(env, cfg, IntegratedRayMIMOConfig(num_tx=8, num_rx=4))
    assert res.channel_matrix_rt.shape == (4, 8)
    assert res.mimo_capacity_gbps > 0.0

    scen_df = rt_engine.compare_scenarios(cfg, IntegratedRayMIMOConfig(num_tx=8, num_rx=4))
    assert len(scen_df) == 5
    assert scen_df.iloc[0]["mimo_capacity_gbps"] > 0.0


def test_end_to_end_ai_dataset_training_optimization_and_research(tmp_path: Path) -> None:
    """Test complete Prompt 10-12 pipeline: dataset -> preprocess -> 3 ML models -> AI opt -> 6-stage study."""
    ds_path = tmp_path / "ai_dataset.csv"
    model_path = tmp_path / "ai_bundle.pkl"
    research_dir = tmp_path / "research"

    df = generate_simulation_dataset(num_samples=45, seed=42, save_path=ds_path)
    assert len(df) == 45
    assert ds_path.exists()

    splits = preprocess_dataset(df, seed=42)
    assert splits.X_train.shape[1] == 11
    assert splits.y_train.shape[1] == 3

    bundle = train_and_evaluate_models(df, seed=42, save_path=model_path)
    assert model_path.exists()
    assert len(bundle.metrics_df) == 3

    loaded = load_model_bundle(model_path)
    assert loaded.best_model_name == bundle.best_model_name

    # Invalid raw features must raise ValueError
    with pytest.raises(ValueError):
        loaded.predict_raw_features(np.array([[np.nan] * 11]))

    cfg = WirelessSystemConfig()
    env = WirelessEnvironment3D.from_preset("Urban Street Canyon")
    opt = AIWirelessOptimizer(bundle=loaded)
    rep = opt.optimize_scene(
        env=env,
        sys_cfg=cfg,
        num_tx=8,
        num_rx=4,
        objective="Maximize Spectral Efficiency",
        power_bounds_dbm=(10.0, 33.0),
        angle_bounds_deg=(-75.0, 75.0),
    )
    assert -75.0 <= rep.ai_result.beam_angle_deg <= 75.0
    assert 10.0 <= rep.ai_result.tx_power_dbm <= 33.0
    assert len(rep.comparison_df) == 4

    suite = run_research_comparison(cfg, bundle=loaded, num_trials=2, output_dir=research_dir)
    assert len(suite.summary_stats_df) == 6
    assert (research_dir / "statistical_summary.csv").exists()
    assert (research_dir / "research_metadata.json").exists()


def test_all_13_streamlit_pages_render_without_exceptions() -> None:
    """Verify all 13 pages in the complete Streamlit app render cleanly."""
    assert len(DASHBOARD_PAGES) == 13
    app_path = Path(__file__).resolve().parents[2] / "frontend" / "app.py"
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception

    for page_name in DASHBOARD_PAGES:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Page {page_name!r} raised exception: {at.exception}"
