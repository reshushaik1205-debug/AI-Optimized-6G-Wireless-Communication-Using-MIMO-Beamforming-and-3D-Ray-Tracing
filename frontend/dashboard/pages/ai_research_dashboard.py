"""Streamlit pages for AI Model Training, AI Optimization, Performance Analysis, and Reports."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from backend.ai_models.dataset_generator import DEFAULT_DATASET_PATH, generate_simulation_dataset
from backend.ai_models.models import (
    DEFAULT_MODEL_BUNDLE_PATH,
    TrainedAIModelBundle,
    load_model_bundle,
    train_and_evaluate_models,
)
from backend.ai_models.optimizer import AIWirelessOptimizer, VALID_OBJECTIVES
from backend.simulation.config import WirelessSystemConfig
from backend.simulation.research_analysis import DEFAULT_RESEARCH_RESULTS_DIR, run_research_comparison
from backend.visualization.plots_ai import (
    plot_ai_model_metrics,
    plot_ai_optimization_comparison,
    plot_mlp_training_curves,
    plot_research_los_nlos,
    plot_research_stage_comparison,
)
from backend.visualization.plots_mimo import (
    plot_mimo_ber_vs_snr,
    plot_mimo_capacity_vs_snr,
    plot_throughput_vs_antenna_count,
)
from frontend.dashboard.pages.ray_tracing_dashboard import get_session_environment


def _get_or_load_bundle() -> TrainedAIModelBundle | None:
    if "ai_bundle" in st.session_state:
        return st.session_state["ai_bundle"]
    if DEFAULT_MODEL_BUNDLE_PATH.exists():
        bundle = load_model_bundle(DEFAULT_MODEL_BUNDLE_PATH)
        st.session_state["ai_bundle"] = bundle
        return bundle
    return None


def render_ai_training_page(config: WirelessSystemConfig) -> None:
    """Render Page 9: AI Model Training & Dataset Studio."""
    st.header("AI Model Training")
    st.markdown(
        "Generate simulation-grounded training datasets from the 3D Ray Tracer + MIMO + Beamforming "
        "engines, then train and compare **Random Forest**, **Gradient Boosting**, and **MLP Neural Network** models."
    )

    c1, c2, c3 = st.columns(3)
    n_samples = int(c1.slider("Dataset Size (Simulation Samples)", 40, 300, 120, 20, key="ai_ds_n"))
    seed = int(c2.number_input("Dataset & Training Seed", 0, 10000, int(config.simulation.random_seed), key="ai_seed"))
    train_clicked = c3.button("Generate Dataset & Train AI Models", type="primary", width="stretch", key="ai_train_btn")

    if train_clicked:
        with st.spinner("Generating ray-traced MIMO dataset and training 3 ML models..."):
            df = generate_simulation_dataset(num_samples=n_samples, seed=seed, save_path=DEFAULT_DATASET_PATH)
            bundle = train_and_evaluate_models(df, seed=seed, save_path=DEFAULT_MODEL_BUNDLE_PATH)
            st.session_state["ai_dataset_df"] = df
            st.session_state["ai_bundle"] = bundle
        st.success(f"Trained 3 models on {len(df)} samples. Best model: **{bundle.best_model_name}** (saved to `results/models/`).")

    bundle = _get_or_load_bundle()
    if bundle is None:
        st.info("No saved AI model bundle found yet. Click **Generate Dataset & Train AI Models** to train.")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Model Version", bundle.version)
    k2.metric("Best Model", bundle.best_model_name)
    k3.metric("Dataset Samples", f"{bundle.dataset_size}")
    best_row = bundle.metrics_df.iloc[0]
    k4.metric("Best Test RMSE / R²", f"{best_row['rmse']:.3f} / {best_row['r2_score']:.3f}")

    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(plot_ai_model_metrics(bundle.metrics_df), width="stretch")
    with g2:
        st.plotly_chart(plot_mlp_training_curves(bundle.mlp_train_loss, bundle.mlp_val_loss), width="stretch")

    st.subheader("Model Benchmark Metrics (Held-Out Test Split)")
    st.dataframe(bundle.metrics_df.round(4), width="stretch", hide_index=True)

    if DEFAULT_DATASET_PATH.exists():
        ds_df = st.session_state.get("ai_dataset_df")
        if ds_df is None:
            ds_df = pd.read_csv(DEFAULT_DATASET_PATH)
        with st.expander("Simulated Training Dataset Preview", expanded=False):
            st.dataframe(ds_df.head(50).round(3), width="stretch", hide_index=True)


def render_ai_optimization_page(config: WirelessSystemConfig) -> None:
    """Render Page 10: AI Optimization."""
    st.header("AI Optimization")
    st.markdown(
        "Uses trained AI models to predict optimal beam direction and transmit power under physical "
        "constraints, verifying every prediction through the ground-truth physics simulation engine."
    )

    bundle = _get_or_load_bundle()
    if bundle is None:
        st.warning("No trained AI model bundle found. Please train models first on the **AI Model Training** page.")
        return

    env = get_session_environment()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        objective = st.selectbox("Optimization Objective", list(VALID_OBJECTIVES), index=0, key="opt_obj")
        model_choice = st.selectbox("AI Model", list(bundle.models.keys()), index=list(bundle.models.keys()).index(bundle.best_model_name), key="opt_model")
    with c2:
        nt = int(st.select_slider("Tx Antennas", [4, 8, 16], value=8, key="opt_nt"))
        nr = int(st.select_slider("Rx Antennas", [2, 4, 8], value=4, key="opt_nr"))
    with c3:
        p_min = float(st.slider("Min Tx Power (dBm)", 5.0, 20.0, 10.0, 1.0, key="opt_pmin"))
        p_max = float(st.slider("Max Tx Power (dBm)", 22.0, 40.0, 33.0, 1.0, key="opt_pmax"))
    with c4:
        int_az = float(st.slider("Interferer Azimuth (deg)", -70.0, 70.0, -35.0, 1.0, key="opt_int"))
        target_se = float(st.slider("Min Target SE (bps/Hz, Power Mode)", 1.0, 10.0, 4.0, 0.5, key="opt_tse"))

    if st.button("Run AI Optimization", type="primary", key="run_ai_opt_btn"):
        with st.spinner("Running AI optimization & Differential Evolution baseline..."):
            optimizer = AIWirelessOptimizer(bundle=bundle)
            report = optimizer.optimize_scene(
                env=env,
                sys_cfg=config,
                num_tx=nt,
                num_rx=nr,
                objective=objective,
                interferer_azimuth_deg=int_az,
                power_bounds_dbm=(p_min, p_max),
                target_se_bps_hz=target_se,
                model_name=model_choice,
            )
            st.session_state["ai_opt_report"] = report

    report = st.session_state.get("ai_opt_report")
    if report is None:
        st.info("Configure your objective and click **Run AI Optimization** to benchmark AI vs. baselines.")
        return

    st.success(
        f"AI Optimization Completed ({report.model_name} v{report.model_version}) | "
        f"{'LoS' if report.is_los else 'NLoS'} ({report.num_paths} paths, AoD = {report.dominant_aod_deg:.1f}°)"
    )

    ai_r = report.ai_result
    conv_r = report.conventional_result
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("AI Beam Angle", f"{ai_r.beam_angle_deg:.2f}°", delta=f"Conv: {conv_r.beam_angle_deg:.1f}°", delta_color="off")
    k2.metric("AI Tx Power", f"{ai_r.tx_power_dbm:.2f} dBm", delta=f"{report.power_change_dbm:+.2f} dBm vs Conv")
    k3.metric("Spectral Efficiency", f"{ai_r.spectral_efficiency_bps_hz:.2f} bps/Hz", delta=f"{report.se_improvement_pct:+.2f}% vs Conv")
    k4.metric("Beamformed SINR", f"{ai_r.sinr_db:.2f} dB", delta=f"{report.sinr_gain_db:+.2f} dB vs Conv")
    k5.metric("AI Inference Time", f"{ai_r.execution_time_ms:.2f} ms")

    st.plotly_chart(plot_ai_optimization_comparison(report.comparison_df), width="stretch")
    st.dataframe(report.comparison_df.round(4), width="stretch", hide_index=True)


def render_performance_analysis_page(config: WirelessSystemConfig) -> None:
    """Render Page 11: Multi-Stage Research & Statistical Performance Analysis."""
    st.header("Performance Analysis")
    st.markdown(
        "Reproducible multi-trial statistical benchmark comparing SISO, MIMO, Conventional BF, "
        "MMSE BF, 3D Ray-Traced MIMO, and AI-Optimized 6G transmission under identical scenarios."
    )

    bundle = _get_or_load_bundle()
    if bundle is None:
        st.warning("Train or load an AI model on the **AI Model Training** page first.")
        return

    n_trials = int(st.slider("Number of Independent Trials (LoS + NLoS)", 2, 12, 4, 2, key="perf_trials"))
    if st.button("Run Statistical Research Comparison", type="primary", key="run_perf_btn"):
        with st.spinner("Running multi-trial comparative benchmark..."):
            suite = run_research_comparison(config, bundle=bundle, num_trials=n_trials)
            st.session_state["research_suite"] = suite
        st.success(f"Completed {n_trials} trials across 6 wireless stages and saved reports to `results/reports/research_comparison/`.")

    suite = st.session_state.get("research_suite")
    if suite is None:
        st.info("Click **Run Statistical Research Comparison** to generate the 8 research benchmark graphs.")
        return

    s_df = suite.summary_stats_df
    st.subheader("Statistical Summary (Mean, Std, 95% CI)")
    st.dataframe(s_df.round(4), width="stretch", hide_index=True)

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        st.plotly_chart(
            plot_research_stage_comparison(s_df, "se_mean_bps_hz", "Spectral Efficiency Across Stages (±95% CI)", "Spectral Efficiency (bps/Hz)"),
            width="stretch",
        )
    with r1c2:
        st.plotly_chart(
            plot_research_stage_comparison(s_df, "capacity_mean_gbps", "Channel Capacity Comparison", "Capacity (Gbps)"),
            width="stretch",
        )

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        st.plotly_chart(
            plot_research_stage_comparison(s_df, "throughput_mean_gbps", "Throughput Comparison", "Throughput (Gbps)"),
            width="stretch",
        )
    with r2c2:
        st.plotly_chart(
            plot_research_stage_comparison(s_df, "power_mean_mw", "Transmit Power Consumption (Modelled)", "Power (mW)"),
            width="stretch",
        )

    r3c1, r3c2 = st.columns(2)
    with r3c1:
        st.plotly_chart(
            plot_research_stage_comparison(s_df, "improvement_vs_siso_pct", "Relative Improvement vs. SISO (%)", "Gain (%)"),
            width="stretch",
        )
    with r3c2:
        st.plotly_chart(plot_research_los_nlos(suite.los_nlos_df), width="stretch")

    r4c1, r4c2 = st.columns(2)
    with r4c1:
        st.plotly_chart(plot_mimo_capacity_vs_snr(suite.snr_sweep_df), width="stretch")
    with r4c2:
        st.plotly_chart(plot_throughput_vs_antenna_count(suite.antenna_scaling_df, 15.0), width="stretch")


def render_results_and_reports_page() -> None:
    """Render Page 12: Results, Exported Files, and Reports."""
    st.header("Results and Reports")
    st.markdown("Inspect and download generated datasets, saved experiment CSVs, and research reports.")

    report_roots = [
        Path("results/reports/baseline_experiments"),
        Path("results/reports/research_comparison"),
        Path("datasets/raw"),
    ]
    found_files: list[Path] = []
    for root in report_roots:
        if root.exists():
            found_files.extend(sorted(p for p in root.glob("*.csv") if p.is_file()))

    if not found_files:
        st.info("No CSV reports saved yet. Run Baseline Experiments or Performance Analysis to populate reports.")
        return

    selected_file = st.selectbox("Select Saved Report / Dataset CSV", found_files, format_func=lambda p: str(p), key="rep_file_sel")
    df_loaded = pd.read_csv(selected_file)
    st.dataframe(df_loaded.round(4), width="stretch", hide_index=True)
    st.download_button(
        f"Download {selected_file.name}",
        data=df_loaded.to_csv(index=False).encode("utf-8"),
        file_name=selected_file.name,
        mime="text/csv",
    )
