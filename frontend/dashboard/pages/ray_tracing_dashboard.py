"""Streamlit pages for 3D Environment and 3D Ray Tracing Simulation."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from backend.ray_tracing.environment_3d import MATERIAL_LIBRARY, BuildingObstacle, WirelessEnvironment3D
from backend.ray_tracing.ray_mimo_integration import (
    IntegratedRayMIMOConfig,
    IntegratedRayTracingEngine,
)
from backend.ray_tracing.ray_tracer import RayTracer3D
from backend.simulation.config import WirelessSystemConfig
from backend.visualization.plots_ray_tracing import (
    plot_3d_environment_and_rays,
    plot_power_delay_profile,
    plot_rt_scenario_comparison,
)


def get_session_environment() -> WirelessEnvironment3D:
    if "env_3d" not in st.session_state:
        st.session_state["env_3d"] = WirelessEnvironment3D.from_preset("Urban Street Canyon")
    return st.session_state["env_3d"]


def render_3d_environment_page() -> None:
    """Render Page 7: 3D Environment Builder & LoS Inspector."""
    st.header("3D Environment")
    st.markdown(
        "Configure the 3D urban propagation geometry: move Transmitter/Receiver coordinates, "
        "add or remove buildings, select EM materials, and inspect Line-of-Sight occlusion."
    )

    env = get_session_environment()

    c_pre, c_rst = st.columns([3, 1])
    with c_pre:
        preset = st.selectbox(
            "Environment Preset",
            ["Urban Street Canyon", "Open LoS", "Building Obstruction", "Multiple Reflections"],
            key="env_preset_select",
        )
    with c_rst:
        st.write("")
        if st.button("Reset / Load Preset", key="env_reset_btn", width="stretch"):
            st.session_state["env_3d"] = WirelessEnvironment3D.from_preset(preset)
            env = st.session_state["env_3d"]

    col_tx, col_rx = st.columns(2)
    with col_tx:
        st.subheader("Transmitter 3D Coordinates")
        tx_x = float(st.slider("Tx X (m)", 0.0, 120.0, float(env.tx_position[0]), 1.0, key="env_tx_x"))
        tx_y = float(st.slider("Tx Y (m)", -35.0, 35.0, float(env.tx_position[1]), 1.0, key="env_tx_y"))
        tx_z = float(st.slider("Tx Height Z (m)", 1.0, 35.0, float(env.tx_position[2]), 0.5, key="env_tx_z"))
    with col_rx:
        st.subheader("Receiver 3D Coordinates")
        rx_x = float(st.slider("Rx X (m)", 0.0, 120.0, float(env.rx_position[0]), 1.0, key="env_rx_x"))
        rx_y = float(st.slider("Rx Y (m)", -35.0, 35.0, float(env.rx_position[1]), 1.0, key="env_rx_y"))
        rx_z = float(st.slider("Rx Height Z (m)", 0.5, 25.0, float(env.rx_position[2]), 0.5, key="env_rx_z"))

    env.tx_position = (tx_x, tx_y, tx_z)
    env.rx_position = (rx_x, rx_y, rx_z)

    with st.expander("Add / Remove Building Obstacles", expanded=False):
        a1, a2, a3, a4, a5, a6, a7 = st.columns(7)
        b_name = a1.text_input("Name", value=f"Building {len(env.obstacles)+1}", key="add_b_name")
        b_x = float(a2.number_input("Center X", 5.0, 115.0, 45.0, key="add_b_x"))
        b_y = float(a3.number_input("Center Y", -35.0, 35.0, 0.0, key="add_b_y"))
        b_w = float(a4.number_input("Width X", 2.0, 60.0, 8.0, key="add_b_w"))
        b_d = float(a5.number_input("Depth Y", 2.0, 40.0, 10.0, key="add_b_d"))
        b_h = float(a6.number_input("Height Z", 2.0, 50.0, 16.0, key="add_b_h"))
        b_mat = a7.selectbox("Material", ["Concrete", "Glass", "Brick", "Metal", "Wood"], key="add_b_mat")

        b_btn1, b_btn2 = st.columns(2)
        if b_btn1.button("Add Building", key="add_b_btn"):
            env.add_building(BuildingObstacle(b_name, b_x, b_y, b_w, b_d, b_h, b_mat))
        if env.obstacles:
            rem_name = b_btn2.selectbox("Select Obstacle to Remove", [b.name for b in env.obstacles], key="rem_b_sel")
            if b_btn2.button("Remove Selected Building", key="rem_b_btn"):
                env.remove_building(rem_name)

    los = env.check_line_of_sight()
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("3D Tx–Rx Distance", f"{los.distance_3d_m:.2f} m")
    k2.metric("2D Ground Distance", f"{los.distance_2d_m:.2f} m")
    k3.metric("Line-of-Sight Status", "Clear (LoS)" if los.is_los else "Obstructed (NLoS)")
    k4.metric("Blocking Obstacles", ", ".join(los.blocking_obstacles) if los.blocking_obstacles else "None")

    st.plotly_chart(plot_3d_environment_and_rays(env, ray_result=None, show_los_guide=True), width="stretch")

    if env.obstacles:
        obs_df = pd.DataFrame(
            [
                {
                    "Building": b.name,
                    "Center (X, Y)": f"({b.center_x:.1f}, {b.center_y:.1f})",
                    "Dimensions (W×D×H m)": f"{b.width_x:.1f} × {b.depth_y:.1f} × {b.height_z:.1f}",
                    "Material": b.material,
                    "Permittivity ε_r": MATERIAL_LIBRARY[b.material].relative_permittivity,
                    "Penetration Loss (dB)": MATERIAL_LIBRARY[b.material].penetration_loss_db,
                }
                for b in env.obstacles
            ]
        )
        st.dataframe(obs_df, width="stretch", hide_index=True)


def render_ray_tracing_page(config: WirelessSystemConfig) -> None:
    """Render Page 8: 3D Ray Tracing & Integrated MIMO + Beamforming."""
    st.header("3D Ray Tracing")
    st.markdown(
        "Traces direct LoS and up to 2nd-order specular reflections using 3D image geometry "
        "and Fresnel TE/TM reflection coefficients, feeding multipath channels into MIMO and Beamforming."
    )

    env = get_session_environment()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        max_order = int(st.selectbox("Max Reflection Order", [0, 1, 2], index=2, key="rt_order"))
        pol = st.selectbox("Polarization", ["TE", "TM"], index=0, key="rt_pol")
    with c2:
        nt = int(st.select_slider("MIMO Tx Antennas", [2, 4, 8, 16], value=8, key="rt_nt"))
        nr = int(st.select_slider("MIMO Rx Antennas", [1, 2, 4, 8], value=4, key="rt_nr"))
    with c3:
        bf_algo = st.selectbox("Beamforming Algorithm", ["MMSE", "Zero-Forcing", "MRT", "Conventional"], index=0, key="rt_bf")
        arr_type = st.selectbox("Array Geometry", ["ULA", "UPA"], index=0, key="rt_arr")
    with c4:
        run_scenarios = st.checkbox("Run 5-Scenario Benchmark", value=True, key="rt_scen_chk")

    rt_cfg = IntegratedRayMIMOConfig(
        num_tx=nt,
        num_rx=nr,
        bf_algorithm=bf_algo,
        array_type=arr_type,
        max_reflection_order=max_order,
        polarization=pol,
    )
    engine = IntegratedRayTracingEngine()
    res = engine.evaluate_scene(env, config, rt_cfg)
    ray_res = res.ray_result

    if not ray_res.has_valid_path:
        st.warning("No valid geometric propagation paths found between Tx and Rx in the current environment.")
    else:
        st.success(
            f"Traced {ray_res.num_paths} valid path(s) | "
            f"{'LoS Available' if ray_res.is_los_available else 'NLoS Reflection Only'} | "
            f"Dominant AoD: {res.dominant_aod_deg:.1f}°"
        )

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Valid Paths", f"{ray_res.num_paths}")
    k2.metric("Ray-Traced Rx Power", f"{res.received_power_dbm:.2f} dBm")
    k3.metric("Effective Path Loss", f"{res.path_loss_db:.2f} dB")
    k4.metric("Beamformed SINR", f"{res.sinr_bf_db:.2f} dB", delta=f"SISO SNR: {res.snr_siso_db:.2f} dB", delta_color="off")
    k5.metric("MIMO Capacity", f"{res.mimo_capacity_gbps:.3f} Gbps")
    k6.metric("RMS Delay Spread", f"{res.rms_delay_spread_ns:.2f} ns")

    st.plotly_chart(plot_3d_environment_and_rays(env, ray_result=ray_res), width="stretch")

    g1, g2 = st.columns(2)
    with g1:
        st.plotly_chart(plot_power_delay_profile(ray_res.pdp_df), width="stretch")
    with g2:
        if run_scenarios:
            scen_df = engine.compare_scenarios(config, rt_cfg)
            st.plotly_chart(plot_rt_scenario_comparison(scen_df), width="stretch")

    with st.expander("Ray-by-Ray Propagation Details", expanded=True):
        st.dataframe(ray_res.pdp_df.round(3), width="stretch", hide_index=True)

    if run_scenarios:
        with st.expander("5-Scenario Ray-Traced Comparison Table", expanded=False):
            st.dataframe(scen_df.round(3), width="stretch", hide_index=True)
