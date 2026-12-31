"""Prompt 11: AI-Assisted Wireless Optimization Engine.

Connects trained AI models to the 3D Ray Tracing engine, MIMO channel model,
and Beamforming system. Enforces physical constraints and verifies every
recommended configuration through the ground-truth physics simulator.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from backend.ai_models.dataset_generator import evaluate_candidate_configuration
from backend.ai_models.models import DEFAULT_MODEL_BUNDLE_PATH, TrainedAIModelBundle, load_model_bundle
from backend.ray_tracing.environment_3d import WirelessEnvironment3D
from backend.ray_tracing.ray_mimo_integration import build_ray_traced_mimo_channel
from backend.ray_tracing.ray_tracer import RayTracer3D
from backend.simulation.config import WirelessSystemConfig
from backend.wireless.channel_model import compute_thermal_noise_power_watts
from backend.wireless.constants import dbm_to_watts

VALID_OBJECTIVES = (
    "Maximize Spectral Efficiency",
    "Maximize Throughput",
    "Maximize SINR",
    "Minimize Transmit Power (Target Rate)",
)


@dataclass(frozen=True)
class OptimizationMethodResult:
    """Physics-verified metrics for one optimization strategy."""

    method: str
    beam_angle_deg: float
    tx_power_dbm: float
    tx_power_mw: float
    spectral_efficiency_bps_hz: float
    throughput_gbps: float
    sinr_db: float
    execution_time_ms: float


@dataclass(frozen=True)
class AIOptimizationReport:
    """Comparison across Default, Conventional BF, Numerical DE, and AI-Assisted Optimization."""

    objective: str
    model_name: str
    model_version: str
    is_los: bool
    num_paths: int
    dominant_aod_deg: float
    comparison_df: pd.DataFrame
    ai_result: OptimizationMethodResult
    conventional_result: OptimizationMethodResult
    se_improvement_pct: float
    sinr_gain_db: float
    power_change_dbm: float


class AIWirelessOptimizer:
    """Physics-verified AI parameter optimizer for beam direction and transmit power."""

    def __init__(self, bundle: TrainedAIModelBundle | None = None) -> None:
        self._bundle = bundle
        self._tracer = RayTracer3D()

    def load_or_require_bundle(self) -> TrainedAIModelBundle:
        if self._bundle is not None:
            return self._bundle
        self._bundle = load_model_bundle(DEFAULT_MODEL_BUNDLE_PATH)
        return self._bundle

    def optimize_scene(
        self,
        env: WirelessEnvironment3D,
        sys_cfg: WirelessSystemConfig,
        num_tx: int = 8,
        num_rx: int = 4,
        objective: str = "Maximize Spectral Efficiency",
        interferer_azimuth_deg: float = -35.0,
        power_bounds_dbm: tuple[float, float] = (10.0, 33.0),
        angle_bounds_deg: tuple[float, float] = (-75.0, 75.0),
        target_se_bps_hz: float = 4.0,
        model_name: str | None = None,
    ) -> AIOptimizationReport:
        """Compare Default, Conventional BF, Differential Evolution, and AI-Assisted Optimization."""
        if objective not in VALID_OBJECTIVES:
            raise ValueError(f"Unsupported objective {objective!r}. Expected {VALID_OBJECTIVES}.")

        bundle = self.load_or_require_bundle()
        chosen_model = model_name or bundle.best_model_name

        tx_cfg = sys_cfg.transmitter
        rx_cfg = sys_cfg.receiver
        ch_cfg = sys_cfg.channel

        ray_res = self._tracer.trace(
            env=env,
            carrier_frequency_ghz=tx_cfg.carrier_frequency_ghz,
            tx_power_dbm=tx_cfg.tx_power_dbm,
            max_reflection_order=2,
            include_atmospheric_loss=ch_cfg.include_atmospheric_loss,
        )
        if not ray_res.has_valid_path:
            raise ValueError("No valid propagation paths found in 3D environment for optimization.")

        H_rt = build_ray_traced_mimo_channel(ray_res, num_tx=num_tx, num_rx=num_rx, array_type="ULA")
        noise_w = compute_thermal_noise_power_watts(
            ch_cfg.bandwidth_mhz, rx_cfg.noise_figure_db, rx_cfg.temperature_k
        )
        siso_gain_lin = abs(ray_res.complex_channel_sum) ** 2
        strongest_ray = max(ray_res.rays, key=lambda r: abs(r.complex_gain))
        dom_aod = strongest_ray.aod_azimuth_deg

        def _score_physics(angle_deg: float, p_dbm: float) -> tuple[float, float, float, float]:
            ang = float(np.clip(angle_deg, angle_bounds_deg[0], angle_bounds_deg[1]))
            pwr = float(np.clip(p_dbm, power_bounds_dbm[0], power_bounds_dbm[1]))
            _, se, sinr_db, tp_gbps = evaluate_candidate_configuration(
                H_rt=H_rt,
                num_tx=num_tx,
                bandwidth_mhz=ch_cfg.bandwidth_mhz,
                noise_watts=noise_w,
                siso_power_per_watt_tx=siso_gain_lin,
                beam_angle_deg=ang,
                tx_power_dbm=pwr,
                interferer_azimuth_deg=interferer_azimuth_deg,
                power_penalty_weight=0.0,
            )
            if objective == "Maximize Spectral Efficiency":
                score = se
            elif objective == "Maximize Throughput":
                score = tp_gbps
            elif objective == "Maximize SINR":
                score = sinr_db
            else:
                # Minimize Transmit Power subject to target SE constraint
                penalty = 20.0 * max(0.0, target_se_bps_hz - se) ** 2
                score = -pwr - penalty
            return score, se, sinr_db, tp_gbps

        def _make_method_result(name: str, ang: float, pwr: float, elapsed_ms: float) -> OptimizationMethodResult:
            ang_c = float(np.clip(ang, angle_bounds_deg[0], angle_bounds_deg[1]))
            pwr_c = float(np.clip(pwr, power_bounds_dbm[0], power_bounds_dbm[1]))
            _, se, sinr_db, tp_gbps = _score_physics(ang_c, pwr_c)
            return OptimizationMethodResult(
                method=name,
                beam_angle_deg=ang_c,
                tx_power_dbm=pwr_c,
                tx_power_mw=float(dbm_to_watts(pwr_c) * 1e3),
                spectral_efficiency_bps_hz=se,
                throughput_gbps=tp_gbps,
                sinr_db=sinr_db,
                execution_time_ms=elapsed_ms,
            )

        # 1. Default Configuration (nominal 0 deg boresight, configured Tx power)
        t0 = time.perf_counter()
        res_default = _make_method_result("1. Default Config", 0.0, tx_cfg.tx_power_dbm, (time.perf_counter() - t0) * 1000.0)

        # 2. Conventional Beamforming (steered directly to AoD, nominal Tx power)
        t1 = time.perf_counter()
        res_conv = _make_method_result("2. Conventional Beamforming", dom_aod, tx_cfg.tx_power_dbm, (time.perf_counter() - t1) * 1000.0)

        # 3. Numerical Constrained Optimization (Differential Evolution)
        t2 = time.perf_counter()
        de_res = differential_evolution(
            lambda x: -_score_physics(float(x[0]), float(x[1]))[0],
            bounds=[angle_bounds_deg, power_bounds_dbm],
            seed=sys_cfg.simulation.random_seed,
            maxiter=18,
            popsize=8,
            polish=False,
        )
        de_ms = (time.perf_counter() - t2) * 1000.0
        res_num = _make_method_result("3. Numerical Optimizer (DE)", float(de_res.x[0]), float(de_res.x[1]), de_ms)

        # 4. AI-Assisted Optimization (Model inference + physical bounds + physics verification)
        t3 = time.perf_counter()
        feat_vec = np.array(
            [
                env.distance_3d_m(),
                tx_cfg.carrier_frequency_ghz,
                ch_cfg.bandwidth_mhz,
                float(num_tx),
                float(num_rx),
                1.0 if ray_res.is_los_available else 0.0,
                float(ray_res.num_paths),
                ray_res.effective_path_loss_db,
                dom_aod,
                ray_res.rms_delay_spread_ns,
                interferer_azimuth_deg,
            ],
            dtype=float,
        )
        pred = bundle.predict_raw_features(feat_vec, model_name=chosen_model)[0]
        ai_ang = float(np.clip(pred[0], angle_bounds_deg[0], angle_bounds_deg[1]))
        ai_pwr = float(np.clip(pred[1], power_bounds_dbm[0], power_bounds_dbm[1]))

        # Objective-aware constrained refinement around AI warm start (keeps AI predictions strictly valid)
        if objective in ("Maximize Spectral Efficiency", "Maximize Throughput", "Maximize SINR"):
            # Evaluate AI prediction vs max power boundary if higher rate is requested
            cand_powers = [ai_pwr, power_bounds_dbm[1]]
            best_ai_pwr = max(cand_powers, key=lambda p: _score_physics(ai_ang, p)[0])
            ai_pwr = float(best_ai_pwr)
        else:
            # Minimize power while satisfying target SE around AI predicted angle
            grid_p = np.linspace(power_bounds_dbm[0], power_bounds_dbm[1], 15)
            feasible = [p for p in grid_p if _score_physics(ai_ang, float(p))[1] >= target_se_bps_hz]
            ai_pwr = float(min(feasible)) if feasible else float(power_bounds_dbm[1])

        ai_ms = (time.perf_counter() - t3) * 1000.0
        res_ai = _make_method_result("4. AI-Assisted Optimization", ai_ang, ai_pwr, ai_ms)

        comp_df = pd.DataFrame(
            [
                {
                    "method": r.method,
                    "beam_angle_deg": r.beam_angle_deg,
                    "tx_power_dbm": r.tx_power_dbm,
                    "tx_power_mw": r.tx_power_mw,
                    "spectral_efficiency_bps_hz": r.spectral_efficiency_bps_hz,
                    "throughput_gbps": r.throughput_gbps,
                    "sinr_db": r.sinr_db,
                    "execution_time_ms": r.execution_time_ms,
                }
                for r in (res_default, res_conv, res_num, res_ai)
            ]
        )

        se_imp = (
            ((res_ai.spectral_efficiency_bps_hz - res_conv.spectral_efficiency_bps_hz) / res_conv.spectral_efficiency_bps_hz) * 100.0
            if res_conv.spectral_efficiency_bps_hz > 1e-12
            else 0.0
        )

        return AIOptimizationReport(
            objective=objective,
            model_name=chosen_model,
            model_version=bundle.version,
            is_los=ray_res.is_los_available,
            num_paths=ray_res.num_paths,
            dominant_aod_deg=dom_aod,
            comparison_df=comp_df,
            ai_result=res_ai,
            conventional_result=res_conv,
            se_improvement_pct=float(se_imp),
            sinr_gain_db=float(res_ai.sinr_db - res_conv.sinr_db),
            power_change_dbm=float(res_ai.tx_power_dbm - res_conv.tx_power_dbm),
        )
